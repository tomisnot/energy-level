# -*- coding: utf-8 -*-
"""单体三维外态的 torch 批处理内核（轨迹维并入张量，吸收层 = 虚对角元）。

与 ``evolve_grid.py`` 的关系
----------------------------
本文件**不重新定义物理**：光子块几何、耦合算符、对角能量、反冲规范、衰变通道
全部沿用现有实现（``sambe.photon_geometry`` / ``evolve_grid._assemble_grid_fields``
/ ``evolve_grid._decay_channels``）。这里只做两件事：

1. 把 ``psi`` 从 ``(nx, ny, nz, n_cols)`` 换成 ``(n_traj, nx, ny, nz, n_cols)``，
   于是**同一个局域传播子对整批轨迹只对角化一次**（旧引擎每条轨迹单独发一遍
   eigh 与内核，实测 GPU 利用率 96–98% 却几乎都在等延迟）。
2. 用 torch 张量做同样的运算（FFT、动能半踢、局域指数、吸收层）。

三条硬约束（任务书 + docs/grid-标准配置与踩坑清单.md）
------------------------------------------------------
1. **吸收层是虚对角元** ``-i W(r)``，进局域哈密顿量的指数，不是每步外挂的掩膜。
   ``W`` 在列空间上是单位矩阵的倍数，与局域哈密顿量 ``H`` 严格对易，所以

       exp(-i (H - i W) dt) = exp(-i H dt) · exp(-W dt)

   是**精确**因式分解：吸收因此天然与输出点数、子步划分、轨迹数无关，也不会
   出现"驱动分支跳过吸收"（旧引擎的四个 bug 见任务书）。
2. **传播步长网格只由 dt 与光场包络边沿决定**，不由输出采样点决定。采样点落在
   步内时，从上一个格点用同一套分裂做一次"部分步"求值。于是末态布居与存活率
   与 npts 无关（这正是旧引擎"存活率依赖输出点数"的来源）。
3. **动能因子按轴可分离**：``exp(-½i c dt (k_a + r_a)²)`` 是三个一维因子的乘积，
   所以不必存 (nx,ny,nz,K) 的四维动能数组，显存降到每条轨迹一份 psi。
"""
import numpy as np
import torch

from src.core.evolve_util import CONV

SPATIAL = (1, 2, 3)          # 批处理张量里的空间三轴（0 是轨迹维）


# =====================================================================
# 后端/精度
# =====================================================================
def resolve_backend(ext):
    """→ (device, torch dtype)。

    grid2 缺省 **complex128**：``single_precision`` 必须显式打开才降到 complex64。
    （旧引擎在 GPU 上默认 complex64；等价性验收要求双精度，见 docs 第一节。）
    """
    ext = dict(ext or {})
    device = str(ext.get('device') or '')
    if not device:
        use_gpu = ext.get('gpu')
        device = 'cuda' if (use_gpu is not False and torch.cuda.is_available()) else 'cpu'
    if device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('grid2 请求 device=%r，但 torch 看不到 CUDA 设备' % device)
    single = ext.get('single_precision')
    dtype = torch.complex64 if single else torch.complex128
    return device, dtype


def real_of(dtype):
    """复数 dtype → 对应实部宽度。"""
    return torch.float32 if dtype == torch.complex64 else torch.float64


def _complex_dtype_of(real_dtype):
    return torch.complex64 if real_dtype == torch.float32 else torch.complex128


# =====================================================================
# 坐标 / 动量 / 吸收层 / 规范相位
# =====================================================================
class Grid2Space:
    """一个 Sambe 列集合上的三维网格（全部量都带列维，除吸收层）。

    参数
    ----
    g    : ``evolve_grid.grid_from_spec`` 的产出
    ids  : 列下标（(K,)），dense = ``arange(P*n)``，compact = 可达闭合集
    shift: 逐列累计反冲（(P*n, 3)，``_assemble_grid_fields`` 的 ``shift``）
    absorb_axes : 吸收层的三根一维速率（1/ns），或 None
    """

    def __init__(self, g, ids, shift, ext, device, dtype, absorb_axes=None):
        self.device = device
        self.dtype = dtype
        self.real = real_of(dtype)
        self.shape = (int(g['nx']), int(g['ny']), int(g['nz']))
        self.dv = float(g['dv'])
        self.mass_kg = float(g['mass_kg'])
        self.ids = np.asarray(ids, dtype=np.int64)
        self.K = int(self.ids.size)
        self.axes = [np.asarray(g[a], float) for a in 'xyz']
        self.coords_t = [torch.as_tensor(np.asarray(g[a], float),
                                         dtype=self.real, device=device)
                         for a in 'xyz']
        coeff = float(g['kinetic_coefficient'])
        recoil = (np.asarray(shift, float)[self.ids] if self.K
                  else np.zeros((0, 3)))
        # 逐轴 (k_a + r_a)^2：可分离 ⇒ 半踢是三次广播，不建四维数组
        self.kin = []
        self.gauge = []
        for ai, name in enumerate('xyz'):
            k = np.asarray(g['k' + name], float)
            self.kin.append(torch.as_tensor(
                coeff * (k[:, None] + recoil[None, :, ai]) ** 2,
                dtype=self.real, device=device))
            if self.K and np.any(recoil[:, ai]):
                r = self.axes[ai]
                self.gauge.append((ai, torch.as_tensor(
                    np.exp(1j * r[:, None] * recoil[None, :, ai]),
                    dtype=dtype, device=device)))
            else:
                self.gauge.append((ai, None))
        self.absorb = None
        self._damp_cache = {}
        self._flat_damp_cache = {}
        if absorb_axes is not None:
            self.set_absorber(absorb_axes)
        self._kick_cache = {}
        self._kick_full = {}

    # -- 吸收层 ------------------------------------------------------
    def set_absorber(self, absorb_axes):
        """吸收层三根一维速率（1/ns）→ 缓存 exp(-W_a dt)。``None`` = 关闭。"""
        self._damp_cache.clear()
        self._flat_damp_cache.clear()
        self.absorb = (None if absorb_axes is None else
                       [torch.as_tensor(np.asarray(a, float), dtype=self.real,
                                        device=self.device) for a in absorb_axes])

    def has_absorber(self):
        return self.absorb is not None

    def damp(self, dt):
        """→ (exp(-Wx dt), exp(-Wy dt), exp(-Wz dt))；关闭时 None。"""
        if self.absorb is None:
            return None
        key = float(dt)
        got = self._damp_cache.get(key)
        if got is None:
            got = tuple(torch.exp(-dt * a) for a in self.absorb)
            self._damp_cache = {key: got}
        return got

    def damp_flat(self, dt):
        """→ (P,) 的 exp(-W(r) dt)，供局域指数用（P = nx*ny*nz）。"""
        if dt in self._flat_damp_cache:
            return self._flat_damp_cache[dt]
        got = self.damp(dt)
        if got is None:
            return None
        nx, ny, nz = self.shape
        flat = (got[0].view(nx, 1, 1) * got[1].view(1, ny, 1)
                * got[2].view(1, 1, nz))
        flat = flat.reshape(-1)
        self._flat_damp_cache = {dt: flat}
        return flat

    # -- 动能半踢 ----------------------------------------------------
    def kick(self, dt):
        key = float(dt)
        got = self._kick_cache.get(key)
        if got is None:
            got = [torch.exp(-0.5j * (CONV * key) * k) for k in self.kin]
            self._kick_cache = {key: got}
        return got

    def kick_tensor(self, dt, budget_mb=512.0):
        """整块 ``exp(-½i c dt kin)``（(nx,ny,nz,K)），超出预算则返回 None。

        做成**一整块**而不是三次一维广播，是因为每步的代价是显存带宽：一次
        乘 = 读 psi + 读因子 + 写 psi（3 份），三次广播 = 6 份 psi。整块因子
        每个 dt 只建一次，摊到几千步上可忽略。
        """
        key = float(dt)
        got = self._kick_full.get(key)
        if got is not None:
            return None if got is False else got
        nx, ny, nz = self.shape
        K = self.K
        need = nx * ny * nz * K * (8 if self.dtype == torch.complex64 else 16)
        if need > float(budget_mb) * 1024 ** 2:
            self._kick_full = {key: False}
            return None
        fx, fy, fz = self.kick(dt)
        full = (fx.view(nx, 1, 1, K) * fy.view(1, ny, 1, K)
                * fz.view(1, 1, nz, K))
        self._kick_full = {key: full}
        return full

    def apply_kick(self, psi, dt):
        """``psi *= exp(-½i c dt (k_a + r_a)²)``。"""
        nx, ny, nz = self.shape
        K = self.K
        full = self.kick_tensor(dt)
        if full is not None:
            psi.mul_(full.view(1, nx, ny, nz, K))
            return psi
        fx, fy, fz = self.kick(dt)
        psi.mul_(fx.view(1, nx, 1, 1, K))
        psi.mul_(fy.view(1, 1, ny, 1, K))
        psi.mul_(fz.view(1, 1, 1, nz, K))
        return psi

    # -- 规范相位 ----------------------------------------------------
    def to_physical(self, psi_x):
        """动量规范 → 物理（每列乘 exp(+i 反冲·r)）。"""
        for ai, phase in self.gauge:
            if phase is None:
                continue
            view = [1, 1, 1, 1, self.K]
            view[1 + ai] = -1
            psi_x.mul_(phase.view(view))
        return psi_x

    def from_physical(self, psi_x):
        for ai, phase in self.gauge:
            if phase is None:
                continue
            view = [1, 1, 1, 1, self.K]
            view[1 + ai] = -1
            psi_x.mul_(phase.conj().view(view))
        return psi_x

    def report(self):
        out = dict(device=str(self.device), dtype=str(self.dtype).replace('torch.', ''),
                   columns=int(self.K), n_xyz=list(self.shape))
        if self.device != 'cpu' and torch.cuda.is_available():
            out['vram_allocated_mb'] = round(
                float(torch.cuda.memory_allocated())/1024**2, 1)
            out['vram_peak_mb'] = round(
                float(torch.cuda.max_memory_allocated())/1024**2, 1)
        return out


# =====================================================================
# 局域哈密顿量的指数作用（对全批轨迹共享一次 eigh）
# =====================================================================
class LocalKernel:
    """``exp(-i H_local dt)``（含虚对角吸收层）在批处理张量上的作用。

    waves = [(plus, minus, profile)]：
      · plus  = 0.5·A_plus ⊗ 升阶算符（(K,K) 复数，numpy/torch 均可）
      · minus = plus.conj().T
      · profile = None（均匀光场，已折进 plus）或 (P,) 的复数空间轮廓

    均匀时只需对角化一个 (K,K)；有空间轮廓时逐格点对角化。两条路都把轨迹维
    排在 eigh 之外：**eigh 与 n_traj 无关**。
    """

    def __init__(self, space, diag, waves, ext=None, chunk_mb=256.0):
        self.space = space
        self.device = space.device
        self.dtype = space.dtype
        self.real = space.real
        self.K = int(space.K)
        ext = dict(ext or {})
        self.diag_np = np.asarray(diag, complex)
        # H 的组装与对角化**必须**用双精度：基组对角可以到 1e8-1e9 MHz，
        # 而 float32 在 1e9 处的最小间隔是 ~64 MHz —— 比耦合（几十 MHz）还大，
        # 会给出错的本征矢。旧引擎的做法是 eigh 用 c128、只把幺正阵降到传播精度。
        self.diag64 = torch.as_tensor(self.diag_np, dtype=torch.complex128,
                                      device=self.device)
        self.waves = []
        for plus, minus, profile in waves:
            plus = np.asarray(plus, complex)
            if profile is None:
                minus = plus.conj().T.copy()
                self.waves.append((torch.as_tensor(plus, dtype=self.dtype,
                                                   device=self.device),
                                   torch.as_tensor(minus, dtype=self.dtype,
                                                   device=self.device),
                                   None))
                continue
            flat = np.array(np.broadcast_to(np.asarray(profile, complex), space.shape).reshape(-1), dtype=complex, copy=True)
            self.waves.append((torch.as_tensor(plus, dtype=self.dtype,
                                               device=self.device),
                               torch.as_tensor(minus, dtype=self.dtype,
                                               device=self.device),
                               torch.as_tensor(flat, dtype=self.dtype,
                                               device=self.device)))
        self.uniform = all(w[2] is None for w in self.waves)
        self.P = int(np.prod(space.shape))
        itemsize = 8 if self.dtype == torch.complex64 else 16
        self.chunk = max(1, int(float(chunk_mb) * 1024**2
                                // max(1, 16 * self.K * self.K * 3)))
        self.chunk = min(self.chunk, self.P)
        char = str(ext.get('local_profile') or '').strip().lower()
        if char not in ('', 'auto', 'uniform', 'spatial'):
            raise ValueError('dynamic.external.local_profile 须为 auto/uniform/spatial')
        if char == 'uniform' and not self.uniform:
            self.waves = self._fold_spatial_mean(ext)
            self.uniform = True
        elif char == 'spatial' and self.uniform:
            self.uniform = False
        self._matrix_cache = {}
        self._spatial_key = None
        self._spatial_U = None
        self._cache_spatial = (self.P * self.K**2 * itemsize
                               <= float(ext.get('cache_mb', 128.0)) * 1024**2)

    def _fold_spatial_mean(self, ext):
        raise ValueError(
            'local_profile="uniform" 会把空间轮廓替换成它的最大值，是**换了个模型**；'
            'EL 不接受（见 docs/单双原子引擎设计原则.md 第二节）。'
            '请留空（auto）或改用 local_profile="spatial" 精确逐格点传播。')

    # -- 均匀：一个 (K,K) 指数，缓存 (envs, dt) --------------------
    def _matrix(self, envs, dt):
        key = (tuple(envs), float(dt))
        got = self._matrix_cache.get(key)
        if got is not None:
            return got
        H = torch.diag_embed(self.diag64.clone())
        for env, (plus, minus, _) in zip(envs, self.waves):
            if not env:
                continue
            # minus 就是 plus.conj().T（构造时按 _assemble_grid_fields 的约定算好）
            H = H + float(env) * plus + float(env) * minus
        energy, vectors = torch.linalg.eigh(H)          # c128
        phase = torch.exp(-1j * (CONV * float(dt)) * energy)
        W = ((vectors * phase.unsqueeze(-2)) @ vectors.conj().transpose(-1, -2)
             ).to(self.dtype)
        self._matrix_cache = {key: W}
        return W

    def step_uniform(self, psi, envs, dt, damp_flat=None, lost=None):
        """逐点 ``W·psi``（即 psi @ Wᵀ），再逐点乘 exp(-W dt)。

        整块一次 gemm：实测按格点分块会把每个 gemm 变成 (B,512,102)×(102,102)
        的小乘法，代价变成发射延迟而不是吞吐（batch=4 从 14.7 掉到 181
        ms/步·轨迹）。显存代价是 psi 与结果两份同时存在（batch=16 时 3.4+3.4 GB，
        A4000 15.35 GB 够）。
        """
        W = self._matrix(envs, dt)
        if self.K == 1:
            # K=1（无光子块）：整块 gemm 退化成 (B,P,1)@(1,1)，实测比纯标量乘慢
            # 一个量级；这里直接乘标量。
            out = psi * W.reshape(-1)[0]
        else:
            out = torch.matmul(psi, W.transpose(-1, -2))
        if damp_flat is not None:
            if lost is not None:
                # 吸收的**确定**损失：Σ|ψ|²(1-e^{-2Wdt})·dv（作用前算，不掺 FFT 漂移）
                lost += ((out.real ** 2 + out.imag ** 2)
                         * (1.0 - damp_flat.view(-1, 1) ** 2)).sum(dim=(1, 2)) \
                    * self.space.dv
            out.mul_(damp_flat.view(-1, 1))
        return out

    # -- 空间轮廓：逐格点对角化，轨迹维在 eigh 之外 ----------------
    def _spatial_matrix(self, lo, hi, envs, dt):
        c, K = hi - lo, self.K
        H = torch.diag_embed(self.diag64.expand(c, K))
        for env, (plus, minus, profile) in zip(envs, self.waves):
            if not env:
                continue
            if profile is None:
                # 均匀光场（标量轮廓）：与空间轮廓混在一批时也要能走这条
                H = H + float(env) * plus.unsqueeze(0)
                H = H + float(env) * minus.unsqueeze(0)
            else:
                field = float(env) * profile[lo:hi]
                H = H + field.view(c, 1, 1) * plus.unsqueeze(0)
                H = H + field.conj().view(c, 1, 1) * minus.unsqueeze(0)
        energy, vectors = torch.linalg.eigh(H)          # c128
        phase = torch.exp(-1j * (CONV * float(dt)) * energy)
        return ((vectors * phase.unsqueeze(-2))
                @ vectors.conj().transpose(-1, -2)).to(self.dtype)

    def step_spatial(self, psi, envs, dt, damp_flat=None, lost=None):
        key = (tuple(envs), float(dt))
        repeat = key == self._spatial_key
        if not repeat:
            self._spatial_U = None
            self._spatial_key = key
        # Only retain an operator after its exact key repeats. A varying
        # envelope still needs just one tile of working memory.
        build_cache = repeat and self._cache_spatial and self._spatial_U is None
        cached = self._spatial_U
        if build_cache and self.chunk < self.P:
            self._spatial_U = psi.new_empty((self.P, self.K, self.K))
        for lo in range(0, self.P, self.chunk):
            hi = min(lo + self.chunk, self.P)
            U = (cached[lo:hi] if cached is not None
                 else self._spatial_matrix(lo, hi, envs, dt))
            if build_cache:
                if self.chunk == self.P:
                    self._spatial_U = U
                else:
                    self._spatial_U[lo:hi] = U
            chunk = psi[:, lo:hi, :]
            out = torch.einsum('cjk,bck->bcj', U, chunk)
            if damp_flat is not None:
                damp = damp_flat[lo:hi].view(-1, 1)
                if lost is not None:
                    lost += ((chunk.real.square() + chunk.imag.square())
                             * (1.0 - damp.square())).sum(dim=(1, 2)) * self.space.dv
                out.mul_(damp)
            chunk.copy_(out)
        return psi


# =====================================================================
# 观测量（与 grid_diagnostics.observe 同一套公式）
# =====================================================================
class BatchObservables:
    """批处理态的布居与低阶矩（一次 host 传输）。"""

    def __init__(self, g, space):
        self.space = space
        self.dv = space.dv
        self.z = torch.as_tensor(np.asarray(g['z'], float),
                                 dtype=space.real, device=space.device)
        self.kx, self.ky, self.kz = [
            torch.as_tensor(np.asarray(g['k' + a], float),
                            dtype=space.real, device=space.device)
            for a in 'xyz']
        self.kx2, self.ky2, self.kz2 = self.kx**2, self.ky**2, self.kz**2

    def observe(self, amp, *, mean_vector=False):
        """返回设备上的 pops (B,n)、moments (B,4)。mean_vector 附加三轴平均动量。

        moments = (⟨z⟩, ⟨kz⟩, Var(kz), ⟨k²⟩)，与 ``GridDiagnostics.observe`` 同义。
        """
        density = amp.real**2 + amp.imag**2                        # (B,x,y,z,n)
        pops = density.sum(dim=(1, 2, 3)) * self.dv                # (B,n)
        spec = torch.abs(torch.fft.fftn(amp, dim=(1, 2, 3)))**2    # (B,kx,ky,kz,n)
        # 与 GridDiagnostics 同义：动量分布先对内态求和，再做边缘
        kz = spec.sum(dim=(1, 2, 4))                               # (B,kz)
        kxy = spec.sum(dim=(3, 4))                                 # (B,kx,ky)
        kx = kxy.sum(dim=2)                                        # (B,kx)
        ky = kxy.sum(dim=1)                                        # (B,ky)
        total = spec.sum(dim=(1, 2, 3, 4))                         # (B,)
        rho = density.sum(dim=4)                                   # (B,x,y,z)
        z_mean = (rho * self.z).sum(dim=(1, 2, 3)) * self.dv
        total = torch.where(total > 0, total, 1.0)
        kz_mean = (kz * self.kz).sum(dim=1) / total
        kz_var = (kz * (self.kz - kz_mean[:, None])**2).sum(dim=1) / total
        k2 = ((kx * self.kx2).sum(dim=1) + (ky * self.ky2).sum(dim=1)
              + (kz * self.kz2).sum(dim=1)) / total
        moments = torch.stack([z_mean, kz_mean, kz_var, k2], dim=1)
        observed = pops.to(torch.float64), moments.to(torch.float64)
        if mean_vector:
            k_mean = torch.stack(((kx * self.kx).sum(dim=1) / total,
                                  (ky * self.ky).sum(dim=1) / total, kz_mean), dim=1)
            return *observed, k_mean.to(torch.float64)
        return observed
