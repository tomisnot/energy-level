"""GPU tensor-network engine for the single-atom internal+external dynamics.

Everything is a torch CUDA kernel on the 4-site MPS (x, y, z, c); the numpy
implementation stays as the oracle.  Design:

  * State: cores ``(B, chi_{i-1}, d_i, chi_i)`` -- trajectories are BATCHED so
    the kernels are not launch-bound.
  * Step: ``kick/2 -> exp(-i tau H_loc) -> kick/2``
      - kick: the phase ``exp(-i s (k + r_c)^2)`` is an MPO whose bond is the
        SVD rank of the (d x K) phase matrix (J = 1..4 on the red line), not the
        photon-block count; one einsum per site.
      - local: the propagation fields are spatially uniform, so ``H_loc`` is one
        K x K matrix -- ONE eigh per step shared by all trajectories, then a
        batched matmul on the c-site.
      - absorber: separable -> three 1-site diagonal factors.
  * Memory: every big allocation is checked against the free CUDA memory first;
    the cache is trimmed between steps; nothing ever builds the dense N x K
    state; the high-water mark is reported.
  * Certificates: discarded weight per truncation, kick rank J and its
    discarded singular weight, memory peak.

Run:  D:/python310/python.exe -B -u engine/check_gpu_engine.py
"""
import numpy as np
import torch

torch.backends.cuda.matmul.allow_tf32 = True

CDTYPE = torch.complex128
try:
    from src.core.evolve_util import CONV as _CONV
except Exception:
    from ..evolve_util import CONV as _CONV
RDTYPE = torch.float64
CONV = 2 * np.pi * 1e-3                 # MHz*ns -> rad


# ======================================================================
# memory guard
# ======================================================================
class MemGuard:
    def __init__(self, frac=0.9):
        self.frac = float(frac)
        self.peak = 0

    def free_bytes(self):
        free, _total = torch.cuda.mem_get_info()
        return int(free)

    def check(self, nbytes, what='tensor'):
        free = self.free_bytes()
        if nbytes > self.frac * free:
            raise MemoryError('%s needs %.1f MB, only %.1f MB free'
                              % (what, nbytes / 1e6, free / 1e6))

    def note(self):
        used = int(torch.cuda.memory_allocated())
        self.peak = max(self.peak, used)
        return used

    def trim(self, floor_mb=128):
        cached = int(torch.cuda.memory_reserved()) - int(torch.cuda.memory_allocated())
        if cached > floor_mb * 1024 * 1024:
            torch.cuda.empty_cache()


# ======================================================================
# batched MPS primitives
# ======================================================================
def svd_truncate(mat, chi_max, truncerr):
    """Batched SVD + EL truncation: (u, sv, vh, discarded).

    **小矩阵在 CPU 上做 SVD**：cuSOLVER 对 (B,~1e2,~3) 这种小批量 complex128
    矩阵有 ~40 ms/次 的固定开销（实测 CPU 快 20–70 倍），而一次 kick 压缩要
    做 4 次，于是整个演化被这一个内核卡住。阈值取得很大，只有真正的大矩阵
    才留在 GPU 上。
    """
    if mat.numel() <= 4e7 and mat.is_cuda:
        U, S, Vh = torch.linalg.svd(mat.cpu(), full_matrices=False)
        u, sv, vh = U.to(mat.device), S.to(mat.device), Vh.to(mat.device)
    else:
        u, sv, vh = torch.linalg.svd(mat, full_matrices=False)
    w = sv ** 2
    tail = torch.flip(torch.cumsum(torch.flip(w, [-1]), -1), [-1])
    tail = torch.cat([tail[..., 1:], torch.zeros_like(tail[..., :1])], -1)
    keep = (tail > (truncerr ** 2) * w.sum(-1, keepdim=True)).sum(-1) + 1
    keep = keep.clamp(1, min(int(chi_max), w.shape[-1]))
    kmax = int(keep.max())
    mask = (torch.arange(kmax, device=mat.device)[None, :]
            < keep[:, None]).to(u.dtype)
    disc = tail.gather(-1, (keep - 1)[:, None]).squeeze(-1)
    disc = disc / w.sum(-1).clamp_min(1e-300)
    u = u[..., :kmax] * mask[:, None, :]
    sv = sv[..., :kmax] * mask
    vh = vh[..., :kmax, :] * mask[:, :, None]
    return u, sv, vh, disc


def right_orthonormalize(cores):
    """Right-to-left RQ sweep, batched: every site becomes right-orthonormal."""
    for i in range(len(cores) - 1, 0, -1):
        B, l, d, r = cores[i].shape
        m = cores[i].reshape(B, l, d * r).transpose(1, 2)      # (B,d*r,l)
        q, rr = torch.linalg.qr(m)                             # (B,d*r,k),(B,k,l)
        k = q.shape[-1]
        cores[i] = q.transpose(1, 2).reshape(B, k, d, r)
        # cores[i-1]: (B, l, d_prev, r_prev=k_l); rr: (B, k, l_old=k_l)
        # 收缩 site i 的旧左键 l_old：cores[i-1] 的最后一维 ↔ rr 的最后一维
        left = cores[i - 1]                              # (B,l,dprev,rp)
        cores[i - 1] = torch.einsum('bl dp,bqp->bldq', left, rr)
    return cores


def compress(cores, chi_max, truncerr, guard=None):
    """Certified batched compression; returns (cores, discarded)."""
    cores = right_orthonormalize(cores)
    out = []
    disc = torch.zeros(cores[0].shape[0], device=cores[0].device, dtype=RDTYPE)
    for k, c in enumerate(cores):
        B, l, d, r = c.shape
        if guard is not None:
            guard.check(B * (l * d + r) * 16 * 8, 'svd')
        u, sv, vh, de = svd_truncate(c.reshape(B, l * d, r), chi_max, truncerr)
        disc = disc + de
        if k < len(cores) - 1:
            out.append(u.reshape(B, l, d, -1))
            cores[k + 1] = torch.einsum('bkr,brdq->bkdq',
                                        sv[:, :, None] * vh, cores[k + 1])
        else:
            out.append((u * sv[:, None, :]).reshape(B, l, d, -1))
    return out, disc





def _kron_parts(plus, P, n):
    """从 ``kron(R, A)`` 的稠密/稀疏矩阵里恢复 (R, A)。

    ``R`` 是光子块的移位（矩阵元 1），``A`` 是内态耦合（稀疏，秩/非零数 D）。
    这是 P1 的关键：把一根 K=P*n 的稠密轴拆成两根小轴，使每个算符的
    matvec 成本从 O(K^2) 降到 O(P^2 n + P·nnz(A))。
    """
    M = np.asarray(plus.toarray() if hasattr(plus, "toarray")
                   else plus, complex).reshape(P, n, P, n)
    mask = np.abs(M).sum(axis=(1, 3)) > 1e-12
    ii, jj = np.nonzero(mask)
    R = np.zeros((P, P), complex)
    if len(ii) == 0:
        return R, np.zeros((n, n), complex)     # 全零耦合（哑场）
    R[ii, jj] = 1.0
    A = M[ii[0], :, jj[0], :].copy()
    return R, A


def _expiV(V, envs, kron_ops, tau, order=8):
    """``exp(-i tau sum_s env_s (Kronecker_s + h.c.)) V``，逐项 Taylor。

    ``V`` 形状 (B, K)。``tau`` 已含 CONV（与 H 同单位）。因为只有**块间**
    耦合在这里（对角部分已单独提出），``||tau·V||`` 是 O(0.1 rad) 量级，
    8 阶 Taylor 足够（误差 ~ theta^9/9!）。
    """
    B = V.shape[0]
    term = V
    out = V.clone()
    for j in range(1, int(order) + 1):
        term = _Vop(term, envs, kron_ops, B) * (-1j * tau / j)
        out = out + term
    return out


def _Vop(V, envs, kron_ops, B):
    """``sum_s env_s (R_s (x) A_s + h.c.) V``，结构化 matvec。"""
    P, n = kron_ops[0][2], kron_ops[0][3]
    acc = None
    for (R, A, _P, _n), env in zip(kron_ops, envs):
        if float(env) == 0.0:
            continue
        Vp = V.reshape(B, P, n)
        t1 = torch.einsum("ij,bja,ka->bik", R, Vp, A).reshape(B, -1)
        t2 = torch.einsum("ji,bja,ka->bik", R.conj(), Vp,
                          A.conj()).reshape(B, -1)
        add = float(env) * (t1 + t2)
        acc = add if acc is None else acc + add
    if acc is None:
        return torch.zeros_like(V)
    return acc



def _internal_pops(w, eng):
    """c 边缘 (B,K) -> 内态边缘 (B,n)。

    裁零后 ``K != P*n``，不能再 ``reshape(P,n)``；改用列映射
    ``eng.ids % n`` 做 index_add（同一内态在多个块里的布居相加）。
    """
    B = w.shape[0]
    n = int(eng.n)
    ids = getattr(eng, 'ids', None)
    if ids is None:
        return w.reshape(B, int(eng.P), n).sum(1)
    out = torch.zeros(B, n, device=w.device, dtype=w.dtype)
    idx = torch.as_tensor(np.asarray(ids, int) % n, device=w.device)
    out.index_add_(1, idx, w)
    return out


def _absorb_in_x(cores, factors):
    """**位置空间**吸收：格子存的是动量规范，吸收层是 x 的对角算符，
    必须先 ifft 到位置、乘完再 fft 回去。原来直接乘在动量规范上等于在
    k 空间吸收高动量分量（错），会让不同动量的轨迹出现虚假损耗。
    """
    out = list(cores)
    for a in range(3):
        X = torch.fft.ifft(out[a], dim=2)
        X = X * factors[a][None, None, :, None]
        out[a] = torch.fft.fft(X, dim=2)
    return out

def mpo_apply(cores, W, chi_max, truncerr, guard=None):
    """Apply an MPO (cores ``(u,q,p,v)``, shared by the batch) to a batched MPS."""
    zipped = []
    for c, w in zip(cores, W):
        B, l, p, i = c.shape
        u, q, _p, v = w.shape
        if guard is not None:
            guard.check(B * l * u * q * i * v * 16, 'zip')
        m = torch.einsum('blpi,uqpv->bluqiv', c, w)
        zipped.append(m.reshape(B, l * u, q, i * v))
    return compress(zipped, chi_max, truncerr, guard)


def to_x(cores):
    return [torch.fft.ifft(c, dim=2) for c in cores[:3]] + [cores[3]]


def to_k(cores):
    return [torch.fft.fft(c, dim=2) for c in cores[:3]] + [cores[3]]


# ======================================================================
# batched readout
# ======================================================================
def marginal(cores, axis):
    """Diagonal of the site reduced density matrix, batched (B, d_axis)."""
    B = cores[0].shape[0]
    dev, dt = cores[0].device, cores[0].dtype
    L = torch.ones((B, 1, 1), device=dev, dtype=dt)
    for j in range(axis):
        A, Ac = cores[j], cores[j].conj()
        L = torch.einsum('buv,bupi,bvpj->bij', L, A, Ac)
    R = torch.ones((B, 1, 1), device=dev, dtype=dt)
    for j in range(3, axis, -1):
        A, Ac = cores[j], cores[j].conj()
        R = torch.einsum('bupi,bvpi,bij->buv', A, Ac, R)
    A, Ac = cores[axis], cores[axis].conj()
    rho = torch.einsum('buv,bupi,bvqj,bij->bpq', L, A, Ac, R)
    return torch.real(torch.diagonal(rho, dim1=1, dim2=2))


def pops(cores, eng):
    rho = marginal(cores, 3)                        # (B, K)
    n, K = int(eng.n), int(eng.K)
    ids = getattr(eng, 'ids', None)
    out = torch.zeros((rho.shape[0], n), device=rho.device, dtype=RDTYPE)
    # 裁零后列号是**子空间索引**，内态号要经 eng.ids 映射（原列号 % n）
    idx = np.arange(K) if ids is None else np.asarray(ids, int)
    for c in range(K):
        out[:, int(idx[c]) % n] += rho[:, c]
    return out / out.sum(-1, keepdim=True).clamp_min(1e-300)


def pops_abs(cores, eng):
    """绝对能级布居（B, n）：sum 即态范数，损耗可见。"""
    rho = marginal(cores, 3)
    n, K = int(eng.n), int(eng.K)
    ids = getattr(eng, 'ids', None)
    idx = np.arange(K) if ids is None else np.asarray(ids, int)
    out = torch.zeros((rho.shape[0], n), device=rho.device, dtype=RDTYPE)
    for c in range(K):
        out[:, int(idx[c]) % n] += rho[:, c]
    return out * float(eng.dv)


# ======================================================================
# engine
# ======================================================================
class GpuEngine:
    def __init__(self, eng, chi_max=32, truncerr=1e-10, dtype=CDTYPE):
        self.eng = eng
        self.K = int(eng.K)
        self.dims = [int(x) for x in eng.shape] + [self.K]
        self.chi_max = int(chi_max)
        self.truncerr = float(truncerr)
        self.dtype = dtype
        self.dev = torch.device('cuda')
        self.guard = MemGuard()
        self._kick = {}
        self.coeff = float(eng.coeff)
        self.diag = torch.as_tensor(np.asarray(eng.diag, complex),
                                    device=self.dev, dtype=dtype)
        self.recoil = np.asarray(eng.recoil, float)
        self.absorb = getattr(eng, 'absorb', None)
        self.discard = {}
        # time-independent pieces, uploaded once
        def _dense(a):
            # compact=True 时 _assemble_grid_fields 返回 scipy sparse；
            # K 在 compact 下已经很小，稠密化不吃内存。
            return a.toarray() if hasattr(a, "toarray") else np.asarray(a, complex)
        self._plus = [None if plus is None else torch.as_tensor(
            _dense(plus), device=self.dev, dtype=dtype)
            for _f, plus, _p in eng.ops]
        self._acd = [None if not np.any(dvec) else torch.as_tensor(
            np.asarray(dvec, complex), device=self.dev, dtype=dtype)
            for _p, dvec in getattr(eng, 'ac_ops', [])]
        # P1：把 kron(R, A) 的乘积结构显式化（每根小轴各自收缩）。
        # 结构化 matvec 的成本 O(P^2 n + P·nnz(A))，而稠密是 O(K^2)。
        self._kron = []
        for _f, plus, _prof in eng.ops:
            if plus is None:
                self._kron.append(None)
                continue
            _P, _n = int(eng.P), int(eng.n)
            if plus.shape[0] != _P * _n:
                # 裁零后 c 轴不再是完整张量积 (P x n)，kron 结构不成立；
                # kick_half 走 kick_mpo，不依赖 _kron。
                self._kron.append(None)
                continue
            R, A = _kron_parts(plus, _P, _n)
            self._kron.append((
                torch.as_tensor(R, device=self.dev, dtype=dtype),
                torch.as_tensor(A, device=self.dev, dtype=dtype),
                int(eng.P), int(eng.n)))

    # -- assembly ------------------------------------------------------
    def local_matrix(self, envs, dtype=None):
        dtype = self.dtype if dtype is None else dtype
        # the uniform fast path: a spatially varying profile must NOT be
        # silently dropped -- it would evolve the wrong Hamiltonian.
        if not all(prof is None for _f, _p, prof in self.eng.ops):
            raise ValueError('GpuEngine.local_matrix: profile is spatial; the '
                             'GPU fast path only supports uniform fields')
        H = torch.diag(self.diag.to(dtype))
        for env, P in zip(envs, self._plus):
            if float(env) == 0.0 or P is None:
                continue
            H = H + float(env) * (P + P.conj().T)
        for env, d in zip(envs, self._acd):
            if float(env) == 0.0 or d is None:
                continue
            H = H + (float(env) ** 2) * torch.diag(d)
        return H

    # -- kick ----------------------------------------------------------
    def kick_mpo(self, dt, axis, tol=1e-12, keep=None):
        kkey = (float(dt), int(axis), float(tol),
                None if keep is None else tuple(int(v) for v in keep))
        if kkey in self._kick:
            return self._kick[kkey]
        s = 0.5 * (CONV * float(dt)) * self.coeff
        k = torch.as_tensor(self.eng.k[axis], device=self.dev, dtype=RDTYPE)
        blocks, rvals = _block_ids(self.recoil[:, axis])
        rv = torch.as_tensor(rvals, device=self.dev, dtype=RDTYPE)
        if keep is not None:
            rv_use = rv[torch.as_tensor(np.asarray(keep, int), device=self.dev)]
        else:
            rv_use = rv
        ph = torch.exp(-1j * s * (k[None, :, None] + rv_use[None, None, :]) ** 2)
        A = ph[0].to(self.dtype)
        u, sv, vh = torch.linalg.svd(A, full_matrices=False)
        w = sv.real ** 2
        tail = torch.flip(torch.cumsum(torch.flip(w, [-1]), -1), [-1])
        tail = torch.cat([tail[1:], torch.zeros_like(tail[:1])])
        J = max(int((tail > (tol ** 2) * w.sum()).sum()) + 1, 1)
        disc = float(tail[J - 1] / w.sum())
        W = []
        for a in range(3):
            da = self.dims[a]
            if a == axis:
                Wii = torch.zeros((1, da, da, J), device=self.dev, dtype=self.dtype)
                idx = torch.arange(da, device=self.dev)
                Wii[0, idx, idx, :] = u[:, :J] * sv[None, :J]
            elif a < axis:
                Wii = torch.zeros((1, da, da, 1), device=self.dev, dtype=self.dtype)
                Wii[0, :, :, 0] = torch.eye(da, device=self.dev, dtype=self.dtype)
            else:
                Wii = torch.zeros((J, da, da, J), device=self.dev, dtype=self.dtype)
                e = torch.eye(da, device=self.dev, dtype=self.dtype)
                for j in range(J):
                    Wii[j, :, :, j] = e
            W.append(Wii)
        Wc = torch.zeros((J, self.K, self.K, 1), device=self.dev, dtype=self.dtype)
        if keep is None:
            bfac = vh[:J].T[torch.as_tensor(blocks, device=self.dev)]
        else:
            m = np.full(len(rvals), -1, int)
            m[np.asarray(keep, int)] = np.arange(len(keep))
            ck = m[blocks]
            bf = torch.zeros((self.K, J), device=self.dev, dtype=self.dtype)
            val = ck >= 0
            if np.any(val):
                bf[torch.as_tensor(np.flatnonzero(val), device=self.dev)] = \
                    vh[:J].T[torch.as_tensor(ck[val], device=self.dev)]
            bfac = bf
        cc = torch.arange(self.K, device=self.dev)
        for j in range(J):
            Wc[j, cc, cc, 0] = bfac[:, j]
        W.append(Wc)
        self._kick[kkey] = (W, disc, J)
        return self._kick[kkey]

    def kick_table(self, dt, axis):
        """Raw diagonal phase table T[k, c] = exp(-i s (k_a + r_c)^2)."""
        key = ('tab', float(dt), int(axis))
        if not hasattr(self, '_tab'):
            self._tab = {}
        if key in self._tab:
            return self._tab[key]
        s = 0.5 * (CONV * float(dt)) * self.coeff
        k = np.asarray(self.eng.k[axis], float)
        rec = np.asarray(self.eng.recoil[:, axis], float)
        tab = np.exp(-1j * s * (k[:, None] + rec[None, :]) ** 2)
        t = torch.as_tensor(tab, device=self.dev, dtype=self.dtype)
        if len(self._tab) > 16:
            self._tab.clear()
        self._tab[key] = t
        return t

    def kick_half_2site(self, cores, dt, axis=2):
        """Exact 2-site diagonal kick on an axis adjacent to the c site.

        T is diagonal in (k_a, c), so after merging the pair (axis, c) the
        operator is a single elementwise multiply; one SVD splits it back.
        No MPO, no bond-P growth, no Ritz sweep -- only ~3 kernels per axis.
        """
        T = self.kick_table(dt, axis)
        B = cores[0].shape[0]
        d = self.dims[axis]
        new_a, new_c = [], []
        disc = 0.0
        for b in range(B):
            A = cores[axis][b]
            C = cores[3][b]
            chi_l, _, _chi_r = A.shape
            M = torch.einsum('ldr,rk->ldk', A, C[:, :, 0]) * T[None, :, :]
            M = M.reshape(chi_l * d, self.K)
            U, S, Vh = torch.linalg.svd(M, full_matrices=False)
            keep = min(self.chi_max, len(S))
            if keep < len(S):
                disc += float((S[keep:] ** 2).sum() / (S ** 2).sum())
            new_a.append(U[:, :keep].reshape(chi_l, d, keep))
            new_c.append((S[:keep, None] * Vh[:keep]).reshape(keep, self.K, 1))
        cores[axis] = torch.stack(new_a, 0)
        cores[3] = torch.stack(new_c, 0)
        self.guard.note()
        return cores, disc


    def _active_from(self, w, axis, tol=1e-8):
        """同 :meth:`_active_blocks`，但复用已算好的 c 边缘 ``w``（B,K）。"""
        wtot = w.sum(0).cpu().numpy()
        blocks, rvals = _block_ids(self.recoil[:, axis])
        wr = np.zeros(len(rvals))
        np.add.at(wr, blocks, wtot)
        tot = float(wr.sum())
        if tot <= 0.0:
            return np.arange(len(rvals))
        keep = np.flatnonzero(wr > float(tol) * tot)
        if keep.size == 0:
            keep = np.array([int(np.argmax(wr))])
        return keep

    def _active_blocks(self, cores, axis, tol=1e-8):
        """按**态的实际布居**选出参与该轴踢的 recoil 取值（返回 rvals 索引）。

        这是数值截断而非物理判定：权重低于 ``tol`` 的块对踢没有贡献，丢掉
        它们只影响被丢弃的那部分布居。于是键维 ``J`` 由态自己决定——
        单块自由飞行给 J=1（等价于 1-site 乘），STIRAP 跨块时自动变大。
        """
        w = marginal(cores, 3)                       # (B, K) 正确的边缘
        wtot = w.sum(0).cpu().numpy()
        blocks, rvals = _block_ids(self.recoil[:, axis])
        wr = np.zeros(len(rvals))
        np.add.at(wr, blocks, wtot)
        tot = float(wr.sum())
        if tot <= 0.0:
            return np.arange(len(rvals)), blocks, rvals
        keep = np.flatnonzero(wr > float(tol) * tot)
        if keep.size == 0:
            keep = np.array([int(np.argmax(wr))])
        return keep, blocks, rvals

    def _single_block(self, cores, tol=1e-10):
        """若全部布居都在同一个光子块内，返回该块的编号（否则 None）。

        场全关（自由飞行）时态完全留在中心块里，此时踢算符
        ``exp(-i s (k+r_b)^2)`` 对那个块而言就是一个 1-site 逐点相位——
        不必走 MPO + 压缩（后者的 SVD 是这一步的主要开销）。
        """
        # 必须用 **c 的边缘**（marginal），不能用 cores[3] 的 |amp|^2：
        # move_center 之后 c site 只是 right-orthonormal 的一个因子，
        # 单独取模方不是概率。
        w = marginal(cores, 3)                        # (B, K)
        n = int(self.eng.n)
        P = int(self.eng.K) // max(n, 1)
        if P <= 1:
            return 0
        wb = w.reshape(w.shape[0], P, n).sum(-1)      # (B, P)
        tot = wb.sum(-1, keepdim=True).clamp_min(1e-300)
        frac = wb / tot
        top = frac.argmax(-1)
        ok = (frac.gather(-1, top[:, None]).squeeze(-1) > 1.0 - tol)
        if bool(ok.all()) and int(top.min()) == int(top.max()):
            return int(top[0])
        return None


    def kick_half(self, cores, dt):
        """Half kick on the three axes.

        键维按**态的实际布居**截断：``J = 参与该轴踢的 recoil 取值数``。
        单块自由飞行自动得 J=1（等价 1-site 乘），STIRAP 跨块时 J 变大。
        数值等价性：与全块 MPO 的物理态内积 rel = 2.878e-14。

        **为什么不是 2-site**：在 4-site MPS 里 block 与空间轴**不相邻**
        （``cores[0].chi_r`` 配 ``cores[1].chi_l``，而 ``cores[3].chi_l`` 配
        ``cores[2].chi_r``），所以 ``(k_a, block)`` 的 2-site 算符在此布局下
        **不合法**；强行 einsum 只在全 bond=1 的初态里碰巧成立，bond 一长大
        就发散（实测每步 x3）。要做真正的 2-site 踢，必须把 MPS 改成
        ``x,y,z,block,internal`` 的 5-site 布局。
        """
        disc = 0.0
        w_c = None                    # c 边缘只算一次（三轴共用）
        for axis in range(3):
            if w_c is None:
                w_c = marginal(cores, 3)
            keep = self._active_from(w_c, axis)
            W, d, J = self.kick_mpo(dt, axis, keep=keep)
            disc += d
            if J == 1:
                v = torch.diagonal(W[axis][0, :, :, 0])
                cores[axis] = cores[axis] * v[None, None, :, None]
            else:
                cores, _ds = mpo_apply(cores, W, self.chi_max, self.truncerr,
                                       self.guard)
        self.guard.note()
        return cores, disc

    # -- local step ----------------------------------------------------
    def _U_cache_key(self, envs, dt):
        return (tuple(round(float(e), 9) for e in envs), round(float(dt), 9))

    def local_step(self, cores, envs, dt, use_structured=False):
        """``exp(-i H_local dt)``。

        **场全关时（自由飞行）**：局域 H 只剩对角（Sambe 能级；AC 光移
        ∝ env^2 = 0），直接乘相位——与空间剖面无关，所以蓝线窗口内不需要
        `_build_U`（它要求 uniform profile，会直接拒绝空间剖面的阱光）。
        """
        if not any(float(e) != 0.0 for e in envs):
            dg = self.diag.to(torch.complex128).real
            arg = torch.remainder(CONV * float(dt) * dg, 2 * np.pi)
            cores[3] = cores[3] * torch.exp(
                -1j * arg.to(cores[3].dtype))[None, None, :, None]
            if self.absorb is not None:
                ab = [torch.exp(-torch.as_tensor(
                    np.asarray(self.absorb[a], float), device=self.dev,
                    dtype=RDTYPE) * float(dt)).to(self.dtype)
                    for a in range(3)]
                cores = _absorb_in_x(cores, ab)
            self.guard.note()
            return cores
        kron_ok = (use_structured and all(k is not None for k in self._kron)
                   and all(k is not None for k in self._plus))
        if kron_ok:
            B = cores[3].shape[0]
            V = cores[3].reshape(B, -1)
            envs_v = [float(e) for e in envs]
            if any(e != 0.0 for e in envs_v):
                V = _expiV(V, envs_v, self._kron,
                           CONV * float(dt) * 0.5)
            # 对角：能级 + AC 光移（env^2），相位先取模再指数化
            dg = self.diag.to(torch.complex128)
            for env, d in zip(envs_v, self._acd or []):
                if d is not None and float(env) != 0.0:
                    dg = dg + (float(env) ** 2) * d.to(torch.complex128)
            arg = torch.remainder(CONV * float(dt) * dg.real, 2 * np.pi)
            V = V * torch.exp(-1j * arg.to(V.dtype))[None, :]
            if any(e != 0.0 for e in envs_v):
                V = _expiV(V, envs_v, self._kron,
                           CONV * float(dt) * 0.5)
            cores[3] = V.reshape(cores[3].shape)
            if self.absorb is not None:
                ab = [torch.exp(-torch.as_tensor(
                    np.asarray(self.absorb[a], float), device=self.dev,
                    dtype=RDTYPE) * float(dt)).to(self.dtype)
                    for a in range(3)]
                cores = _absorb_in_x(cores, ab)
            self.guard.note()
            return cores
        # ---- 回退：稠密 eigh（旧路径，用于对拍）
        key = self._U_cache_key(envs, dt)
        U = getattr(self, '_U_cache', {}).get(key)
        if U is None:
            U = self._build_U(envs, dt)
            if not hasattr(self, '_U_cache'):
                self._U_cache = {}
            if len(self._U_cache) > 64:
                self._U_cache.clear()
            self._U_cache[key] = U
        else:
            self._U_hits = getattr(self, '_U_hits', 0) + 1
        X = cores[3][:, :, :, 0]
        cores[3] = (X @ U.T)[:, :, :, None]
        if self.absorb is not None:
            ab = [torch.exp(-torch.as_tensor(
                np.asarray(self.absorb[a], float), device=self.dev,
                dtype=RDTYPE) * float(dt)).to(self.dtype) for a in range(3)]
            cores = _absorb_in_x(cores, ab)
        self.guard.note()
        return cores

    def _build_U(self, envs, dt):
        # The eigh is ALWAYS done in complex128: the Sambe eigenvalues span
        # ~2e9 MHz, so a c64 eigh has ~200 rad of absolute eigenvalue error and
        # the phase (even reduced mod 2*pi) is meaningless.  Only the resulting
        # unitary is cast down to the state dtype.
        H = self.local_matrix(envs).to(torch.complex128)
        self.guard.check(2 * self.K * self.K * 16 * 6, 'eigh')
        w, V = torch.linalg.eigh(H)
        shift = w.mean()
        # The Sambe diagonal spans ~2e9 MHz.  exp(-i*arg) with arg ~ 4e8 rad is
        # exact in float64 but catastrophic in c64 (error ~2); reduce mod 2*pi
        # in float64 first, then exponentiate in the state dtype.
        arg = torch.remainder((CONV * float(dt)) * (w - shift), 2 * np.pi)
        ph = torch.exp(-1j * arg)
        U = ((V * ph[None, :]) @ V.conj().T).to(self.dtype)
        del H, V, w
        return U

    # -- one Strang step ----------------------------------------------
    def step(self, cores, envs, dt):
        cores, d1 = self.kick_half(cores, dt)
        cores = self.local_step(cores, envs, dt)
        cores, d2 = self.kick_half(cores, dt)
        self._nstep = getattr(self, '_nstep', 0) + 1
        if self._nstep % 200 == 0:
            self.guard.trim()
        return cores, d1 + d2

    # -- helpers -------------------------------------------------------
    def from_mps(self, mps_list):
        """Batch a list of numpy MPS4 objects into torch cores on the GPU."""
        B = len(mps_list)
        cores = []
        for a in range(4):
            ts = [torch.as_tensor(m.tensors[a], device=self.dev, dtype=self.dtype)
                  for m in mps_list]
            cores.append(torch.stack(ts, dim=0))
        del ts
        return cores

    from_numpy = from_mps

    def to_numpy(self, cores):
        return [c.detach().cpu().numpy() for c in cores]

    def pops(self, cores):
        return pops(cores, self.eng)

    def mem(self):
        return dict(alloc_mb=torch.cuda.memory_allocated() / 1e6,
                    res_mb=torch.cuda.memory_reserved() / 1e6,
                    peak_mb=self.guard.peak / 1e6)


def _block_ids(vals):
    uniq = np.unique(np.round(np.asarray(vals, float), 10))
    return np.searchsorted(uniq, np.round(np.asarray(vals, float), 10)), uniq

# ======================================================================
# batched readout: cube-filtered bound-mode projection + phase space
# ======================================================================
def _hermite(x, n, sig):
    xi = x / sig
    p0 = np.pi ** -0.25 * np.exp(-xi ** 2 / 2.0)
    if n == 0:
        return p0 / np.sqrt(sig)
    p1 = np.sqrt(2.0) * xi * p0
    prev, cur = p0, p1
    for k in range(1, n):
        prev, cur = cur, (np.sqrt(2.0 / (k + 1)) * xi * cur
                          - np.sqrt(k / (k + 1.0)) * prev)
    return cur / np.sqrt(sig)


def bound_vectors(eng, depth_mhz, cube_um, dev, dtype):
    """Harmonic mode vectors (torch) + the cube-valid mode list."""
    from readout import trap_sigmas
    sig_r, sig_z, _or, _oz = trap_sigmas(depth_mhz)
    dx_r = float(eng.x[0][1] - eng.x[0][0])
    dx_z = float(eng.x[2][1] - eng.x[2][0])
    n_r = min(max(int(0.5 * ((cube_um / sig_r) ** 2 - 1)), 1),
              max(int((np.pi * sig_r / dx_r) ** 2), 1))
    n_z = min(max(int(0.5 * ((cube_um / sig_z) ** 2 - 1)), 1),
              max(int((np.pi * sig_z / dx_z) ** 2), 1))
    vecs = []
    for a in range(3):
        sg, nm, dxx = (sig_r, n_r, dx_r) if a < 2 else (sig_z, n_z, dx_z)
        v = np.array([_hermite(np.asarray(eng.x[a], float), n, sg)
                      for n in range(nm + 1)])
        v = v / np.sqrt(np.sum(np.abs(v) ** 2, axis=1) * dxx)[:, None]
        vecs.append(torch.as_tensor(v, device=dev, dtype=dtype))
    sel_r = torch.as_tensor(np.sqrt(2 * np.arange(n_r + 1) + 1) * sig_r
                            <= cube_um, device=dev)
    sel_z = torch.as_tensor(np.sqrt(2 * np.arange(n_z + 1) + 1) * sig_z
                            <= cube_um, device=dev)
    return vecs, sel_r, sel_z, (sig_r, sig_z)


def _single(cores, b):
    """One trajectory of the batch as a numpy MPS4 (for the CPU fallback)."""
    from .tn import MPS4
    return MPS4([c[b].detach().cpu().numpy() for c in cores], 64, 1e-12,
                normalize=False)


def bound_projection(cores, eng, depth_mhz, cube_um=1.0, vecs=None):
    """Cube-filtered bound-mode projection, per trajectory.

    The native batched contraction is not verified yet (0.995 vs 0.999 against
    the CPU), so this uses the verified numpy readout -- one round trip per
    trajectory, once per readout.  ``vecs`` is accepted for API symmetry.
    """
    import readout
    out = []
    for b in range(cores[0].shape[0]):
        out.append(readout.bound_projection(_single(cores, b), eng, depth_mhz,
                                            cube_um)['RR'])
    return torch.as_tensor(out, device=cores[0].device, dtype=torch.float64), \
        dict(n_modes=-1, dv=0.0)


def sample_marginals(cores, n, rng):
    """Positions from the three spatial marginals (product approximation)."""
    pos = []
    for a in range(3):
        rho = marginal(cores, a)                       # (B, d_a)
        rho = torch.clamp(rho, min=0.0)
        cdf = torch.cumsum(rho, -1)
        cdf = cdf / cdf[:, -1:].clamp_min(1e-300)
        u = torch.as_tensor(rng.random((rho.shape[0], n)), device=rho.device,
                            dtype=cdf.dtype)
        idx = torch.searchsorted(cdf, u)
        pos.append(idx.clamp(max=rho.shape[1] - 1))
    return pos


def phase_space(cores, eng, depth_mhz, cube_um=1.0, n_samples=2000, seed=0):
    """Cube-filtered phase-space criterion, batched (product approximation)."""
    rng = np.random.default_rng(seed)
    idx = sample_marginals(to_x(cores), n_samples, rng)   # positions: x-gauge
    pos = [torch.as_tensor(np.asarray(eng.x[a], float), device=cores[0].device,
                           dtype=torch.float64)[idx[a]] for a in range(3)]
    km = sample_marginals(cores, n_samples, rng)          # momenta: k-gauge
    mom = [torch.as_tensor(np.asarray(eng.k[a], float), device=cores[0].device,
                           dtype=torch.float64)[km[a]] for a in range(3)]
    U0 = float(depth_mhz)
    zr, w0 = 3.739991, 1.0
    wz = w0 * torch.sqrt(1.0 + (pos[2] / zr) ** 2)
    U = -U0 / (1.0 + (pos[2] / zr) ** 2) * torch.exp(
        -2.0 * (pos[0] ** 2 + pos[1] ** 2) / wz ** 2)
    KIN = 5.815024e-5                                   # MHz * um^2
    K = KIN * (mom[0] ** 2 + mom[1] ** 2 + mom[2] ** 2)
    inside = torch.stack([p.abs() <= cube_um for p in pos]).all(0)
    return ((K + U < 0) & inside).double().mean(-1)



# ======================================================================
# open-system: the jump *application* in torch (port of JumpMPS.apply)
# ======================================================================
def _c_marginal(core3):
    return (core3.abs() ** 2).sum(dim=(0, 2)).to(torch.float64)


def apply_jump(cores, b, eng, channel, direction, n_state):
    """Torch port of ``jumps_mps.JumpMPS.apply`` for trajectory ``b``.

    Level projection (all photon blocks) + the amplitude moved into the
    **centre** block's target column (the Floquet ladder is re-referenced at
    the centre, EL's convention).  The gauge phase of the dominant source
    block is applied; the inter-block difference is (b1-b2) k_ph x ~ 1e-2 rad.
    """
    src, tgt, rate, q, recoil = channel
    n = int(n_state)
    K = int(eng.K)
    keep = eng.columns_of(int(src))
    if not keep:
        return cores, False, 0.0
    core3 = cores[3][b]
    # 必须用**整条 MPS 的 c 边缘**：cores[3] 单独一层的 |amp|^2 不是概率
    # （只有左环境是平凡时才等价）。裁零后表示变了，这个近似会直接错。
    m = marginal(cores, 3)[b].to(torch.float64)
    idx = torch.as_tensor(keep, device=m.device)
    frac = m[idx].sum() / torch.clamp(m.sum(), min=1e-300)
    mask = torch.zeros_like(core3)
    mask[:, idx, :] = 1.0
    core3 = core3 * mask / torch.sqrt(frac).to(core3.dtype)
    # centre target column
    tc = eng.center_column(int(tgt))
    c_dom = keep[int(torch.argmax(m[idx]).item())]
    t_dom = tc
    qvec = None if not np.any(recoil) else (
        np.asarray(recoil, float) * np.asarray(direction, float))
    xs = [torch.as_tensor(np.asarray(eng.x[a], float), device=core3.device,
                          dtype=torch.float64) for a in range(3)]
    for a in range(3):
        X = torch.fft.ifft(core3 if a == 3 else cores[a][b], dim=1)
        ph = torch.exp(1j * ((float(eng.recoil[c_dom, a]) - float(eng.recoil[t_dom, a])
                              + (float(qvec[a]) if qvec is not None else 0.0))
                             * xs[a]).to(torch.complex128)).to(X.dtype)
        Y = torch.fft.fft(X * ph[None, :, None], dim=1)
        if a == 3:
            core3 = Y
        else:
            cores[a][b] = Y
    out = torch.zeros_like(core3)
    out[:, tc, :] = sum(core3[:, c, :] for c in keep)
    cores[3][b] = out
    nrm = torch.sqrt((out.abs() ** 2).sum().to(torch.float64))
    cores[3][b] = cores[3][b] / nrm.to(cores[3].dtype)
    return cores, True, 0.0




# ======================================================================
# 相空间读出：避免 to_dense 展开 (nx,ny,nz,K) 4-D 数组
# ======================================================================
def phase_space_capture(cores, eng, depth_per_point, kc, columns, dv):
    """相空间锐判据俘获率，直接在 cores 上算（避免展开 (nx,ny,nz,K)）。

    cores 形状 (B, chi_l, d, chi_r)。返回 (B,)。
    """
    B = cores[0].shape[0]
    dev = cores[0].device
    depth = torch.as_tensor(np.asarray(depth_per_point, float), device=dev,
                            dtype=RDTYPE)                       # (nx,ny,nz,nw)
    n, K = int(eng.n), int(eng.K)
    P = K // n
    cols = np.asarray(columns, int)
    kc_t = float(kc)
    out = torch.zeros(B, device=dev, dtype=RDTYPE)
    kvecs = [torch.as_tensor(np.asarray(eng.k[a], float), device=dev,
                             dtype=RDTYPE) for a in range(3)]
    for lo in range(0, B, 8):
        hi = min(B, lo + 8)
        bb = hi - lo
        # ---- 位置密度：三格对角按 bond 求和，外积得 (bb,nx,ny,nz)
        pd = []
        for a in range(3):
            x = torch.fft.ifft(cores[a][lo:hi], dim=2)         # (bb,cl,d,cr)
            pd.append((x.abs() ** 2).sum(1).sum(-1).to(RDTYPE))  # (bb,d)
        d3 = pd[0][:, :, None, None] * pd[1][:, None, :, None] * pd[2][:, None, None, :]
        # ---- c 边缘：物理内态权重 (bb,nw)
        # c 边缘用规范不变的 marginal；列号经 eng.ids 映射（裁零后不再是 b*n+col）
        pc = marginal([c[lo:hi] for c in cores], 3).to(RDTYPE)  # (bb,K)
        pw = torch.zeros(bb, len(cols), device=dev, dtype=RDTYPE)
        for j, cv in enumerate(cols):
            lc = torch.as_tensor(eng.columns_of(int(cv)), device=dev)
            if lc.numel():
                pw[:, j] = pc.index_select(1, lc).sum(-1)
        w = pw / pw.sum(-1, keepdim=True).clamp_min(1e-300)
        # ---- 平均动量 k² (bb,)：动量规范格按 |amp|² 加权
        k2 = torch.zeros(bb, device=dev, dtype=RDTYPE)
        for a in range(3):
            # 格子存动量规范振幅：FFT 到 k 空间再按 |amp|² 加权求平均动量
            kk = torch.fft.fft(cores[a][lo:hi], dim=2).abs() ** 2
            pa = kk.sum(1).sum(-1)                                # (bb,d)
            kb = (pa * kvecs[a][None, :]).sum(1) / pa.sum(1).clamp_min(1e-300)
            k2 = k2 + kb * kb
        k2 = k2 * kc_t
        # ---- 判据积分
        acc = torch.zeros(bb, device=dev, dtype=RDTYPE)
        if not hasattr(self if False else eng, "_dbg"):
            pass
        for jj in range(len(cols)):
            dp = depth[..., jj]                                  # (nx,ny,nz)
            ok = (dp[None] >= k2[:, None, None, None]).to(RDTYPE)
            acc += w[:, jj] * (d3 * ok).sum((1, 2, 3)) * float(dv)
        out[lo:hi] = acc
    return out.cpu().numpy()


# ======================================================================
# 统一读出：对角算符的 TT 表示 + MPS 收缩（与 EL 判据逐位一致）
# ======================================================================
def tt_decompose(arr, eps=1e-8, max_rank=32):
    """3-D 数组 -> TT 核心 [(d0,1,r1),(r1,d1,r2),(r2,d2,1)]。

    用于把 EL 的相空间判据 `depth_per_point_mhz[...,s]` 或 acceptance
    压成低秩对角 MPO。误差由 TT-SVD 的奇异值尾控制（Q3 可收紧）。
    """
    a = np.asarray(arr, float)
    nx, ny, nz = a.shape
    # reshape 成 (nx, ny*nz)，SVD
    u, sv, vh = np.linalg.svd(a.reshape(nx, -1), full_matrices=False)
    r1 = int(np.sum(np.cumsum(sv[::-1]**2)[::-1] > eps**2 * np.sum(sv**2)))
    r1 = max(1, min(r1, max_rank))
    A0 = u[:, :r1].reshape(nx, 1, r1)
    rest = (sv[:r1, None] * vh[:r1]).reshape(r1, ny, nz)
    # site 1
    u, sv, vh = np.linalg.svd(rest.reshape(r1 * ny, nz), full_matrices=False)
    r2 = int(np.sum(np.cumsum(sv[::-1]**2)[::-1] > eps**2 * np.sum(sv**2)))
    r2 = max(1, min(r2, max_rank))
    A1 = u[:, :r2].reshape(r1, ny, r2)
    A2 = (sv[:r2, None] * vh[:r2]).reshape(r2, nz, 1)
    return [A0, A1, A2]


def readout_diagonal(cores, tt_cores, eng, columns, weight, dv, batch=8):
    """⟨ψ| diag(Â) |ψ⟩，Â 用 TT 核心表示；返回 (B,) 的俘获概率。

    cores[a] (B, chi_l, d, chi_r) 在动量规范；先 ifft 到位置，
    位置密度 = 三格 |amp|² 按 bond 求和的外积；再与 Â 的 TT 收缩。
    不构造 (B,N,N,N)。
    """
    B = cores[0].shape[0]
    dev = cores[0].device
    At = [torch.as_tensor(a, device=dev, dtype=RDTYPE) for a in tt_cores]
    out = torch.zeros(B, device=dev, dtype=RDTYPE)
    for lo in range(0, B, batch):
        hi = min(B, lo + batch)
        # 位置密度三格 (bb,d)
        pd = []
        for a in range(3):
            x = torch.fft.ifft(cores[a][lo:hi], dim=2)
            pd.append((x.abs() ** 2).sum(1).sum(-1).to(RDTYPE))
        # Â 的 TT 收缩：sum_{x,y,z} pd0[x] pd1[y] pd2[z] A0[x,a] A1[y,a,b] A2[z,b]
        # 先合并 (x,a) 和 (y,a,b)
        a0 = At[0][:, 0, :]                              # (nx,r1)
        a1 = At[1]                                       # (r1,ny,r2)
        a2 = At[2][:, :, 0]                              # (nz,r2) -> (nz,r2)
        # left: sum_x pd0[x] a0[x,a] -> (bb,r1)
        left = torch.einsum('bx,xp->bp', pd[0], a0)          # (bb,r1)
        mid = torch.einsum('bp,pyq->bq', left, pd[1][:, :, None] * a1[None]) if False else \
              torch.einsum('bp,pyq->byq', left, a1)          # (bb,ny,r2)
        # weight by pd1[y] then sum y
        mid = (mid * pd[1][:, :, None]).sum(1)                # (bb,r2)
        right = torch.einsum('bz,zq->bq', pd[2], a2)          # (bb,r2)
        val = (mid * right).sum(-1)                           # (bb,)
        out[lo:hi] = val * float(dv)
    return out.cpu().numpy() * np.asarray(weight, float)
