# -*- coding: utf-8 -*-
"""张量网络形式的读出：**规范不变**的 MPS 收缩，不构造 (nx,ny,nz) 稠密数组。

两个物理模型与 EL 原实现逐位一致：

1. **相空间**（``src/core/grid_phase_space.PhaseSpaceReadout``）

       P = Σ_s Σ_r ρ_s(r) · a_s(r) · dv ,    ρ_s(r) = Σ_{c∈level s} |ψ(r,c)|²

   ``a_s`` 是 EL 的 ``acceptance``（``erf(v_th(r)/(σ_v√2))³``，即
   ``E + U(r) < 0`` 在热速度分布下的接受率）。EL 在**没有轨迹动量**时
   走的就是这条分支（``estimate`` 的 else 分支）；锐判据分支用
   ``mask = k²kc < depth_s(r)``，本模块以 ``acceptance`` 的形式给出同一
   物理判据的系综平均，不做别的近似。

2. **束缚模**（``src/core/grid_bound_modes.TrapBasis`` / ``grid_bound_projection``）

       P = Σ_b |⟨b|ψ_phys⟩|²

   ``b`` 是深阱的束缚模（网格上的 3-D 函数），``ψ_phys`` 是实验室帧振幅
   （含光子块规范相位 ``exp(-i nphase_b t)``，与 grid2 ``_Reconstructor``
   同一定义）。

实现要点（上一版 512 倍错误的根因）
----------------------------------
MPS 的 ``center`` 会把范数挤到某一个 site 上，因此**不能**对每个 core
单独 ``ifft`` 后做外积。正确做法是标准的 MPS-MPO-MPS 收缩：

    ⟨ψ| Â |ψ⟩ = Σ_{bond} L_{uvp} X_{u x a} X*_{v x b} T_{p x q} ...

它对 MPS 的 gauge/center 完全不敏感，且秩-1 时自动退化为外积。

复杂度：O(N·χ²·χ²·r_A)，N=格点数、χ=键维、r_A=算符 TT 秩。
相空间在 rank-1 态上是 O(N·r_A)，**不再是 O(N³)**。
"""
from __future__ import annotations

import numpy as np
import torch

RDTYPE = torch.float64

__all__ = [
    "tt_of", "x_cores", "expect_diag", "overlap_mode",
    "readout_acceptance", "readout_bound", "level_columns",
    "column_phase",
]


# ----------------------------------------------------------------------
def tt_of(field, eps=1e-10, max_rank=64):
    """3-D 场 → TT 核心 ``[(rL,d,rR)]``（numpy，TT-SVD）。

    误差由丢弃的奇异值尾控制：``Σ_{j>keep} s_j² ≤ eps² Σ s_j²``。
    """
    a = np.asarray(field)
    sh = a.shape
    if len(sh) != 3:
        raise ValueError("tt_of 需要 3-D 场，得到 %r" % (sh,))
    rest = a.reshape(sh[0], -1)
    cores, r = [], 1
    for i in range(2):
        rest = rest.reshape(r * sh[i], -1)
        u, s, vh = np.linalg.svd(rest, full_matrices=False)
        w = s ** 2
        if w.sum() > 0:
            tail = np.concatenate((np.cumsum(w[::-1])[::-1][1:], np.zeros(1)))
            keep = int(np.sum(tail[:max_rank - 1] > eps ** 2 * w.sum())) + 1
            keep = max(1, min(keep, max_rank, len(s)))
        else:
            keep = 1
        cores.append(u[:, :keep].reshape(r, sh[i], keep))
        rest = s[:keep, None] * vh[:keep]
        r = keep
    cores.append(rest.reshape(r, sh[2], 1))
    return cores


def x_cores(cores):
    """空间三格 ifft 到位置规范（c 格不动）。cores[a] = (B,χ_l,d,χ_r)。"""
    out = []
    for a in range(4):
        c = cores[a]
        out.append(torch.fft.ifft(c, dim=2) if a < 3 else c)
    return out


def orig_columns(eng):
    """子空间槽位 -> **原列号**（``P*n`` 编号）。

    裁零后 ``K`` 只是子空间维数，列号不再等于 ``块*n + 态``；内态号与块规范
    相位都必须经 ``eng.ids`` 换算回原列号。
    """
    K = int(eng.K)
    ids = getattr(eng, "ids", None)
    return np.arange(K, dtype=int) if ids is None else np.asarray(ids, int)


def level_columns(eng, level):
    """物理内态 ``level`` 在 Sambe 列空间里的所有列号（跨光子块）。"""
    n = int(eng.n)
    return np.flatnonzero(orig_columns(eng) % n == int(level)).astype(int)


def column_phase(eng, t_ns):
    """实验室帧的块规范相位 ``exp(-i(nphase_b - nphase_center)t)``，长度 K。"""
    n = int(eng.n)
    nphase = np.asarray(eng.geo["nphase"], float)
    nphase = nphase - nphase[int(eng.p_center)]
    blk = orig_columns(eng) // n
    return torch.as_tensor(np.exp(-1j * nphase[blk] * float(t_ns)))


# ----------------------------------------------------------------------
def expect_diag(cores, tt_A, proj_c, col_phase=None, x_gauge=True):
    """``⟨ψ| A(x,y,z) · P_c |ψ⟩``，规范不变，返回 (B,)。

    ``tt_A`` 是 A 的 TT 核心（3 个，numpy）；``proj_c`` 是 c 格的 0/1 投影
    向量（长度 K）。``col_phase`` 非空时先给 c 格乘上块规范相位（实验室帧）。

    ``x_gauge=False`` 时**不做 ifft**：此时 A 是动量空间的算符（例如 k 本身），
    因为空间格存储的是动量规范振幅。
    """
    X = x_cores(cores) if x_gauge else list(cores)
    if col_phase is not None:
        ph = torch.as_tensor(col_phase, device=X[3].device, dtype=X[3].dtype)
        X[3] = X[3] * ph[None, None, :, None]
    dev, dt = X[0].device, X[0].dtype
    B = X[0].shape[0]
    L = torch.ones((B, 1, 1, 1), device=dev, dtype=dt)
    for a in range(3):
        T = torch.as_tensor(np.asarray(tt_A[a]), device=dev, dtype=dt)
        # L[ψ_l, ψ_l*, r_prev]; X[ψ_l, x, ψ_r]; T[r_prev, x, r_next]
        L = torch.einsum("Buvp,Buxa,Bvxc,pxq->Bacq", L, X[a], X[a].conj(), T)
    L = L[..., 0]                                   # (B, r2, r2)
    X3 = X[3][..., 0]                               # (B, r2, K)
    p = torch.as_tensor(np.asarray(proj_c, float), device=dev, dtype=dt)
    val = torch.einsum("Buv,BuK,BvK,K->B", L, X3, X3.conj(), p)
    return val.real


def overlap_mode(cores, mode_tt, proj_c, col_phase=None):
    """``⟨b|ψ_phys⟩``（返回 (B,) 复数），b 由 TT 核心给出。"""
    X = x_cores(cores)
    if col_phase is not None:
        ph = torch.as_tensor(col_phase, device=X[3].device, dtype=X[3].dtype)
        X[3] = X[3] * ph[None, None, :, None]
    dev, dt = X[0].device, X[0].dtype
    B = X[0].shape[0]
    E = torch.ones((B, 1, 1), device=dev, dtype=dt)   # (B, ψ_bond, b_bond)
    for a in range(3):
        M = torch.as_tensor(np.asarray(mode_tt[a]), device=dev, dtype=dt)
        E = torch.einsum("Buv,Buxa,vxb->Bab", E, X[a], M.conj())
    E = E[..., 0]                                     # (B, r3)
    X3 = X[3][..., 0]                                 # (B, r3, K)
    p = torch.as_tensor(np.asarray(proj_c, float), device=dev, dtype=dt)
    return torch.einsum("Bu,BuK,K->B", E, X3, p)


# ----------------------------------------------------------------------
def readout_acceptance(cores, eng, acceptance, columns, dv, weight=1.0,
                       max_rank=64, eps=1e-10):
    """相空间读出（EL 的 acceptance 分支），返回 (B,)。

    ``acceptance`` 形状 (nx,ny,nz,n_col)，列与 ``columns`` 对齐（即 EL 的
    ``PhaseSpaceReadout.acceptance[..., wanted]``）。
    """
    from .tn import MPS4  # noqa: F401  (保持导入路径一致，便于类型检查)
    acc = np.asarray(acceptance, float)
    cols = np.asarray(columns, int)
    B = cores[0].shape[0]
    dev = cores[0].device
    tot = torch.zeros(B, device=dev, dtype=torch.float64)
    for j, lv in enumerate(cols):
        tt_A = tt_of(acc[..., j], eps=eps, max_rank=max_rank)
        proj = np.zeros(int(eng.K))
        proj[level_columns(eng, lv)] = 1.0
        tot = tot + expect_diag(cores, tt_A, proj).to(torch.float64)
    return (tot * float(dv) * float(weight)).cpu().numpy()


def readout_bound(cores, eng, modes, mode_levels, dv, t_ns=0.0,
                  weight=1.0):
    """束缚模读出 ``Σ_b |⟨b|ψ_phys⟩|²``，返回 (B,)。

    ``modes`` 是可迭代的 3-D 复场（每个束缚模，实验室帧，已含块相位与
    反冲移）；``mode_levels`` 给出每个模对应的物理内态号。
    """
    ph = column_phase(eng, t_ns)
    B = cores[0].shape[0]
    dev = cores[0].device
    tot = torch.zeros(B, device=dev, dtype=torch.float64)
    for m, lv in zip(modes, mode_levels):
        tt_b = tt_of(np.asarray(m, complex))
        proj = np.zeros(int(eng.K))
        proj[level_columns(eng, int(lv))] = 1.0
        ov = overlap_mode(cores, tt_b, proj, col_phase=ph)
        tot = tot + (ov.real ** 2 + ov.imag ** 2).to(torch.float64)
    # overlap_mode 返回 Σ_x b*(x)ψ(x)（未乘 dv），故 |⟨b|ψ⟩|² = |ov|²·dv²
    return (tot * float(dv) ** 2 * float(weight)).cpu().numpy()


def readout_sharp(cores, eng, depth_per_point, columns, dv, batch=64,
                  weight=1.0):
    """相空间**锐判据**读出 ``1[k²·kc < depth_s(r)]``，返回 (B,)。

    EL 生产路径用的就是这条（``PhaseSpaceReadout.estimate`` 的
    ``velocity_k_per_um`` 分支）。判据与 EL 逐位相同：

    * ``k``：每条轨迹的平均动量，从**动量规范**的空间格按 ``|amp|²`` 求期望
      （不再做多余 FFT——格子里本来就是动量规范）；
    * ``depth_s``：直接取 EL 的 ``depth_per_point_mhz``，不重算阱深。

    实现上按 z 切片收缩，内存 O(N²)，不构造 (B,N³) 的密度数组；
    对 rank-1 与 rank>1 都成立（对三个空间格的 |amp|² 按 bond 收缩）。
    """
    n, K = int(eng.n), int(eng.K)
    cols = np.asarray(columns, int)
    depth = np.asarray(depth_per_point, float)          # (nx,ny,nz,n_col)
    kc = float(eng.g["kinetic_coefficient"])
    B = cores[0].shape[0]
    dev = cores[0].device
    kvec = [torch.as_tensor(np.asarray(eng.k[a], float), device=dev,
                            dtype=RDTYPE) for a in range(3)]
    out = torch.zeros(B, device=dev, dtype=RDTYPE)
    for lo in range(0, B, batch):
        hi = min(B, lo + batch)
        bb = hi - lo
        # 位置帧三格
        X = [torch.fft.ifft(cores[a][lo:hi], dim=2) for a in range(3)]
        X3 = cores[3][lo:hi][..., 0]                     # (bb, r2, K) 动量规范即对角
        # 平均动量：**动量规范**下 K_a 是对角算符（格子本来就存动量规范），
        # 用规范不变的 ⟨ψ|K_a|ψ⟩/⟨ψ|ψ⟩ 求期望，避免对非 canonical 的 core
        # 做逐格 ifft 造成 512 倍的伪结果。
        k2 = torch.zeros(bb, device=dev, dtype=RDTYPE)
        ones = [np.ones((1, X[0].shape[2], 1)),
                np.ones((1, X[1].shape[2], 1)),
                np.ones((1, X[2].shape[2], 1))]
        proj_all = np.ones(K)
        norm = expect_diag(cores[lo:hi] if False else
                           [c[lo:hi] for c in cores], ones, proj_all,
                           x_gauge=False)
        for a in range(3):
            tk = [o.copy() for o in ones]
            tk[a] = np.asarray(eng.k[a], float).reshape(1, -1, 1)
            num = expect_diag([c[lo:hi] for c in cores], tk, proj_all,
                              x_gauge=False)
            kb = num / norm.clamp_min(1e-300)
            k2 = k2 + kb * kb
        energy = k2 * kc                                 # (bb,)
        # c 边缘（用**规范不变**的 marginal，不能拿 cores[3] 的 |amp|^2 当概率），
        # 再按 level_columns 把每个内态在**所有光子块**上的布居加起来。
        # 裁零后列号是子空间槽位，不能再用 ``b*n + cols`` 枚举块。
        from .tgpu import marginal as _marg
        pc = _marg([c[lo:hi] for c in cores], 3).to(RDTYPE)          # (bb,K)
        pw = torch.zeros(bb, len(cols), device=dev, dtype=RDTYPE)
        for j in range(len(cols)):
            lc = torch.as_tensor(level_columns(eng, int(cols[j]), ),
                                 device=dev)
            if lc.numel():
                pw[:, j] = pc.index_select(1, lc).sum(-1)
        w = pw / pw.sum(-1, keepdim=True).clamp_min(1e-300)
        nx, ny, nz = (X[0].shape[2], X[1].shape[2], X[2].shape[2])
        acc = torch.zeros(bb, device=dev, dtype=RDTYPE)
        # 跳过该批中**全零权重**的内态列（蓝线只有 mF=+2 有布居，
        # 另 4 个态的密度恒为 0）。这是数值截断，不是物理判定。
        col_tot = pw.sum(0)
        active = (col_tot > 1e-12 * col_tot.sum().clamp_min(1e-300)).nonzero()
        active = [int(v) for v in active.reshape(-1)]
        if not active:
            active = [int(col_tot.argmax())]
        for j in active:
            _lv = cols[j]
            proj = torch.zeros(K, device=dev, dtype=X3.dtype)
            proj[torch.as_tensor(level_columns(eng, int(cols[j])), device=dev)] = 1.0
            # 目标列上的 Gram：G[z,d,e] = Σ_c X3[z,d,c] X3[z,e,c]* proj[c]
            G = torch.einsum("zdc,zec,c->zde", X3, X3.conj(), proj).real.to(RDTYPE)
            dp = torch.as_tensor(depth[..., j], device=dev, dtype=RDTYPE)
            mask = (dp[None] >= energy[:, None, None, None]).to(RDTYPE)
            X0 = X[0][:, 0, :, :]                          # (z, nx, a)
            for kz in range(nz):
                X2k = X[2][:, :, kz, :]                    # (z, b, d)
                # M[z,x,y,d] = Σ_{a,b} X0[z,x,a] X1[z,a,y,b] X2k[z,b,d]
                M = torch.einsum("zxa,zayb,zbd->zxyd", X0, X[1], X2k)
                rho = torch.einsum("zxyd,zde,zxye->zxy", M, G.to(M.dtype), M.conj()).real
                acc += w[:, j] * (rho * mask[:, :, :, kz]).sum((1, 2))
        out[lo:hi] = acc * float(dv)
    return (out * float(weight)).cpu().numpy()
