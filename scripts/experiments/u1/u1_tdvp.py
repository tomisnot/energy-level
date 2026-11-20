"""U(1)-structured 两站点 TDVP —— 不依赖 TeNPy，复用 dense/cuda 的 BLAS 算子。

为什么这样写（而不是块稀疏重写）
--------------------------------
TeNPy 的 `conserve='Sz'` 能精确守恒 ⟨N⟩，但慢 15–30 倍（实测 11.25 s/步 @χ=32,N=36）。
dense 引擎快，却会漂 ⟨N⟩（S3: 21 → 20.75）。

本模块的思路：**保留 dense 张量与 dense BLAS**（所以 GPU 路径可以照搬），
只补三样东西：
  1. 每个键基带上一个整数电荷 q[i][k]（粒子数）；
  2. 造 θ 时按 q[i][a] + s1 + s2 == q[i+2][b] 打**结构零掩码**；
  3. SVD **按电荷块分别做**（qR 相同的行/列组成一个块），截断永远不跨扇区。
⟹ 截断在原理上无法把权重从一个粒子数扇区搬到另一个 ⟹ ⟨N⟩ 精确守恒。
代价：没有块稀疏的 3–4× 加速（仍是 χ²W 的 matvec），但**速度与 dense 相同**，
而正确性来自结构而非精度。

约定
----
* 局域基 |g⟩=0（电荷 0）、|r⟩=1（电荷 1）；N = Σ n_i = Σ s_i。
* 键 0 只有 1 个态、电荷 0；键 n 只有 1 个态、电荷 N_tot。
* θ 的两个物理腿用**行**做 SVD：行 (a,s1,s2) 的电荷 = q[i][a]+s1+s2，必须等于列 b 的 q[i+2][b]。

用法
----
    from scripts.experiments.u1.u1_tdvp import sweep_u1
"""
from __future__ import annotations

import numpy as np

from src.core.manybody.local_expm import local_expm
from src.core.manybody.tdvp_dense import (_two_site_local, _two_site_ops_blas,
                         _matvec_two_blas, _one_site_ops_blas, _matvec_one_blas,
                         update_LP, update_RP)


# ------------------------------------------------------------------ 电荷工具
def charges_from_product(psi0_string):
    """乘积态 → 每个键的电荷数组（每个键只有 1 个态，维数 1）。"""
    n = len(psi0_string)
    q = [np.zeros(1, dtype=np.int64)]
    c = 0
    for i in range(n):
        c += 1 if psi0_string[i] == 'r' else 0
        q.append(np.array([c], dtype=np.int64))
    return q


def theta_charge(qL, qR):
    """(chiL,2,2) 每个元素的电荷 = qL[a]+s1+s2。"""
    return (qL[:, None, None]
            + np.arange(2)[None, :, None]
            + np.arange(2)[None, None, :]).astype(np.int64)


def mask_theta(theta, qL, qR):
    """把 qL[a]+s1+s2 != qR[b] 的条目置 0（结构零）。"""
    ch = theta_charge(qL, qR)                       # (chiL,2,2)
    ok = (ch[:, :, :, None] == qR[None, None, None, :])
    return np.where(ok, theta, 0.0)


# ------------------------------------------------------------------ 块 SVD
def block_svd(theta, qL, qR, chi_max, truncerr):
    """按**中间键电荷**分块做 SVD。返回 (U, S, Vh, qnew)。

    theta : (chiL, 2, 2, chiR)，已带结构零。
    切成矩阵时按 (a,s1) × (s2,b)：行电荷 = qL[a]+s1，列电荷 = qR[b]−s2，
    两者相等才允许非零（= 中间键的粒子数）。

    U     : (chiL, 2, k)   —— 左站点张量
    Vh    : (k, 2, chiR)   —— 右站点张量
    qnew  : (k,)           —— 新中间键的电荷
    """
    chiL, _, _, chiR = theta.shape
    rowq = (qL[:, None] + np.arange(2)[None, :])            # (chiL,2)
    colq = (qR[None, :] - np.arange(2)[:, None])            # (2,chiR)
    mat = theta.reshape(chiL * 2, 2 * chiR)
    rq = rowq.reshape(-1)
    cq = colq.reshape(-1)
    Us, Ss, Vs, qs = [], [], [], []
    for Q in np.unique(rq):
        rows = np.flatnonzero(rq == Q)
        cols = np.flatnonzero(cq == Q)
        if rows.size == 0 or cols.size == 0:
            continue
        sub = mat[np.ix_(rows, cols)]
        u, s, vh = np.linalg.svd(sub, full_matrices=False)
        keep = s > max(truncerr * (s[0] if s.size else 0.0), 1e-15)
        if not keep.any():
            continue
        Us.append((u[:, keep], rows))
        Ss.append(s[keep])
        Vs.append((vh[keep, :], cols))
        qs.append(np.full(int(keep.sum()), Q, dtype=np.int64))
    if not Ss:
        raise RuntimeError('block_svd: 没有任何非零块')
    S = np.concatenate(Ss)
    qnew = np.concatenate(qs)
    # 全局截断：只按奇异值大小排序；每个奇异向量已属于确定电荷块，
    # 所以截断不会把权重从一个扇区搬到另一个扇区。
    order = np.argsort(-S)
    cut = max(truncerr * S[order[0]], 1e-15)
    order = order[S[order] > cut]
    if chi_max is not None:
        order = order[:int(chi_max)]
    k = int(order.size)
    Uall = np.zeros((chiL * 2, S.size), dtype=theta.dtype)
    Vall = np.zeros((S.size, 2 * chiR), dtype=theta.dtype)
    off = 0
    for (u, rows), s, (vh, cols) in zip(Us, Ss, Vs):
        nb = s.size
        Uall[np.ix_(rows, np.arange(off, off + nb))] = u
        Vall[np.arange(off, off + nb)[:, None], cols[None, :]] = vh
        off += nb
    Uall = Uall[:, order]
    Vall = Vall[order, :]
    qnew = qnew[order]
    # 返回**未归一**的奇异值，范数记账交给 two_site_step_u1（与 dense 同一套）
    return (Uall.reshape(chiL, 2, k),
            S[order],
            Vall.reshape(k, 2, chiR),
            qnew)


# ------------------------------------------------------------------ 步进
def two_site_step_u1(mps, q, i, W, LP, RP, alpha, chi_max=200, truncerr=1e-10,
                     krylov_dim=20, tol=1e-10, method='auto', local=None):
    """两站点步：掩码 → expm → 掩码 → 块 SVD → 更新电荷表。"""
    theta = mps.get_theta(i, 2)
    qL, qR = q[i], q[i + 2]
    theta = mask_theta(theta, qL, qR)
    ops = _two_site_ops_blas(LP[i], W[i], W[i + 1], RP[i + 2])
    theta = local_expm(lambda th: _matvec_two_blas(ops, th, local), theta,
                       alpha, krylov_dim, tol, method)
    theta = mask_theta(theta, qL, qR)
    U, S, Vh, qnew = block_svd(theta, qL, qR, chi_max, truncerr)
    sn = float(np.linalg.norm(S))
    if sn > 0:
        mps.norm *= sn
        S = S / sn
    mps.set_B(i, U, (1.0, 0.0))
    mps.S[i + 1] = S
    mps.set_B(i + 1, Vh, (0.0, 1.0))
    q[i + 1] = qnew
    return qnew.size, S


def one_site_step_u1(mps, q, j, W, LP, RP, alpha, krylov_dim=20, tol=1e-10,
                     method='auto', local=None):
    theta = mps.get_theta(j, 1)
    theta = np.where((q[j][:, None] + np.arange(2)[None, :])[:, :, None]
                     == q[j + 1][None, None, :], theta, 0.0)
    ops = _one_site_ops_blas(LP[j], W[j], RP[j + 1])
    theta = local_expm(lambda th: _matvec_one_blas(ops, th, local), theta,
                       alpha, krylov_dim, tol, method)
    theta = np.where((q[j][:, None] + np.arange(2)[None, :])[:, :, None]
                     == q[j + 1][None, None, :], theta, 0.0)
    mps.set_B(j, theta, (1.0, 1.0))


def sweep_u1(mps, q, W, LP, RP, dt_ns, chi_max=200, truncerr=1e-10,
             krylov_dim=20, tol=1e-10, method='auto', one_site=True, local=None):
    """与 tdvp_dense.sweep 同结构，只多了电荷表 q。"""
    n = len(mps.B)
    dt = float(dt_ns) * (2.0 * np.pi * 1e-3)
    for i in range(0, n - 2):
        h2 = _two_site_local(local[i], local[i + 1]) if local is not None else None
        two_site_step_u1(mps, q, i, W, LP, RP, -0.5j * dt, chi_max, truncerr,
                         krylov_dim, tol, method, h2)
        LP[i + 1] = update_LP(LP[i], mps.B[i], W[i])
        if one_site:
            one_site_step_u1(mps, q, i + 1, W, LP, RP, +0.5j * dt,
                             krylov_dim, tol, method,
                             None if local is None else local[i + 1])
    for i in range(n - 2, -1, -1):
        alpha = -1.0j * dt if i == n - 2 else -0.5j * dt
        h2 = _two_site_local(local[i], local[i + 1]) if local is not None else None
        two_site_step_u1(mps, q, i, W, LP, RP, alpha, chi_max, truncerr,
                         krylov_dim, tol, method, h2)
        if i > 0:
            RP[i + 1] = update_RP(RP[i + 2], mps.B[i + 1], W[i + 1])
            if one_site:
                one_site_step_u1(mps, q, i, W, LP, RP, +0.5j * dt,
                                 krylov_dim, tol, method,
                                 None if local is None else local[i])
    return q
