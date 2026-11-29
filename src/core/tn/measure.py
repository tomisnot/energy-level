# -*- coding: utf-8 -*-
"""MPS 观测量：稠密→MPS、逐态密度、动量统计、物理帧波函数。

约定与 ``grid2`` 一致：

* MPS 的三个空间格子（site 0..2）存的是**动量规范**振幅，``ifft`` 后才是位置
  振幅（``lr.to_x`` 用的就是这个约定）；
* 物理帧振幅 = 动量规范的位置振幅 × 光子块规范相位 ``exp(-i nphase_b t)``
  （``grid2._Reconstructor`` 的定义，``nphase`` 已减去中心块的值）；
* 密度宽度 ``sigma`` 是**密度**的宽度（振幅用 ``exp(-(x-c)^2/(4 sigma^2))``），
  与 EL 的 ``gaussian_mixture`` 表列 ``sx_um`` 同义。
"""
from __future__ import annotations

import numpy as np

from .tn import MPS4


def from_dense(dense, chi_max=64, truncerr=1e-10):
    """(nx, ny, nz, K) 稠密振幅 → MPS4，用逐次 SVD（TT-SVD）。"""
    psi = np.asarray(dense, complex)
    if psi.ndim != 4:
        raise ValueError('from_dense 需要 (nx,ny,nz,K) 的四维数组')
    dx, dy, dz, K = psi.shape
    # site 0
    U, S, Vh = np.linalg.svd(psi.reshape(dx, -1), full_matrices=False)
    r0 = min(int(chi_max), len(S))
    A0 = U[:, :r0].reshape(dx, 1, r0)
    rest = (S[:r0, None] * Vh[:r0]).reshape(r0, dy, dz, K)
    # site 1
    U, S, Vh = np.linalg.svd(rest.reshape(r0 * dy, -1), full_matrices=False)
    r1 = min(int(chi_max), len(S))
    A1 = U[:, :r1].reshape(r0, dy, r1)
    rest = (S[:r1, None] * Vh[:r1]).reshape(r1, dz, K)
    # site 2
    U, S, Vh = np.linalg.svd(rest.reshape(r1 * dz, K), full_matrices=False)
    r2 = min(int(chi_max), len(S))
    A2 = U[:, :r2].reshape(r1, dz, r2)
    A3 = (S[:r2, None] * Vh[:r2]).reshape(r2, K, 1)
    discarded = 0.0
    if r2 < len(S):
        w = S ** 2
        discarded = float(w[r2:].sum() / max(w.sum(), 1e-300))
    m = MPS4([A0, A1, A2, A3], chi_max=chi_max, truncerr=truncerr,
             normalize=False)
    m.discarded_weight = discarded
    return m


def x_gauge(mps):
    """空间站点做 ifft（动量规范 → 位置规范）后的稠密数组 (nx,ny,nz,K)。"""
    tmp = MPS4([t.copy() for t in mps.tensors], mps.chi_max, mps.truncerr,
               normalize=False)
    for a in range(3):
        tmp.tensors[a] = np.fft.ifft(tmp.tensors[a], axis=1)
    return tmp.to_dense()


def _orig_cols(eng, K):
    """子空间槽位 -> 原列号；无裁零时就是恒等。"""
    ids = getattr(eng, "ids", None) if eng is not None else None
    return np.arange(K, dtype=int) if ids is None else np.asarray(ids, int)


def density(mps, n_levels, eng=None):
    """逐物理内态的密度 (nx,ny,nz,n)：各光子块的概率相加（对角量，不需规范相位）。

    ``eng`` 给了且开了裁零时，列号经 ``eng.ids`` 映射回内态号。
    """
    d = x_gauge(mps)
    K = d.shape[-1]
    n = int(n_levels)
    p = np.abs(d) ** 2
    out = np.zeros(d.shape[:3] + (n,), float)
    orig = _orig_cols(eng, K)
    for c in range(K):
        out[..., int(orig[c]) % n] += p[..., c]
    return out


def k_statistics(mps, eng):
    """逐物理内态的动量统计：返回 (mean_k (n,3), k2_mean (n,))。"""
    d = mps.to_dense()
    K = d.shape[-1]
    n = int(eng.n)
    kx, ky, kz = eng.k
    k2 = (kx[:, None, None] ** 2 + ky[None, :, None] ** 2
          + kz[None, None, :] ** 2)
    p = np.abs(d) ** 2
    mean_k = np.zeros((n, 3))
    k2m = np.zeros(n)
    for lv in range(n):
        cols = eng.columns_of(lv)
        w = p[..., cols].sum(axis=-1)
        tot = max(float(w.sum()), 1e-300)
        mean_k[lv, 0] = float((w * kx[:, None, None]).sum()) / tot
        mean_k[lv, 1] = float((w * ky[None, :, None]).sum()) / tot
        mean_k[lv, 2] = float((w * kz[None, None, :]).sum()) / tot
        k2m[lv] = float((w * k2).sum()) / tot
    return mean_k, k2m


def physical_wave(mps, eng, t_ns):
    """物理帧振幅 (nx,ny,nz,n)：位置规范 × 光子块规范相位 exp(-i nphase_b t)。"""
    d = x_gauge(mps)
    K = d.shape[-1]
    n = int(eng.n)
    nphase = np.asarray(eng.geo['nphase'], float)
    nphase = nphase - nphase[int(eng.p_center)]
    orig = _orig_cols(eng, K)
    out = np.zeros(d.shape[:3] + (n,), complex)
    for c in range(K):
        out[..., int(orig[c]) % n] += d[..., c] * np.exp(
            -1j * nphase[int(orig[c]) // n] * float(t_ns))
    return out
