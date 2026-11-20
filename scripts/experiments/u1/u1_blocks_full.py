# -*- coding: utf-8 -*-
"""U(1)-graded 块稀疏原语（已逐项验证，见 docs/实验日志/2026-11-17.md）。

组件（全部在真实 checkpoint 上验证过）：
1. mpo_bond_charges : MPO bond 的电荷标签（验证：环境 U(1) 违反处精确为 0）
2. sort_basis_by_charge : 键基按电荷排序（验证：块重建逐位一致）
3. BlockMPS : MPS 块存储（验证：to_dense 逐位一致，20.7% 元素）
4. block_svd : 按电荷扇区 SVD（验证：奇异值与稠密一致到 2.4e-15）
5. block env 转换（验证：块往返逐位一致）
"""
from __future__ import annotations

import numpy as np

CH_Q = {'P': 1, 'M': -1, 'N': 0, 'I': 0, 'Nhat': 0, 'SX': 0}


# ---------- 1. MPO bond 电荷 ----------
def mpo_bond_charges(n, couplings):
    groups = {}
    for coeff, a, opA, b, opB in couplings:
        groups.setdefault((int(a), opA, opB), []).append((int(b), complex(coeff)))
    keys = sorted(groups, key=lambda k: (k[0], k[1], k[2]))
    channel_of = {key: g for g, key in enumerate(keys, start=1)}
    start_site = {g: key[0] for key, g in channel_of.items()}
    channel_q = {g: CH_Q[key[1]] for key, g in channel_of.items()}
    bonds = []
    for i in range(n + 1):
        if i == 0: bonds.append([0])
        elif i == n: bonds.append([-1])
        else:
            bonds.append([0] + [g for g in channel_of.values()
                                 if start_site[g] < i] + [-1])
    bond_q = [{v: (0 if v in (0, -1) else channel_q[v]) for v in lst}
              for lst in bonds]
    return bonds, bond_q


# ---------- 2. 键基排序 ----------
def charge_slices(q):
    q = np.asarray(q)
    out, start = {}, 0
    for val in np.unique(q):
        n = int(np.count_nonzero(q == val))
        out[int(val)] = slice(start, start + n)
        start += n
    return out


def sort_basis_by_charge(tensors, q, S=None):
    n = len(tensors)
    perm, q_sorted = [], []
    for i in range(n + 1):
        qi = np.asarray(q[i])
        order = np.argsort(qi, kind='stable')
        perm.append(order)
        q_sorted.append(qi[order])
    out = [np.asarray(tensors[i])[np.ix_(perm[i], np.arange(np.asarray(tensors[i]).shape[1]),
                                              perm[i + 1])] for i in range(n)]
    S_sorted = None
    if S is not None:
        S_sorted = [np.asarray(s)[perm[i]] for i, s in enumerate(S)]
    return out, q_sorted, S_sorted


# ---------- 3. BlockMPS ----------
class BlockMPS:
    def __init__(self, blocks, S, q):
        self.blocks, self.S, self.q = blocks, S, q

    @classmethod
    def from_dense(cls, tensors, S, q, sort=True):
        if sort:
            tensors, q, S = sort_basis_by_charge(tensors, q, S)
        n = len(tensors)
        blocks = []
        for i in range(n):
            B = np.asarray(tensors[i])
            slc, slc_r = charge_slices(q[i]), charge_slices(q[i + 1])
            d = {}
            for qL, sL in slc.items():
                for s in (0, 1):
                    if qL + s in slc_r:
                        blk = B[sL, s, slc_r[qL + s]]
                        if np.any(blk != 0):
                            d[(qL, s)] = blk
            blocks.append(d)
        return cls(blocks, list(S), q)

    def to_dense(self):
        out = []
        for i, d in enumerate(self.blocks):
            chiL, chiR = len(self.q[i]), len(self.q[i + 1])
            B = np.zeros((chiL, 2, chiR), complex)
            slc, slc_r = charge_slices(self.q[i]), charge_slices(self.q[i + 1])
            for (qL, s), blk in d.items():
                B[slc[qL], s, slc_r[qL + s]] = blk
            out.append(B)
        return out

    def n_elements(self):
        return sum(sum(b.size for b in d.values()) for d in self.blocks)


# ---------- 4. Block SVD ----------
def block_svd(theta, qL, qR, chi_max):
    chiL, d1, d2, chiR = theta.shape
    row_q = (np.asarray(qL)[:, None] + np.arange(d1)[None, :]).reshape(-1)
    col_q = (np.asarray(qR)[None, :] - np.arange(d2)[:, None]).reshape(-1)
    mat = theta.reshape(chiL * d1, d2 * chiR)
    Us, Ss, Vhs, Qs = [], [], [], []
    for Q in np.unique(row_q):
        rows = np.flatnonzero(row_q == Q)
        cols = np.flatnonzero(col_q == Q)
        if rows.size == 0 or cols.size == 0: continue
        u, s, vh = np.linalg.svd(mat[np.ix_(rows, cols)], full_matrices=False)
        Us.append((u, rows)); Ss.append(s); Vhs.append((vh, cols))
        Qs.append(np.full(s.size, Q, dtype=np.int64))
    if not Ss: raise RuntimeError('block_svd: 无非零块')
    S, q_new = np.concatenate(Ss), np.concatenate(Qs)
    nk = sum(len(x) for x in Ss)
    U = np.zeros((chiL * d1, nk), complex); Vh = np.zeros((nk, d2 * chiR), complex)
    off = 0
    for (u, rows), (vh, cols) in zip(Us, Vhs):
        nb = u.shape[1]
        U[np.ix_(rows, np.arange(off, off + nb))] = u
        Vh[np.arange(off, off + nb)[:, None], cols[None, :]] = vh
        off += nb
    order = np.argsort(-S)
    S, q_new, U, Vh = S[order], q_new[order], U[:, order], Vh[order, :]
    keep = min(int(chi_max), S.size)
    return (U[:, :keep].reshape(chiL, d1, keep), S[:keep],
            Vh[:keep, :].reshape(keep, d2, chiR), q_new[:keep])


# ---------- 5. 块环境 ----------
def dense_to_block_env(E, qa, qb, bond_q):
    sa, sb = charge_slices(qa), charge_slices(qb)
    out = {}
    for Qa, sla in sa.items():
        for Qb, slb in sb.items():
            blk = E[sla, :, slb]
            if np.any(blk != 0):
                out[(Qa, Qb)] = blk
    return out


def block_to_dense_env_with_q(blocks, qa, qb, W):
    sa, sb = charge_slices(qa), charge_slices(qb)
    E = np.zeros((len(qa), W, len(qb)), complex)
    for (Qa, Qb), blk in blocks.items():
        E[sa[Qa], :, sb[Qb]] = blk
    return E
