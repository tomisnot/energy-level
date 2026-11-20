# -*- coding: utf-8 -*-
"""U(1)-graded block environment for TDVP.

环境 LP[i] shape (χ_a, W, χ_b)，U(1) 守恒满足 Q_a − Q_b − q_w = 0
（q_w 是 MPO bond w 的电荷，实测精确成立）。

存储：dict {(Qa, Qb): array(n_Qa, W, n_Qb)}，只存合法块。
密集等价：把块填回 (χ, W, χ) 的对应切片。

关键：update_LP/RP 的块版本必须与稠密版本逐位一致。
"""
from __future__ import annotations

import numpy as np


def _slices(q):
    """电荷 -> 基索引 slice（q 必须已按电荷排序）。"""
    out = {}
    start = 0
    for val in np.unique(q):
        n = int(np.count_nonzero(q == val))
        out[int(val)] = slice(start, start + n)
        start += n
    return out


def dense_to_block_env(E, qa, qb, bond_q):
    """把稠密环境 (χa, W, χb) 转成块 dict。"""
    sa, sb = _slices(qa), _slices(qb)
    out = {}
    for Qa, sla in sa.items():
        for Qb, slb in sb.items():
            blk = E[sla, :, slb]
            if np.any(blk != 0):
                # 只存满足 U(1) 的 w（其他 w 处应为 0）
                out[(Qa, Qb)] = blk
    return out


def block_to_dense_env(blocks, chi_a, chi_b):
    """块 dict -> 稠密 (χa, W, χb)。W 从块中推断。"""
    W = None
    for blk in blocks.values():
        W = blk.shape[1]
        break
    E = np.zeros((chi_a, W, chi_b), complex)
    # 用 _slices 需要 q，这里块的 key 直接是 (Qa,Qb) 数值，需要知道偏移
    # 改用块自带的位置：blo
    raise NotImplementedError('需要 q 信息，改用 block_to_dense_env_with_q')


def block_to_dense_env_with_q(blocks, qa, qb, W):
    sa, sb = _slices(qa), _slices(qb)
    E = np.zeros((len(qa), W, len(qb)), complex)
    for (Qa, Qb), blk in blocks.items():
        E[sa[Qa], :, sb[Qb]] = blk
    return E


def env_n_elements(blocks):
    return sum(b.size for b in blocks.values())
