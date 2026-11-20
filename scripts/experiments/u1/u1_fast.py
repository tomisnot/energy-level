# -*- coding: utf-8 -*-
"""U(1) 电荷分辨的**块稀疏**两站点 TDVP 内核。

## 为什么换算法

旧路径把两站点 MPO 块展开成两个稠密大矩阵

    LW2 (χ·d·D, χ·d)     RW2 (D·d·χ, χ·d)

χ=1024、D≈44 时每个约 2.8 GB —— 光把它们建出来就必然 OOM；而乘法
2·χ³·D·d³ ≈ 1400·χ³ 次乘加就是全部时间。

本模块做两件事，**都不改数学**：

1. **秩一分解**。两站点 MPO 块按 (x,y,z) 通道枚举可以写成

       H_eff = Σ_{x,y,z}  L_x ⊗ W_i[x,y] ⊗ W_{i+1}[y,z] ⊗ R_z

   （L_x = LP[i][:,x,:]，R_z = RP[i+2][:,z,:]。）同一条 x 的 L_x 只作用一次，
   左右键算符各自是 (χ,χ)，于是**不再有 χ²Dd² 量级的临时张量**。
   对拍：与 `tdvp_cuda_kernel._matvec_two_blas` 差 ~1e-7（float32 噪声）。

2. **电荷分块**。键基按电荷排序后每个键算符都是「固定电荷移位的块矩阵」，
   θ 是 (左键扇区, 右键扇区) 分块的，乘法退化成逐扇区 GEMM，量级 χ³/nq²
   （nq = 该键显著扇区数；n=42 半填充时中间键约 7）。

## 正确性锚点（逐级对拍）

* `TwoSiteOp.dense_matvec`  == `_matvec_two_blas`                    ~1e-7
* `TwoSiteOp.__call__`       == `TwoSiteOp.dense_matvec`             ~1e-7
* `sweep_fast`               == `tdvp_cuda_kernel.sweep`             逐步一致
"""
from __future__ import annotations

import math

import numpy as np
import torch

from src.core.manybody.local_expm import TAYLOR_MAX_ORDER

__all__ = ['Bond', 'bond_bases', 'Op', 'Th', 'TwoSiteOp', 'taylor',
           'sort_bonds_by_charge', 'block_svd_sorted']


# ====================================================================== 键基
class Bond:
    """一个键的电荷分块结构：`q` 已升序，每个扇区是一段连续区间。"""

    __slots__ = ('q', 'secs', 'pos', 'chi')

    def __init__(self, q):
        if torch.is_tensor(q):
            q = q.detach().cpu().numpy()
        q = np.asarray(q, np.int64).reshape(-1)
        if q.size and np.any(np.diff(q) < 0):
            raise ValueError('Bond 要求电荷表升序（键基必须已按电荷排序）')
        self.q = q
        self.chi = int(q.size)
        secs, start, last = [], 0, None
        for k, val in enumerate(q.tolist()):
            if last is None:
                last = val
            elif val != last:
                secs.append((last, start, k))
                start, last = k, val
        if last is not None:
            secs.append((last, start, q.size))
        self.secs = secs
        self.pos = {Q: k for k, (Q, _, _) in enumerate(secs)}

    def __repr__(self):
        return 'Bond(χ=%d, 扇区=%s)' % (self.chi, [s[2] - s[1] for s in self.secs])

    def size(self, Q):
        k = self.pos.get(Q)
        return 0 if k is None else self.secs[k][2] - self.secs[k][1]

    def sl(self, Q):
        k = self.pos.get(Q)
        return None if k is None else slice(self.secs[k][1], self.secs[k][2])


def bond_bases(q):
    return [Bond(x) for x in q]


# ============================================================== 分块算符/张量
class Op:
    """一个键上的分块算符：``blocks[(Qo, Qi)] -> (n_Qo, n_Qi)`` 的视图字典。"""

    __slots__ = ('blocks',)

    def __init__(self, blocks=None):
        self.blocks = blocks if blocks is not None else {}

    @classmethod
    def shifted(cls, mat, b, shift):
        """按 ``Qo - Qi == shift`` 取块（电荷守恒已知，不做零判断 → 无同步）。"""
        blk = {}
        for Qi, lo, hi in b.secs:
            s = b.sl(Qi + shift)
            if s is None:
                continue
            blk[(Qi + shift, Qi)] = mat[s, lo:hi]
        return cls(blk)

    def __repr__(self):
        return 'Op(%d 块)' % len(self.blocks)


class Th:
    """两站点张量的分块形式：``blocks[(QL, QR)] -> (n_QL, 4, n_QR)``。

    第 2 维把 (site-i, site-i+1) 两个 ket 指标摊平成 ``s1*2 + s2``。
    结构上只有 ``QR - QL ∈ {0,1,2}`` 的块非零。
    """

    __slots__ = ('blocks',)

    def __init__(self, blocks=None):
        self.blocks = blocks if blocks is not None else {}

    @classmethod
    def from_dense(cls, t, bL, bR, deltas=(0, 1, 2)):
        blk = {}
        for QL, lo, hi in bL.secs:
            for d in deltas:
                s = bR.sl(QL + d)
                if s is None:
                    continue
                sub = t[lo:hi, :, :, s]
                if not bool(torch.any(sub != 0)):
                    continue
                blk[(QL, QL + d)] = sub.reshape(hi - lo, 4, s.stop - s.start).contiguous()
        return cls(blk)

    def to_dense(self, bL, bR, dtype=torch.complex64, device=None):
        out = torch.zeros((bL.chi, 2, 2, bR.chi), dtype=dtype, device=device)
        for (QL, QR), blk in self.blocks.items():
            out[bL.sl(QL), :, :, bR.sl(QR)] = blk.reshape(-1, 2, 2, blk.shape[2])
        return out

    def clone(self):
        return Th({k: v.clone() for k, v in self.blocks.items()})

    def norm(self):
        tot = 0.0
        for v in self.blocks.values():
            tot += float(torch.sum(v.real * v.real + v.imag * v.imag).item())
        return math.sqrt(tot)

    def iadd(self, other, coef=1.0):
        for k, v in other.blocks.items():
            cur = self.blocks.get(k)
            if cur is None:
                self.blocks[k] = v * coef if coef != 1.0 else v.clone()
            elif coef == 1.0:
                cur += v
            else:
                cur += coef * v
        return self

    def iscale(self, coef):
        for v in self.blocks.values():
            v *= coef
        return self

    # ---------------- 算符作用 ----------------
    def apply_left(self, op):
        """``op`` 作用在左键上（保持 4 个物理分量不变）。"""
        out = {}
        by_in = {}
        for (Qo, Qi), m in op.blocks.items():
            by_in.setdefault(Qi, []).append((Qo, m))
        for Qi, items in by_in.items():
            keys = [k for k in self.blocks if k[0] == Qi]
            if not keys:
                continue
            mats = [self.blocks[k] for k in keys]
            widths = [m.shape[2] for m in mats]
            flat = torch.cat([m.reshape(m.shape[0], 4 * m.shape[2]) for m in mats],
                             dim=1)
            for Qo, m in items:
                res = m @ flat
                off = 0
                for k, w in zip(keys, widths):
                    sub = res[:, off * 4:(off + w) * 4].reshape(m.shape[0], 4, w)
                    k2 = (Qo, k[1])
                    out[k2] = out[k2] + sub if k2 in out else sub
                    off += w
        return Th(out)

    def apply_right(self, op):
        """``op`` 作用在右键上。"""
        out = {}
        by_in = {}
        for (Qo, Qi), m in op.blocks.items():
            by_in.setdefault(Qi, []).append((Qo, m))
        for Qi, items in by_in.items():
            keys = [k for k in self.blocks if k[1] == Qi]
            if not keys:
                continue
            mats = [self.blocks[k] for k in keys]
            heights = [m.shape[0] for m in mats]
            flat = torch.cat(mats, dim=0).reshape(sum(heights) * 4, mats[0].shape[2])
            for Qo, m in items:
                res = flat @ m.T
                off = 0
                for k, h in zip(keys, heights):
                    sub = res[off * 4:(off + h) * 4].reshape(h, 4, m.shape[0])
                    k2 = (k[0], Qo)
                    out[k2] = out[k2] + sub if k2 in out else sub
                    off += h
        return Th(out)

    def apply_phys_l(self, w):
        w = w.reshape(2, 2)
        out = {}
        for k, v in self.blocks.items():
            x = v.reshape(v.shape[0], 2, 2, v.shape[2])
            out[k] = torch.einsum('st,ntlb->nslb', w, x).reshape(v.shape[0], 4, v.shape[2])
        return Th(out)

    def apply_phys_r(self, w):
        w = w.reshape(2, 2)
        out = {}
        for k, v in self.blocks.items():
            x = v.reshape(v.shape[0], 2, 2, v.shape[2])
            out[k] = torch.einsum('ml,nslb->nsmb', w, x).reshape(v.shape[0], 4, v.shape[2])
        return Th(out)


# ============================================================= 两站点算符
def _is_eye2(m, device):
    return bool(torch.equal(m.reshape(2, 2),
                            torch.eye(2, dtype=m.dtype, device=m.device)))


class TwoSiteOp:
    """把两站点 MPO 块机械展开成秩一项，并缓存所有键算符的块形式。

    ``H_eff = Σ_{(x,z)} R_z · B · A · L_x``，其中 (x,y,z) 三通道全枚举，
    同一 (x,z) 可能有多组 (A,B)。
    """

    def __init__(self, Lt, Rt, W, i, pos, bases, qL, qM, qR, scheme='block'):
        self.i = i
        cur, nxt, nxt2 = pos[i], pos[i + 1], pos[i + 2]
        self.terms = []
        for x in cur:
            for y in nxt:
                A = W[i][cur[x], nxt[y]].reshape(2, 2)
                if not bool(torch.any(A != 0)):
                    continue
                for z in nxt2:
                    B = W[i + 1][nxt[y], nxt2[z]].reshape(2, 2)
                    if not bool(torch.any(B != 0)):
                        continue
                    self.terms.append((x, z,
                                       None if _is_eye2(A, None) else A,
                                       None if _is_eye2(B, None) else B))
        self.cur, self.nxt2 = cur, nxt2
        self.scheme = scheme
        self.bL, self.bR = bases[i], bases[i + 2]
        self.rawL = Lt
        self.rawR = Rt
        self.Lops, self.Rops = {}, {}
        if scheme == 'block':
            # ⚠ 不要跳过 x==0 / z==-1「因为是单位算符」：环境的 0 号通道是
            # 左/右块的 Gram（在非中心规范下不是单位阵），跳过会静默算错。
            for x, _, _, _ in self.terms:
                if x not in self.Lops:
                    self.Lops[x] = Op.shifted(self.rawL[:, cur[x], :], self.bL,
                                              int(qL[x]))
            for _, z, _, _ in self.terms:
                if z not in self.Rops:
                    self.Rops[z] = Op.shifted(self.rawR[:, nxt2[z], :], self.bR,
                                              int(qR[z]))

    # -------- 稠密对拍实现 --------
    def dense_matvec(self, theta, local=None):
        out = torch.zeros_like(theta)
        for x, z, A, B in self.terms:
            th = theta
            if A is not None:
                th = torch.einsum('st,atLB->asLB', A, th)
            if B is not None:
                th = torch.einsum('lm,AsmB->AslB', B, th)
            th = torch.einsum('Aa,asLB->AsLB', self.rawL[:, self.cur[x], :], th)
            th = torch.einsum('Bb,AsLb->AsLB', self.rawR[:, self.nxt2[z], :], th)
            out = out + th
        if local is not None:
            out = out + _local_dense(local, theta)
        return out

    # -------- 生产实现：按 z 分组 + 批量 GEMM --------
    def matvec(self, theta, local=None, xchunk=8):
        """``H_eff θ``，稠密张量进出；按 z 分组把 R 作用次数从 |terms| 降到 |z|。

        关键：左作用按 x 批量做（`torch.matmul` 的 batch 维），右作用按 z 分组，
        避免「每个秩一项一次小 GEMM」那种 kernel 启动爆炸（实测慢 5 倍）。
        """
        chiL, d1, d2, chiR = theta.shape
        flat = theta.reshape(chiL, d1 * d2 * chiR)
        xs = sorted({t[0] for t in self.terms})
        zs = sorted({t[1] for t in self.terms})
        acc = {}
        pos_of = {x: k for k, x in enumerate(xs)}
        for c0 in range(0, len(xs), xchunk):
            part = xs[c0:c0 + xchunk]
            stack = torch.stack([self.rawL[:, self.cur[x], :] for x in part])
            Z = torch.matmul(stack, flat).reshape(len(part), chiL, d1, d2, chiR)
            for x, z, A, B in self.terms:
                k = pos_of[x] - c0
                if k < 0 or k >= len(part):
                    continue
                Y = Z[k]
                if A is not None:
                    Y = torch.einsum('st,ntlb->nslb', A, Y)
                if B is not None:
                    Y = torch.einsum('ml,nslb->nsmb', B, Y)
                acc[z] = Y if z not in acc else acc[z] + Y
        out = None
        for z in zs:
            Y = acc.pop(z)
            Y = torch.matmul(Y.reshape(chiL * d1 * d2, chiR),
                             self.rawR[:, self.nxt2[z], :].T).reshape(
                chiL, d1, d2, chiR)
            out = Y if out is None else out + Y
        if local is not None:
            out = out + _local_dense(local, theta)
        return out

    def __call__(self, th, local=None):
        """块稀疏实现（保留：只在扇区足够大时才有优势，见模块 docstring）。"""
        out = Th()
        for x, z, A, B in self.terms:
            Z = th.apply_left(self.Lops[x])
            if A is not None:
                Z = Z.apply_phys_l(A)
            if B is not None:
                Z = Z.apply_phys_r(B)
            out.iadd(Z.apply_right(self.Rops[z]))
        if local is not None:
            if local.dim() == 1:
                w = local.reshape(4)
                out.iadd(Th({k: v * w.reshape(1, 4, 1) for k, v in th.blocks.items()}))
            else:
                w = local.reshape(4, 4)
                out.iadd(Th({k: torch.einsum('ij,njb->nib', w, v)
                             for k, v in th.blocks.items()}))
        return out

    def __repr__(self):
        return 'TwoSiteOp(i=%d, %d 项, L 算符 %d, R 算符 %d)' % (
            self.i, len(self.terms), len(self.Lops), len(self.Rops))


def _local_dense(local, theta):
    chiL, d, d2, chiR = theta.shape
    if local.dim() == 1:
        return theta * local.reshape(1, d, d2, 1)
    return torch.einsum('ljr,ij->lir', theta.reshape(chiL, d * d2, chiR),
                        local).reshape(chiL, d, d2, chiR)


# ============================================================== 单站点（1-site）
class Th1:
    """单站点张量的分块形式：``blocks[(QL, QR)] -> (n_QL, 2, n_QR)``。"""

    __slots__ = ('blocks',)

    def __init__(self, blocks=None):
        self.blocks = blocks if blocks is not None else {}

    @classmethod
    def from_dense(cls, t, bL, bR, deltas=(0, 1)):
        blk = {}
        for QL, lo, hi in bL.secs:
            for d in deltas:
                s = bR.sl(QL + d)
                if s is None:
                    continue
                sub = t[lo:hi, :, s]
                if not bool(torch.any(sub != 0)):
                    continue
                blk[(QL, QL + d)] = sub.contiguous()
        return cls(blk)

    def to_dense(self, bL, bR, dtype=torch.complex64, device=None):
        out = torch.zeros((bL.chi, 2, bR.chi), dtype=dtype, device=device)
        for (QL, QR), blk in self.blocks.items():
            out[bL.sl(QL), :, bR.sl(QR)] = blk
        return out

    def norm(self):
        tot = 0.0
        for v in self.blocks.values():
            tot += float(torch.sum(v.real * v.real + v.imag * v.imag).item())
        return math.sqrt(tot)

    def clone(self):
        return Th1({k: v.clone() for k, v in self.blocks.items()})

    def iadd(self, other, coef=1.0):
        for k, v in other.blocks.items():
            cur = self.blocks.get(k)
            if cur is None:
                self.blocks[k] = v * coef if coef != 1.0 else v.clone()
            elif coef == 1.0:
                cur += v
            else:
                cur += coef * v
        return self

    def iscale(self, coef):
        for v in self.blocks.values():
            v *= coef
        return self

    def apply_left(self, op):
        out = {}
        for (Qo, Qi), m in op.blocks.items():
            keys = [k for k in self.blocks if k[0] == Qi]
            if not keys:
                continue
            for k in keys:
                v = torch.einsum('na,asb->nsb', m, self.blocks[k])
                k2 = (Qo, k[1])
                out[k2] = out[k2] + v if k2 in out else v
        return Th1(out)

    def apply_right(self, op):
        out = {}
        for (Qo, Qi), m in op.blocks.items():
            keys = [k for k in self.blocks if k[1] == Qi]
            if not keys:
                continue
            for k in keys:
                v = torch.einsum('asb,ib->asi', self.blocks[k], m)
                k2 = (k[0], Qo)
                out[k2] = out[k2] + v if k2 in out else v
        return Th1(out)

    def apply_phys(self, w):
        w = w.reshape(2, 2)
        return Th1({k: torch.einsum('st,ntb->nsb', w, v)
                    for k, v in self.blocks.items()})


class OneSiteOp:
    """单站点有效哈密顿量：``H_eff = Σ_{x,y} L_x ⊗ W_j[x,y] ⊗ R_y``。"""

    def __init__(self, Lt, Rt, W, j, pos, bL, bR, qL, qR, scheme='block'):
        self.j = j
        self.terms = []
        for x in pos[j]:
            for y in pos[j + 1]:
                A = W[j][pos[j][x], pos[j + 1][y]].reshape(2, 2)
                if not bool(torch.any(A != 0)):
                    continue
                self.terms.append((x, y, None if _is_eye2(A, None) else A))
        self.posj, self.posj1 = pos[j], pos[j + 1]
        self.rawL, self.rawR = Lt, Rt
        self.bL, self.bR = bL, bR
        self.Lops, self.Rops = {}, {}
        if scheme == 'block':
            for x, _, _ in self.terms:
                if x not in self.Lops:
                    self.Lops[x] = Op.shifted(self.rawL[:, self.posj[x], :], bL,
                                              int(qL[x]))
            for _, y, _ in self.terms:
                if y not in self.Rops:
                    self.Rops[y] = Op.shifted(self.rawR[:, self.posj1[y], :], bR,
                                              int(qR[y]))

    def dense_matvec(self, theta, local=None):
        out = torch.zeros_like(theta)
        for x, y, A in self.terms:
            th = torch.einsum('Aa,asb->Asb', self.rawL[:, self.posj[x], :], theta)
            if A is not None:
                th = torch.einsum('st,atb->asb', A, th)
            th = torch.einsum('Bb,asb->asB', self.rawR[:, self.posj1[y], :], th)
            out = out + th
        if local is not None:
            out = out + (theta * local.reshape(1, 2, 1) if local.dim() == 1
                         else torch.einsum('ij,ajb->aib', local.reshape(2, 2), theta))
        return out

    def matvec(self, theta, local=None):
        chiL, d, chiR = theta.shape
        xs = sorted({t[0] for t in self.terms})
        ys = sorted({t[1] for t in self.terms})
        pos_of = {x: k for k, x in enumerate(xs)}
        stack = torch.stack([self.rawL[:, self.posj[x], :] for x in xs])
        Z = torch.matmul(stack, theta.reshape(chiL, d * chiR)).reshape(
            len(xs), chiL, d, chiR)
        acc = {}
        for x, y, A in self.terms:
            Y = Z[pos_of[x]]
            if A is not None:
                Y = torch.einsum('st,ntb->nsb', A, Y)
            acc[y] = Y if y not in acc else acc[y] + Y
        out = None
        for y in ys:
            Y = torch.matmul(acc.pop(y).reshape(chiL * d, chiR),
                             self.rawR[:, self.posj1[y], :].T).reshape(chiL, d, chiR)
            out = Y if out is None else out + Y
        if local is not None:
            if local.dim() == 1:
                out = out + theta * local.reshape(1, 2, 1)
            else:
                out = out + torch.einsum('ij,ajb->aib', local.reshape(2, 2), theta)
        return out

    def __call__(self, th, local=None):
        out = Th1()
        for x, y, A in self.terms:
            z = th.apply_left(self.Lops[x])
            if A is not None:
                z = z.apply_phys(A)
            out.iadd(z.apply_right(self.Rops[y]))
        if local is not None:
            if local.dim() == 1:
                w = local.reshape(2)
                out.iadd(Th1({k: v * w.reshape(1, 2, 1) for k, v in th.blocks.items()}))
            else:
                w = local.reshape(2, 2)
                out.iadd(Th1({k: torch.einsum('ij,njb->nib', w, v)
                              for k, v in th.blocks.items()}))
        return out


# =============================================================== Taylor 传播
def taylor_dense(matvec, x, alpha, tol=1e-6, max_order=TAYLOR_MAX_ORDER):
    n0 = float(torch.linalg.vector_norm(x).item())
    if n0 == 0.0:
        return x.clone(), 0
    out = x.clone()
    term = x.clone()
    last = int(max_order)
    for k in range(1, last + 1):
        term = matvec(term)
        term.mul_(alpha / k)
        out.add_(term)
        if k % 4 == 0 or k == last:
            if float(torch.linalg.vector_norm(term).item()) <= tol * n0:
                return out, k
    return None, last


def taylor(matvec, th, alpha, tol=1e-6, max_order=TAYLOR_MAX_ORDER):
    n0 = th.norm()
    if n0 == 0.0:
        return th.clone(), 0
    out = th.clone()
    term = th.clone()
    last = int(max_order)
    for k in range(1, last + 1):
        term = matvec(term)
        term.iscale(alpha / k)
        out.iadd(term)
        if k % 4 == 0 or k == last:
            if term.norm() <= tol * n0:
                return out, k
    return None, last


# ================================================================ 电荷排序
def sort_bonds_by_charge(tensors, S, q, n):
    """把 MPS 每个键的基按电荷升序重排（返回新张量 / 新 S / 新电荷表）。"""
    B = [np.asarray(t) for t in tensors]
    perms, qs = [], []
    for i in range(n + 1):
        qi = np.asarray(q[i], np.int64)
        order = np.argsort(qi, kind='stable')
        perms.append(order)
        qs.append(qi[order])
    out = [B[i][np.ix_(perms[i], np.arange(B[i].shape[1]), perms[i + 1])]
           for i in range(n)]
    Ss = [np.asarray(s)[perms[i]] for i, s in enumerate(S)]
    return out, Ss, qs


def block_svd_sorted(theta, qL, qR, chi_max, truncerr, kernel):
    """电荷分辨 SVD + **按电荷升序**输出（保持块区间连续）。"""
    U, S, Vh, qnew = kernel.block_svd_theta(theta, qL, qR, chi_max, truncerr)
    order = torch.argsort(qnew, stable=True)
    return U[:, :, order], S[order], Vh[order, :], qnew[order]


# ================================================================== 扫掠
def sweep_fast(mps, W, LP, RP, dt_ns, chi_max=200, truncerr=1e-10,
               taylor_tol=1e-6, taylor_order=TAYLOR_MAX_ORDER,
               local=None, cancel=None, q=None, pos=None, bond_q=None,
               kernel=None, check_cancel=None, env_every=1):
    """与 `tdvp_cuda_kernel.sweep` 等价的两站点 TDVP 扫掠（块稀疏版）。

    ``q`` 必须是**升序**的电荷表（本函数原地维护）；
    ``pos`` / ``bond_q`` 来自 `u1_blocks_full.mpo_bond_charges`。

    ``env_every``：环境按档保存，其余现推（显存 O(2n/k) 而不是 O(2n)）。
    与旧 `sweep` 的 ``env_every`` 语义相同，但这里改为
    「左环境正向滚动、右环境反向滚动 + 按档存 + 惰性重推」，
    因此任何一档都不会读到过期环境。
    """
    if q is None or pos is None or bond_q is None or kernel is None:
        raise ValueError('sweep_fast 需要 q（升序）、pos、bond_q 与 kernel')
    n = len(mps.B)
    dt = float(dt_ns) * (2.0 * math.pi * 1e-3)
    bases = [Bond(x) for x in q]
    dev = mps.B[0].device
    dtp = mps.B[0].dtype
    two_local = kernel._two_site_local
    uL, uR = kernel.update_LP, kernel.update_RP
    qL2 = {i: {g: int(v) for g, v in bond_q[i].items()} for i in range(n + 1)}
    keep = int(env_every) if env_every and int(env_every) > 1 else 1

    def _apply_svd(i, th):
        bL, bR = bases[i], bases[i + 2]
        dense = th if torch.is_tensor(th) else th.to_dense(bL, bR, dtype=dtp, device=dev)
        U, S, Vh, qnew = block_svd_sorted(
            dense, torch.as_tensor(bL.q, device=dev),
            torch.as_tensor(bR.q, device=dev), chi_max, truncerr, kernel)
        sn = torch.linalg.vector_norm(S)
        if float(sn) > 0.0:
            S = S / sn
        mps.set_B(i, U, (1.0, 0.0))
        mps.S[i + 1] = S
        mps.set_B(i + 1, Vh, (0.0, 1.0))
        q[i + 1] = qnew
        bases[i + 1] = Bond(qnew.detach().cpu().numpy())

    def _two(i, alpha, Li, Ri):
        op = TwoSiteOp(Li, Ri, W, i, pos, bases, qL2[i], None, qL2[i + 2],
                       scheme='dense')
        h2 = two_local(local[i], local[i + 1]) if local is not None else None
        out, _ = taylor_dense(lambda t: op.matvec(t, h2), mps.get_theta(i, 2),
                              alpha, taylor_tol, taylor_order)
        _apply_svd(i, out)

    def _one(j, alpha, Lj, Rj):
        op = OneSiteOp(Lj, Rj, W, j, pos, bases[j], bases[j + 1],
                       qL2[j], qL2[j + 1], scheme='dense')
        out, _ = taylor_dense(
            lambda t: op.matvec(t, None if local is None else local[j]),
            mps.get_theta(j, 1), alpha, taylor_tol, taylor_order)
        mps.set_B(j, out, (1.0, 1.0))

    # ---- 右环境预扫（右→左一次性推到底，只在 i%keep==0 处存） ----
    Rc = torch.ones((1, W[n - 1].shape[1], 1), dtype=dtp, device=dev)
    RP[n] = Rc
    for j in range(n - 1, -1, -1):
        Rc = uR(Rc, mps.get_B(j, 'B'), W[j])
        RP[j] = Rc if (j % keep == 0 or j == 0) else None

    def _get_R(i):
        if RP[i] is not None:
            return RP[i]
        j = i + 1
        while j <= n and RP[j] is None:
            j += 1
        v = RP[j]
        for k in range(j - 1, i - 1, -1):
            v = uR(v, mps.get_B(k, 'B'), W[k])
        return v

    # ---- 左→右 ----
    Lc = torch.ones((1, W[0].shape[0], 1), dtype=dtp, device=dev)
    LP[0] = Lc
    for i in range(0, n - 2):
        if check_cancel is not None:
            check_cancel(cancel)
        _two(i, -0.5j * dt, Lc, _get_R(i + 2))
        Lc = uL(Lc, mps.get_B(i, 'A'), W[i])
        LP[i + 1] = Lc if ((i + 1) % keep == 0 or i + 1 == n) else None
        _one(i + 1, +0.5j * dt, Lc, _get_R(i + 2))

    def _get_L(i):
        if LP[i] is not None:
            return LP[i]
        j = i - 1
        while j >= 0 and LP[j] is None:
            j -= 1
        v = LP[j]
        for k in range(j, i):
            v = uL(v, mps.get_B(k, 'A'), W[k])
        return v

    # ---- 右→左 ----
    Rc = RP[n]
    for i in range(n - 2, -1, -1):
        if check_cancel is not None:
            check_cancel(cancel)
        _two(i, -1.0j * dt if i == n - 2 else -0.5j * dt, _get_L(i), Rc)
        if i > 0:
            Rc = uR(Rc, mps.get_B(i + 1, 'B'), W[i + 1])
            RP[i + 1] = Rc if (i + 1) % keep == 0 else None
            _one(i, +0.5j * dt, _get_L(i), Rc)
    return True
