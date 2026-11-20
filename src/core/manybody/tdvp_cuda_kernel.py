# -*- coding: utf-8 -*-
"""Shared CUDA two-site TDVP kernel, including the CPU SVD branch.

Promoted from scripts/tdvp_fast/torch_tdvp.py after N24 benchmarks. The
prototype compatibility entry and the product backend use this same kernel.
"""
import math
import numpy as np
import torch

from .tdvp_dense import build_mpo
from .local_expm import TAYLOR_MAX_ORDER

#: Taylor 收敛判据每隔这么多阶查一次（每次查 = 一次全规约 + 一次 .item() 强制同步）。
#: 少查只意味着多算两阶（更准），不会漏判；见 taylor_expm 里的注释。
_TAYLOR_CHECK_EVERY = 4

from .runtime import check_cancel as _check_cancel

_FORMS = {'A': (1.0, 0.0), 'B': (0.0, 1.0), 'Th': (1.0, 1.0),
          'G': (0.0, 0.0), 'C': (0.5, 0.5)}


def _check(cancel):
    _check_cancel(cancel=cancel)


class FormTorchMPS:
    def __init__(self, B, S, form):
        self.B = list(B)
        self.S = list(S)
        self.form = list(form)

    @classmethod
    def product(cls, n, spec=None, device='cuda', dtype=torch.complex64):
        if spec is None:
            vecs = [torch.tensor([1.0, 0.0], dtype=dtype, device=device)
                    for _ in range(n)]
        elif isinstance(spec, str):
            s = spec.replace('|', '').replace('>', '').replace(' ', '')
            if len(s) != n or any(c not in 'gr' for c in s):
                raise ValueError('product state string must have length n over g/r')
            vecs = [torch.tensor([1.0, 0.0] if c == 'g' else [0.0, 1.0],
                                 dtype=dtype, device=device) for c in s]
        else:
            vecs = [torch.as_tensor(v, dtype=dtype, device=device).reshape(2)
                    for v in spec]
        B = [v.reshape(1, 2, 1) for v in vecs]
        one = torch.ones(1, dtype=torch.float32, device=device)
        S = [one.clone() for _ in range(n + 1)]
        return cls(B, S, [(0.0, 1.0)] * n)

    def get_B(self, i, form=None):
        fL, fR = self.form[i]
        if isinstance(form, str):
            form = _FORMS[form]
        nfL, nfR = (fL, fR) if form is None else form
        if nfL is None:
            nfL = fL
        if nfR is None:
            nfR = fR
        B = self.B[i]
        if nfL != fL:
            B = B * (self.S[i] ** (nfL - fL)).reshape(-1, 1, 1)
        if nfR != fR:
            B = B * (self.S[i + 1] ** (nfR - fR)).reshape(1, 1, -1)
        return B

    def set_B(self, i, B, form):
        self.B[i] = B
        self.form[i] = form

    def get_theta(self, i, n=2, formL=1.0, formR=1.0):
        if n == 1:
            return self.get_B(i, (formL, formR))
        theta = self.get_B(i, (formL, None))
        old_fR = self.form[i][1]
        for k in range(1, n):
            new_fR = None if k + 1 < n else formR
            Bk = self.get_B(i + k, (1.0 - old_fR, new_fR))
            old_fR = self.form[i + k][1]
            theta = torch.tensordot(theta, Bk, dims=([2], [0]))
        return theta


def update_LP(LP, B, W):
    T1 = torch.tensordot(LP, B.conj(), dims=([0], [0]))       # (a,k,s,b)
    T2 = torch.tensordot(W, T1, dims=([0, 2], [0, 2]))         # (x,t,k,b)
    T2 = T2.permute(0, 2, 1, 3)                                 # (x,k,t,b)
    out = torch.tensordot(T2, B, dims=([1, 2], [0, 1]))        # (x,b,d)
    return out.permute(1, 0, 2)


def update_RP(RP, B, W):
    T1 = torch.tensordot(RP, B.conj(), dims=([0], [2]))        # (x,d,l,s)
    T2 = torch.tensordot(W, T1, dims=([1, 2], [0, 3]))         # (a,t,d,l)
    T2 = T2.permute(0, 2, 3, 1)                                 # (a,d,l,t)
    out = torch.tensordot(T2, B, dims=([1, 3], [2, 1]))        # (a,l,k)
    return out.permute(1, 0, 2)


def init_env(mps, W):
    n = len(mps.B)
    dtype = mps.B[0].dtype
    device = mps.B[0].device
    LP = [None] * (n + 1)
    RP = [None] * (n + 1)
    LP[0] = torch.ones((1, W[0].shape[0], 1), dtype=dtype, device=device)
    RP[n] = torch.ones((1, W[n - 1].shape[1], 1), dtype=dtype, device=device)
    for i in range(n):
        LP[i + 1] = update_LP(LP[i], mps.get_B(i, 'A'), W[i])
    for i in range(n - 1, -1, -1):
        RP[i] = update_RP(RP[i + 1], mps.get_B(i, 'B'), W[i])
    return LP, RP


#: 两站点/单站点算符的**临时量预算**（字节）。切块只在 y（MPO 中间键）方向上做，
#: 乘加次数完全不变；只是不再一次性把 (χ·d·D, χ·d) 的 LW2 / RW2 建出来 ——
#: 它们在 χ=1024、D≈44 时各约 1.5 GB，正是 χ=1024 必然 OOM 的原因。
#:
#: 默认 384 MiB：χ≤400 时算出的块大小 ≥ D ⟹ **完全走改动前的老代码路径**
#: （逐位一致）；χ 再大才真正分块。设成 None 可强制关闭切块。
_OPS_BUDGET = [384 * 2 ** 20]


def set_ops_budget(nbytes):
    """设定单个两站点算符临时量预算（字节）；None 表示不切块。"""
    _OPS_BUDGET[0] = None if nbytes is None else max(int(nbytes), 1)


def ops_budget():
    return _OPS_BUDGET[0]


class _ChunkedTwo:
    """两站点算符的**流式**形式：按 y 分块，逐块建 LWc/RWc 并累加。"""

    __slots__ = ('L', 'Wi', 'Wn', 'R', 'c', 'chiL', 'd', 'chiR', 'D')

    def __init__(self, L, W_i, W_next, R, c):
        self.L, self.Wi, self.Wn, self.R = L, W_i, W_next, R
        self.c = int(c)
        self.chiL, self.d, self.chiR = L.shape[0], W_i.shape[2], R.shape[0]
        self.D = W_i.shape[1]

    def __repr__(self):
        return '_ChunkedTwo(χ=%d, D=%d, c=%d)' % (self.chiL, self.D, self.c)


def _pick_chunk(chiL, d, chiR, D, factor=3.0):
    """按预算选 y 分块大小；预算够大就返回 D（等价于不切块）。

    ``factor``：每块峰值临时量 ≈ factor · χ·d·c·χ·d 字节（两站点 3、单站点 1.5）。
    """
    budget = _OPS_BUDGET[0]
    if budget is None:
        return D
    per = factor * chiL * d * chiR * d * 8.0
    return int(max(1, min(D, budget // max(per, 1.0))))


def init_env_strided(mps, W, keep=1):
    """按档只**物化**每 ``keep`` 个环境，其余留 ``None`` 交给 sweep 惰性重推。

    为什么必须这么做：``init_env`` 会把 2(N+1) 个 (χ, D, χ) 环境全部建出来。
    n=42、χ=409、D≈44 时单个 ≈ 59 MB ⟹ 一共 5.0 GB，**开局就超过 6 GB 卡**。
    实测 2026-11-17 的 S5 续跑正是死在这里（PyTorch 活张量 4.31 GiB）。
    按档物化后常驻只剩 ``2(N/keep+1)`` 个。
    """
    n = len(mps.B)
    dtype, device = mps.B[0].dtype, mps.B[0].device
    keep = int(keep) if keep and int(keep) > 1 else 1
    LP = [None] * (n + 1)
    RP = [None] * (n + 1)
    LP[0] = torch.ones((1, W[0].shape[0], 1), dtype=dtype, device=device)
    v = LP[0]
    for i in range(n):
        v = update_LP(v, mps.get_B(i, 'A'), W[i])
        LP[i + 1] = v if ((i + 1) % keep == 0 or i + 1 == n) else None
    RP[n] = torch.ones((1, W[n - 1].shape[1], 1), dtype=dtype, device=device)
    v = RP[n]
    for i in range(n - 1, -1, -1):
        v = update_RP(v, mps.get_B(i, 'B'), W[i])
        RP[i] = v if (i % keep == 0 or i == n or i == 0) else None
    return LP, RP


def _two_site_ops_blas(L, W_i, W_next, R):
    chiL = L.shape[0]
    d = W_i.shape[2]
    Dm = W_i.shape[1]
    chiR = R.shape[0]
    if _pick_chunk(chiL, d, chiR, Dm) < Dm:
        return _ChunkedTwo(L, W_i, W_next, R, _pick_chunk(chiL, d, chiR, Dm))
    LW = torch.tensordot(L, W_i, dims=([1], [0]))       # (x,l,b,s,t)
    LW = LW.permute(0, 3, 4, 2, 1)                      # (x,s,t,b,l)
    LW2 = LW.permute(0, 1, 3, 4, 2).reshape(chiL * d * Dm, chiL * d)
    RW = torch.tensordot(W_next, R, dims=([1], [1]))    # (b,t,s,y,r)
    RW = RW.permute(0, 3, 1, 2, 4)                      # (b,y,t,s,r)
    RW2 = RW.permute(0, 3, 4, 1, 2).reshape(Dm * d * chiR, chiR * d)
    return LW2, RW2, (chiL, d, chiR, Dm)


def _matvec_two_chunked(ops, theta, local=None):
    chiL, d, chiR, D = ops.chiL, ops.d, ops.chiR, ops.D
    theta2 = theta.reshape(chiL * d, d * chiR)
    out = None
    for y0 in range(0, D, ops.c):
        y1 = min(D, y0 + ops.c)
        c = y1 - y0
        LW = torch.tensordot(ops.L, ops.Wi[:, y0:y1], dims=([1], [0]))   # (a,b,c,s,t)
        LW = LW.permute(0, 3, 4, 2, 1)                                   # (a,s,t,c,b)
        LWc = LW.permute(0, 1, 3, 4, 2).reshape(chiL * d * c, chiL * d)
        RW = torch.tensordot(ops.Wn[y0:y1], ops.R, dims=([1], [1]))      # (c,t,s,y,r)
        RW = RW.permute(0, 3, 1, 2, 4)                                   # (c,y,t,s,r)
        RWc = RW.permute(0, 3, 4, 1, 2).reshape(c * d * chiR, chiR * d)
        tmp1 = LWc @ theta2                                              # (χ d c, d χ)
        tmp = tmp1.reshape(chiL * d, c * d * chiR)
        part = (tmp @ RWc).reshape(chiL, d, chiR, d)
        out = part if out is None else out + part
        del LW, LWc, RW, RWc, tmp1, tmp, part
    out = out.permute(0, 1, 3, 2)
    if local is not None:
        if local.dim() == 1:
            out = out + theta * local.reshape(1, d, d, 1)
        else:
            add = torch.einsum('ljr,ij->lir', theta.reshape(chiL, d * d, chiR), local)
            out = out + add.reshape(chiL, d, d, chiR)
    return out


def _matvec_two_blas(ops, theta, local=None):
    if isinstance(ops, _ChunkedTwo):
        return _matvec_two_chunked(ops, theta, local)
    LW2, RW2, (chiL, d, chiR, Dm) = ops
    tmp1 = LW2 @ theta.reshape(chiL * d, d * chiR)
    tmp = tmp1.reshape(chiL, d, Dm, d, chiR)
    out = tmp.reshape(chiL * d, Dm * d * chiR) @ RW2
    out = out.reshape(chiL, d, chiR, d).permute(0, 1, 3, 2)
    if local is not None:
        if local.dim() == 1:
            # 对角情形（Ω=0 的纯光移位）：一次广播乘就够，省掉 reshape+einsum+reshape+add 四次派发
            out = out + theta * local.reshape(1, d, d, 1)
        else:
            add = torch.einsum('ljr,ij->lir', theta.reshape(chiL, d * d, chiR), local)
            out = out + add.reshape(chiL, d, d, chiR)
    return out


class _ChunkedOne:
    """单站点算符的流式形式：按 y 分块。"""

    __slots__ = ('L', 'W', 'R', 'c', 'chiL', 'd', 'chiR', 'D')

    def __init__(self, L, W, R, c):
        self.L, self.W, self.R = L, W, R
        self.c = int(c)
        self.chiL, self.d, self.chiR = L.shape[0], W.shape[2], R.shape[0]
        self.D = W.shape[1]

    def __repr__(self):
        return '_ChunkedOne(χ=%d, D=%d, c=%d)' % (self.chiL, self.D, self.c)


def _one_site_ops_blas(L, W, R):
    chiL = L.shape[0]
    d = W.shape[2]
    Dm = W.shape[1]
    chiR = R.shape[0]
    c = _pick_chunk(chiL, d, chiR, Dm, 1.5)
    if c < Dm:
        return _ChunkedOne(L, W, R, c)
    LW = torch.tensordot(L, W, dims=([1], [0]))         # (x,l,b,s,t)
    LW = LW.permute(0, 3, 4, 2, 1)                      # (x,s,t,b,l)
    LW2 = LW.permute(0, 1, 3, 4, 2).reshape(chiL * d * Dm, chiL * d)
    R2 = R.permute(1, 2, 0).reshape(Dm * chiR, chiR)
    return LW2, R2, (chiL, d, chiR, Dm)


def _matvec_one_chunked(ops, theta, local=None):
    chiL, d, chiR, D = ops.chiL, ops.d, ops.chiR, ops.D
    theta2 = theta.reshape(chiL * d, chiR)
    R2 = ops.R.permute(1, 2, 0).reshape(D * chiR, chiR)
    out = None
    for y0 in range(0, D, ops.c):
        y1 = min(D, y0 + ops.c)
        c = y1 - y0
        LW = torch.tensordot(ops.L, ops.W[:, y0:y1], dims=([1], [0]))
        LW = LW.permute(0, 3, 4, 2, 1)
        LWc = LW.permute(0, 1, 3, 4, 2).reshape(chiL * d * c, chiL * d)
        tmp = (LWc @ theta2).reshape(chiL * d, c * chiR)
        part = (tmp @ R2[y0 * chiR:y1 * chiR]).reshape(chiL, d, chiR)
        out = part if out is None else out + part
        del LW, LWc, tmp, part
    if local is not None:
        if local.dim() == 1:
            out = out + theta * local.reshape(1, d, 1)
        else:
            out = out + torch.einsum('ljr,ij->lir', theta, local)
    return out


def _matvec_one_blas(ops, theta, local=None):
    if isinstance(ops, _ChunkedOne):
        return _matvec_one_chunked(ops, theta, local)
    LW2, R2, (chiL, d, chiR, Dm) = ops
    tmp1 = LW2 @ theta.reshape(chiL * d, chiR)
    tmp = tmp1.reshape(chiL * d, Dm * chiR)
    out = (tmp @ R2).reshape(chiL, d, chiR)
    if local is not None:
        if local.dim() == 1:
            out = out + theta * local.reshape(1, d, 1)
        else:
            out = out + torch.einsum('ljr,ij->lir', theta, local)
    return out


def taylor_expm(matvec, theta, alpha, tol=1e-6, max_order=TAYLOR_MAX_ORDER):
    """exp(alpha*H) theta by Taylor; returns (out|None, order) like the numpy one.

    The old version predicted an order and returned the truncated sum
    unconditionally; at |alpha|*||H|| ~ 10 the tail is ~1e4 and the state
    silently exploded (norm ratio 263x measured).  Convergence is now checked
    on the last term, and the caller must fall back to Lanczos otherwise.
    """
    norm0 = torch.linalg.vector_norm(theta).item()
    if norm0 == 0.0:
        return theta.clone(), 0
    out = theta.clone()
    term = theta.clone()
    last = int(max_order)
    for k in range(1, last + 1):
        # 原地累加：``out + term`` / ``term * (a/k)`` 每阶各多开一块 θ 大小的临时量，
        # 每步 161 次局域传播 × 约 8 阶 = 上千次多余分配/kernel 启动。matvec 返回新张量，
        # 所以 next(term) 可以安全地原地缩放与累加（数学完全一致）。
        term = matvec(term)
        term.mul_(alpha / k)
        out.add_(term)
        # 收敛判据每 _TAYLOR_CHECK_EVERY 阶查一次：每次查要一次全规约 + 一次 .item()
        # 的强制同步（实测约 6 个 kernel + 73 µs 同步），逐步查是这里最大的 CPU 开销之一。
        # 少查几次只是多算几阶（更准），不会漏判。
        if k % _TAYLOR_CHECK_EVERY == 0 or k == last:
            if torch.linalg.vector_norm(term).item() <= tol * norm0:
                return out, k
    return None, last


def lanczos_expm(matvec, theta, alpha, krylov_dim=20, tol=1e-10):
    """exp(alpha*H) theta for Hermitian H, full reorthogonalisation (torch)."""
    norm0 = torch.linalg.vector_norm(theta).item()
    if norm0 == 0.0:
        return theta.clone()
    v = theta.reshape(-1) / norm0
    V = [v]
    alphas = []
    betas = []
    for _ in range(int(krylov_dim)):
        w = matvec(V[-1].reshape(theta.shape)).reshape(-1)
        a = torch.real(torch.vdot(V[-1], w)).item()
        w = w - a * V[-1]
        if betas:
            w = w - betas[-1] * V[-2]
        for u in V:
            w = w - torch.vdot(u, w) * u
        b = torch.linalg.vector_norm(w).item()
        alphas.append(a)
        if b < tol:
            break
        betas.append(b)
        V.append(w / b)
    m = len(alphas)
    if m == 0:
        return theta.clone()
    T = torch.diag(torch.tensor(alphas, dtype=torch.float64))
    if m > 1:
        off = torch.tensor(betas[:m - 1], dtype=torch.float64)
        T = T + torch.diag(off, 1) + torch.diag(off, -1)
    evals, evecs = torch.linalg.eigh(T.cpu())
    cdt = torch.complex64 if theta.dtype == torch.complex64 else torch.complex128
    coeff = (evecs.to(torch.complex128)
             @ (torch.exp(alpha * evals.to(torch.complex128))
                * evecs[0, :].to(torch.complex128))).to(cdt).to(theta.device)
    out = torch.zeros_like(V[0])
    for j in range(m):
        out = out + coeff[j] * V[j]
    return (out * norm0).reshape(theta.shape).to(theta.dtype)


def local_expm(matvec, theta, alpha, krylov_dim=20, tol=1e-6,
               method='auto', taylor_max_order=TAYLOR_MAX_ORDER):
    if method in ('taylor', 'auto'):
        out, order = taylor_expm(matvec, theta, alpha, tol, taylor_max_order)
        if out is not None:
            return out
        if method == 'taylor':
            raise RuntimeError('Taylor series did not converge; increase max_order')
    return lanczos_expm(matvec, theta, alpha, krylov_dim, tol)


def _svd_guarded(mat, chi_max, truncerr, res_tol=1e-9, cond_max=1e8):
    """Fast gesvda SVD with a residual/condition guard and default fallback."""
    try:
        U, S, Vh = torch.linalg.svd(mat, full_matrices=False, driver='gesvda')
        rec = (U * S) @ Vh
        den = torch.linalg.matrix_norm(mat)
        res = float(torch.linalg.matrix_norm(mat - rec) / den) if float(den) > 0 else 1.0
        S_np = S.detach().cpu().numpy()
        keep0 = int(np.sum(S_np > max(truncerr * S_np[0], 1e-12)))
        keep0 = max(1, min(int(chi_max), keep0, len(S_np)))
        cond = float(S_np[0] / S_np[keep0 - 1]) if S_np[keep0 - 1] > 0 else float('inf')
    except Exception:
        res, cond = float('inf'), float('inf')
    if np.isfinite(res) and np.isfinite(cond) and res <= res_tol and cond <= cond_max:
        return U, S, Vh, 'gesvda', res, cond
    U, S, Vh = torch.linalg.svd(mat, full_matrices=False)
    return U, S, Vh, 'fallback', res, cond


_NMAT_NP = np.diag([0.0, 1.0]).astype(complex)


def charges_of_tensors(B):
    """从（混合规范的）MPS 张量反推每个键的整数电荷 —— 纯 numpy，不依赖 torch。

    做法：左粒子数算符 ``N_left`` 在键基下、对电荷纯的态是**对角**的，
    对角元就是该键基的激发数。逐站点递推两个环境：

        envI' = envI ⊗ B ⊗ B*                      （恒等转移）
        envN' = envN ⊗ B ⊗ B* + envI ⊗ B n B*      （N_left 转移）

    于是 ``q_k = diag(envN_k) / diag(envI_k)``（取整）。S 不参与递推是安全的：
    电荷纯时 S 按电荷块对角，不会把权重混到别的扇区。

    返回 ``(q, resid)``：
      q     : ``n+1`` 个 int64 数组（q[0] 恒为 [0]，q[n] 恒为 [N_tot]）；
      resid : ``max |frac − round(frac)|``，即"电荷纯度"残差。乘积态/守恒演化约 1e-15，
              叠加态或基态会显著非零 —— 调用方据此拒绝而不是静默算错。
    """
    n = len(B)
    q, resid = [], 0.0
    envI = np.ones((1, 1), complex)
    envN = np.zeros((1, 1), complex)

    def _report(envI, envN):
        di = np.diag(envI)
        dn = np.diag(envN)
        # 相对阈值：键基里权重≈0 的向量（零奇异值/被截断）电荷不可辨，
        # 绝不能因此把整个态判成"不纯"——那会把合法的续算拒掉。
        # 这类向量的电荷一律沿用本键权重最大的那个，残差只在"显著"项上统计。
        scale = float(np.max(np.abs(di))) if di.size else 1.0
        ok = np.abs(di) > 1e-8 * max(scale, 1e-300)
        frac = np.zeros(di.size)
        frac[ok] = np.real(dn[ok] / di[ok])
        r_diag = (float(np.max(np.abs(frac[ok] - np.rint(frac[ok])))) if ok.any() else 1.0)
        labels = np.rint(frac).astype(np.int64)
        if ok.any() and not ok.all():
            labels[~ok] = labels[ok][int(np.argmax(np.abs(di[ok])))]
        # 光看对角比不够：两个扇区的叠加态，envN 的对角比仍可能是整数。
        # 必须验证 envN 真的是 diag(labels)·envI（即离对角泄漏为零）。
        resid_mat = envN - np.diag(labels.astype(complex)) @ envI
        denom = max(float(np.max(np.abs(envN))), float(np.max(np.abs(envI))), 1e-300)
        r_off = float(np.max(np.abs(resid_mat)) / denom)
        return labels, max(r_diag, r_off)

    for i in range(n):
        qi, r = _report(envI, envN)
        q.append(qi)
        resid = max(resid, r)
        Ai = np.asarray(B[i], complex)
        envN = (np.einsum('ab,asc,bsd->cd', envN, Ai, np.conj(Ai), optimize=True)
                + np.einsum('ab,asc,st,btd->cd', envI, Ai, _NMAT_NP,
                            np.conj(Ai), optimize=True))
        envI = np.einsum('ab,asc,bsd->cd', envI, Ai, np.conj(Ai), optimize=True)
    qn, r = _report(envI, envN)
    q.append(qn)
    resid = max(resid, r)
    if any((x < 0).any() for x in q):
        resid = max(resid, 1.0)
    return q, resid


def _q_tensor(v, device):
    if torch.is_tensor(v):
        return v.to(device=device, dtype=torch.long)
    return torch.as_tensor(np.asarray(v, dtype=np.int64), dtype=torch.long,
                           device=device)


def block_svd_theta_exact(theta, qL, qR, chi_max, truncerr):
    """**精确**的电荷分辨 SVD：每个电荷块各自做 SVD，截断永远不跨扇区。

    （试过把各块零填充成 (nb, W, W) 批张量、用一次 batched `torch.linalg.svd`：
    填充要 pad 到**最大块**的尺寸，χ=128 时总浮点 nb·W³ 反而超过整矩阵，实测
    x2.55 比逐块还慢。所以这里保留逐块调用——它已经是这个数学下最省的形状。）
    """
    chiL, d, d2, chiR = theta.shape
    rowq = (_q_tensor(qL, theta.device)[:, None]
            + torch.arange(d, device=theta.device)).reshape(-1)
    colq = (_q_tensor(qR, theta.device)[None, :]
            - torch.arange(d2, device=theta.device)[:, None]).reshape(-1)
    mat = theta.reshape(chiL * d, d2 * chiR)
    Us, Ss, Vs, Qs = [], [], [], []
    for Q in torch.unique(rowq).tolist():
        rows = torch.nonzero(rowq == Q, as_tuple=False).flatten()
        cols = torch.nonzero(colq == Q, as_tuple=False).flatten()
        if rows.numel() == 0 or cols.numel() == 0:
            continue
        u, s, vh = torch.linalg.svd(mat.index_select(0, rows).index_select(1, cols),
                                    full_matrices=False)
        Us.append((u, rows))
        Ss.append(s)
        Vs.append((vh, cols))
        Qs.append(torch.full((s.numel(),), int(Q), dtype=torch.long, device=theta.device))
    if not Ss:
        raise RuntimeError('block_svd: 没有任何非零块（电荷表与键维不匹配？）')
    nk = sum(x.numel() for x in Ss)
    u_all = torch.zeros((chiL * d, nk), dtype=theta.dtype, device=theta.device)
    vh_all = torch.zeros((nk, d2 * chiR), dtype=theta.dtype, device=theta.device)
    off = 0
    for (uu, rows), ss, (vv, cols) in zip(Us, Ss, Vs):
        nb = ss.numel()
        cs = torch.arange(off, off + nb, device=theta.device)
        u_all[rows[:, None], cs[None, :]] = uu
        vh_all[cs[:, None], cols[None, :]] = vv
        off += nb
    s = torch.cat(Ss)
    qnew = torch.cat(Qs)
    # ⚠ 必须**全局按奇异值降序重排**再截断：torch.cat 给出的是"按块拼接"的顺序，
    # 直接 s[:keep] 会变成"按块顺序砍"，把排在后面的扇区整块丢掉（小系统块总和
    # 不到 χ 时看不出来，42 点 χ=64 立刻把态截坏：P_z 从 1.0 掉到 0.11）。
    # 重排不改变"截断不跨扇区"：每个向量本来就整条属于一个电荷块。
    order = torch.argsort(s, descending=True)
    s = s[order]
    qnew = qnew[order]
    u_all = u_all[:, order]
    vh_all = vh_all[order, :]
    thr = torch.clamp(truncerr * s[0], min=1e-12) if truncerr > 0 else None
    keep = int(torch.count_nonzero(s > thr).item()) if thr is not None else int(s.numel())
    keep = max(1, min(int(chi_max) if chi_max else keep, keep, int(s.numel())))
    return (u_all[:, :keep].reshape(chiL, d, keep),
            s[:keep],
            vh_all[:keep, :].reshape(keep, d2, chiR),
            qnew[:keep])


def theta_mask(chiL, d, d2, chiR, qL, qR, dtype, device):
    """结构零掩码（4 维，可直接乘到 θ）：qL[a]+s1+s2 == qR[b] 处 1，否则 0。

    ⚠ **不要缓存**。这里曾经有一个 ``_MASK_CACHE``（最多 4096 条、持 q 的引用），
    初衷是"键维稳定后几乎全命中"。但 U(1) 路径上 `sweep` 每步都会改写 ``q[i+1]``
    （SVD 重排后是**新对象**），于是键每步都变、永远不命中，而缓存里躺着
    84 条/次扫掠、每条 ``χL·d·d2·χR`` 的 float32 掩码。
    χ=430 时约 **85 MB/步** 净增长 —— 这正是 2026-11-17 两次 S5 续跑
    "活张量 4.31 GiB、步速从 4.7 s 掉到 45 s、最后 OOM" 的真凶。
    掩码每次只被用一次（乘到 θ 上），构造成本 6 个小 kernel，不值得缓存。
    """
    rowq = (_q_tensor(qL, device)[:, None]
            + torch.arange(d, device=device)[None, :]).reshape(-1)          # chiL*d
    colq = (_q_tensor(qR, device)[None, :]
            - torch.arange(d2, device=device)[:, None]).reshape(-1)        # d2*chiR
    mk = (rowq[:, None] == colq[None, :]).reshape(chiL, d, d2, chiR)
    return mk.to(torch.float32 if dtype == torch.complex64 else torch.float64)


_Q_CACHE = {}


def _q_tables(qL, qR, d, d2, device):
    """缓存 rowq / colq / one-hot / 扇区值 —— 只随 (qL,qR) 变，键维稳定后全是命中。"""
    key = (str(device), d, d2,
           hash(tuple(torch.as_tensor(qL).cpu().tolist())),
           hash(tuple(torch.as_tensor(qR).cpu().tolist())))
    hit = _Q_CACHE.get(key)
    if hit is not None:
        return hit
    lq = _q_tensor(qL, device)
    rq_ = _q_tensor(qR, device)
    rowq = (lq[:, None] + torch.arange(d, device=device)[None, :]).reshape(-1)
    colq = (rq_[None, :] - torch.arange(d2, device=device)[:, None]).reshape(-1)
    qvals = torch.unique(rowq)
    oh = (rowq[:, None] == qvals[None, :]).to(torch.float32)
    if len(_Q_CACHE) > 64:
        _Q_CACHE.clear()
    _Q_CACHE[key] = (rowq, colq, oh, qvals)
    return _Q_CACHE[key]


def block_svd_theta(theta, qL, qR, chi_max, truncerr, fast=False):
    """电荷分辨的 SVD → (U(chiL,d,k), S(k), Vh(k,d2,chiR), qnew(k))。

    两条实现，**默认走精确的那条**：

    * ``fast=False``（默认）→ :func:`block_svd_theta_exact`：每个电荷块**各自**
      做 SVD，截断永远不跨扇区，与"逐块调用"逐位等价；批处理只省 kernel 启动，
      不改数学。实测与 dense（无截断）差 1.9e-15。
    * ``fast=True``：一次稠密 SVD + 按扇区权重给奇异向量贴标签。省，但跨扇区
      近简并时会贴错，下一步入口的掩码会把那部分权重投掉 —— 实测偏差
      ~1.5e-6/ns（c128、无截断）。它只是为"和旧结果对拍"保留的参考路径。
    """
    if not fast:
        return block_svd_theta_exact(theta, qL, qR, chi_max, truncerr)
    chiL, d, d2, chiR = theta.shape
    rowq, colq, oh, qvals = _q_tables(qL, qR, d, d2, theta.device)
    mat = theta.reshape(chiL * d, d2 * chiR)
    u, s, vh = torch.linalg.svd(mat, full_matrices=False)
    w = oh.to(u.real.dtype).T @ (u.real.square() + u.imag.square())
    qnew = qvals[w.argmax(dim=0)]
    # 截断：LAPACK/cuSOLVER 返回的 s 已按降序，无需 argsort；用静态切片
    # （与 dense 路径同款，只付一次 .item() 同步，避免布尔索引带来的数据依赖拷贝）
    thr = torch.clamp(truncerr * s[0], min=1e-12) if truncerr > 0 else None
    keep = int(torch.count_nonzero(s > thr).item()) if thr is not None else int(s.numel())
    keep = max(1, min(int(chi_max) if chi_max else keep, keep, int(s.numel())))
    return (u[:, :keep].reshape(chiL, d, keep),
            s[:keep],
            vh[:keep, :].reshape(keep, d2, chiR),
            qnew[:keep])


def two_site_step(mps, i, W, LP, RP, alpha, chi_max=200, truncerr=1e-10,
                  taylor_tol=1e-6, taylor_order=TAYLOR_MAX_ORDER, svd_device='cuda',
                  svd_driver=None, svd_method='svd', guard_stats=None,
                  krylov_dim=20, local=None, q=None):
    theta = mps.get_theta(i, 2)
    ops = _two_site_ops_blas(LP[i], W[i], W[i + 1], RP[i + 2])
    if q is not None:
        exp = (LP[i].shape[0], 2, 2, RP[i + 2].shape[0])
        if tuple(theta.shape) != exp:
            raise RuntimeError(
                'U(1) 路径环境失配: theta.shape=%s 与 (LP[i],d,d,RP[i+2])=%s 不一致'
                '（i=%d, 说明 RP 或 LP 是上一轮/初值，未随键维增长刷新）'
                % (tuple(theta.shape), exp, i))
        # 电荷表必须与当前键维同步：`sweep` 会**原地改写** q，若调用方跨"不同的态"复用了
        # 同一份 q（典型：克隆态或换 checkpoint 后没重导），这里会以一个看不懂的
        # reshape 尺寸错误崩掉。先查长度，给一条能直接照做的报错。
        if int(q[i].numel()) != theta.shape[0] or int(q[i + 2].numel()) != theta.shape[3]:
            raise RuntimeError(
                'U(1) 电荷表与键维失步: q[%d] 长 %d（应为 %d）、q[%d] 长 %d（应为 %d）。'
                'sweep 会原地改写 q，同一份 q 不能跨不同的态复用；'
                '克隆态 / 换 checkpoint 之后必须重新导出电荷表。'
                % (i, int(q[i].numel()), theta.shape[0],
                   i + 2, int(q[i + 2].numel()), theta.shape[3]))
        chiL0, d0, d20, chiR0 = theta.shape
        mk = theta_mask(chiL0, d0, d20, chiR0, q[i], q[i + 2],
                        theta.dtype, theta.device).to(theta.real.dtype)
    theta = local_expm(lambda th: _matvec_two_blas(ops, th, local), theta, alpha,
                       krylov_dim, taylor_tol, 'auto', taylor_order)
    chiL, d, d2, chiR = theta.shape
    if q is not None:
        # 电荷路径：入场已纯（上一步产物），只在 expm 之后掩码一次即可
        theta = theta * mk
        U, S, Vh, qnew = block_svd_theta(theta, q[i], q[i + 2], chi_max, truncerr)
        keep = int(S.numel())
        sn = torch.linalg.vector_norm(S)
        if float(sn) > 0.0:
            S = S / sn
        mps.set_B(i, U, (1.0, 0.0))
        mps.S[i + 1] = S
        mps.set_B(i + 1, Vh, (0.0, 1.0))
        q[i + 1] = qnew
        return keep
    mat = theta.reshape(chiL * d, d2 * chiR)
    if svd_method == 'guarded':
        U, S, Vh, used, res, cond = _svd_guarded(mat, chi_max, truncerr)
        S_np = S.detach().cpu().numpy()
        keep = int(np.sum(S_np > max(truncerr * S_np[0], 1e-12)))
        keep = max(1, min(int(chi_max), keep, len(S_np)))
        U = U[:, :keep]
        S = S[:keep]
        Vh = Vh[:keep, :]
        if guard_stats is not None:
            guard_stats[used] = guard_stats.get(used, 0) + 1
            guard_stats['max_res'] = max(guard_stats.get('max_res', 0.0), res)
            guard_stats['max_cond'] = max(guard_stats.get('max_cond', 0.0), cond)
    elif svd_device == 'cpu':
        # numpy/LAPACK is faster than cuSOLVER for complex128 at chi<=128.
        U_np, S_np, Vh_np = np.linalg.svd(mat.detach().cpu().numpy(),
                                          full_matrices=False)
        keep = int(np.sum(S_np > max(truncerr * S_np[0], 1e-12)))
        keep = max(1, min(int(chi_max), keep, len(S_np)))
        U = torch.as_tensor(U_np[:, :keep], dtype=theta.dtype, device=theta.device)
        S = torch.as_tensor(S_np[:keep], dtype=torch.float32 if theta.dtype == torch.complex64 else torch.float64,
                            device=theta.device)
        Vh = torch.as_tensor(Vh_np[:keep, :], dtype=theta.dtype, device=theta.device)
    else:
        if svd_driver:
            U, S, Vh = torch.linalg.svd(mat, full_matrices=False,
                                        driver=svd_driver)
        else:
            U, S, Vh = torch.linalg.svd(mat, full_matrices=False)
        # keep 在 device 上数：旧写法 ``S.detach().cpu().numpy()`` 每步把 240 个 float
        # 拉回主机再做 numpy 求和（81 次/步），换成一个标量的 .item()。
        thr = torch.clamp(truncerr * S[0], min=1e-12)
        keep = int(torch.count_nonzero(S > thr).item())
        keep = max(1, min(int(chi_max), keep, int(S.numel())))
        U = U[:, :keep]
        S = S[:keep]
        Vh = Vh[:keep, :]
    sn = torch.linalg.vector_norm(S)
    if float(sn) > 0.0:
        S = S / sn
    mps.set_B(i, U.reshape(chiL, d, keep), (1.0, 0.0))
    mps.S[i + 1] = S
    mps.set_B(i + 1, Vh.reshape(keep, d2, chiR), (0.0, 1.0))
    return keep


def one_site_step(mps, j, W, LP, RP, alpha, taylor_tol=1e-6,
                  taylor_order=TAYLOR_MAX_ORDER, krylov_dim=20, local=None,
                  q=None):
    theta = mps.get_theta(j, 1)
    ops = _one_site_ops_blas(LP[j], W[j], RP[j + 1])
    if q is not None:
        chiL0, d0, chiR0 = theta.shape
        rowq = (_q_tensor(q[j], theta.device)[:, None]
                + torch.arange(d0, device=theta.device)[None, :])
        mk = rowq[:, :, None] == _q_tensor(q[j + 1], theta.device)[None, None, :]
        theta = torch.where(mk, theta, torch.zeros((), dtype=theta.dtype,
                                                   device=theta.device))
    theta = local_expm(lambda th: _matvec_one_blas(ops, th, local), theta, alpha,
                       krylov_dim, taylor_tol, 'auto', taylor_order)
    if q is not None:
        theta = torch.where(mk, theta, torch.zeros((), dtype=theta.dtype,
                                                   device=theta.device))
    mps.set_B(j, theta, (1.0, 1.0))


def _two_site_local(hi, hj):
    if hi.dim() == 1 and hj.dim() == 1:
        # 对角：两站点空间的 4 个对角元就是 h_i[s] + h_j[s']，直接拼，不用 kron
        return (hi.reshape(2, 1) + hj.reshape(1, 2)).reshape(4)
    eye = torch.eye(2, dtype=hi.dtype, device=hi.device)
    return torch.kron(hi, eye) + torch.kron(eye, hj)


def _lazy_LP(LP, i, mps, W):
    """取 LP[i]：若被 checkpoint 成 None，就从最近的已存下标沿 update_LP 推过来。

    LP[j] 依赖 LP[j-1]，所以往回找 j ≤ i，再正向推 update_LP(B[j..i-1])。
    """
    if LP[i] is not None:
        return LP[i]
    j = i - 1
    while j > 0 and LP[j] is None:
        j -= 1
    v = LP[j]
    for k in range(j, i):
        v = update_LP(v, mps.B[k], W[k])
    return v


def _lazy_RP(RP, i, mps, W, n):
    """取 RP[i]：RP[j] 依赖 RP[j+1]，所以找最近的已存 j ≥ i，再反向推。"""
    if RP[i] is not None:
        return RP[i]
    j = i + 1
    while j < n and RP[j] is None:
        j += 1
    v = RP[j]
    for k in range(j - 1, i - 1, -1):
        v = update_RP(v, mps.B[k], W[k])
    return v


def sweep(mps, W, LP, RP, dt_ns, chi_max=200, truncerr=1e-10,
          taylor_tol=1e-6, taylor_order=TAYLOR_MAX_ORDER, svd_device='cuda',
          svd_driver=None, svd_method='svd', guard_stats=None, krylov_dim=20,
          local=None, cancel=None, q=None, env_every=1, ):
    """两站点 TDVP 的一个完整 sweep（左右各一趟）。

    ``env_every``：**环境（LP/RP）按档保存，其余现算**，把显存从 2N 个环境降到
    2N/env_every 个。默认 1 = 全存（与改动前逐位一致）。

    """
    n = len(mps.B)
    dt = float(dt_ns) * (2.0 * math.pi * 1e-3)
    keep = int(env_every) if env_every and int(env_every) > 1 else 1
    lazy = keep > 1
    for i in range(0, n - 2):
        _check(cancel)
        h2 = _two_site_local(local[i], local[i + 1]) if local is not None else None
        if lazy:
            # 只为 two_site_step 提供它真正要读的 LP[i] / RP[i+2] 两个槽位
            Lv = [None] * (n + 1)
            Rv = [None] * (n + 1)
            Lv[i] = LP[i] if LP[i] is not None else _lazy_LP(LP, i, mps, W)
            Rv[i + 2] = (RP[i + 2] if RP[i + 2] is not None
                         else _lazy_RP(RP, i + 2, mps, W, n))
            two_site_step(mps, i, W, Lv, Rv, -0.5j * dt, chi_max, truncerr,
                          taylor_tol, taylor_order, svd_device, svd_driver,
                          svd_method, guard_stats, krylov_dim, h2, q)
            LP[i + 1] = update_LP(Lv[i], mps.B[i], W[i])
        else:
            two_site_step(mps, i, W, LP, RP, -0.5j * dt, chi_max, truncerr,
                          taylor_tol, taylor_order, svd_device, svd_driver,
                          svd_method, guard_stats, krylov_dim, h2, q)
            LP[i + 1] = update_LP(LP[i], mps.B[i], W[i])
        if lazy and (i + 1) % keep:
            LP[i + 1] = None                    # 不按档的就丢掉，需要时现算
        if lazy:
            Lv[i + 1] = _lazy_LP(LP, i + 1, mps, W)
            one_site_step(mps, i + 1, W, Lv, Rv, +0.5j * dt,
                          taylor_tol, taylor_order, krylov_dim,
                          None if local is None else local[i + 1], q)
        else:
            one_site_step(mps, i + 1, W, LP, RP, +0.5j * dt,
                          taylor_tol, taylor_order, krylov_dim,
                          None if local is None else local[i + 1], q)
    for i in range(n - 2, -1, -1):
        _check(cancel)
        alpha = -1.0j * dt if i == n - 2 else -0.5j * dt
        h2 = _two_site_local(local[i], local[i + 1]) if local is not None else None
        if lazy:
            Lv = [None] * (n + 1)
            Rv = [None] * (n + 1)
            Lv[i] = LP[i] if LP[i] is not None else _lazy_LP(LP, i, mps, W)
            Rv[i + 2] = (RP[i + 2] if RP[i + 2] is not None
                         else _lazy_RP(RP, i + 2, mps, W, n))
            two_site_step(mps, i, W, Lv, Rv, alpha, chi_max, truncerr,
                          taylor_tol, taylor_order, svd_device, svd_driver,
                          svd_method, guard_stats, krylov_dim, h2, q)
            if i > 0:
                RP[i + 1] = update_RP(Rv[i + 2], mps.B[i + 1], W[i + 1])
                if (i + 1) % keep:
                    RP[i + 1] = None
                Rv[i + 1] = _lazy_RP(RP, i + 1, mps, W, n)
                one_site_step(mps, i, W, Lv, Rv, +0.5j * dt,
                              taylor_tol, taylor_order, krylov_dim,
                              None if local is None else local[i], q)
        else:
            two_site_step(mps, i, W, LP, RP, alpha, chi_max, truncerr,
                          taylor_tol, taylor_order, svd_device, svd_driver,
                          svd_method, guard_stats, krylov_dim, h2, q)
            if i > 0:
                RP[i + 1] = update_RP(RP[i + 2], mps.B[i + 1], W[i + 1])
                one_site_step(mps, i, W, LP, RP, +0.5j * dt,
                              taylor_tol, taylor_order, krylov_dim,
                              None if local is None else local[i], q)


def expectation_pops(mps, op=None, device='cpu'):
    n = len(mps.B)
    out = np.zeros(n, dtype=float)
    if op is None:
        op = torch.tensor([[0.0, 0.0], [0.0, 1.0]], dtype=mps.B[0].dtype,
                          device=mps.B[0].device)
    for i in range(n):
        th = mps.get_theta(i, 1)
        out[i] = float(torch.real(torch.einsum('lsr,st,ltr->', th.conj(), op, th)).item())
    return out


def evolve_torch(calib, psi0=None, t_grid=None, Om=None, delta=None,
                 gamma=None, terms=None, chi_max=200, truncerr=1e-10,
                 max_step_ns=None, taylor_tol=1e-6, taylor_order=12,
                 device='cuda', dtype='complex64', progress=None, order=None,
                 svd_device='cuda', svd_driver=None, svd_method='svd',
                 guard_stats=None):
    from src.core.manybody.dmrg import terms_from_calib
    from src.core.manybody.couplings import active_terms

    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is not available')
    tdtype = torch.complex128 if dtype == 'complex128' else torch.complex64
    n = len(calib.get('atoms') or [])
    t = np.asarray(t_grid, float)
    if t.ndim != 1 or t.size < 2 or np.any(np.diff(t) < 0):
        raise ValueError('t_grid must be a nondecreasing 1-D array with >=2 points')
    Om = np.zeros(n, complex) if Om is None else np.asarray(Om, complex)
    delta = np.zeros(n) if delta is None else np.asarray(delta, float)
    gamma = np.zeros(n) if gamma is None else np.asarray(gamma, float)
    if np.any(np.abs(gamma) > 0.0):
        raise ValueError('torch TDVP prototype only supports gamma=0')
    selected = dict(calib, terms=list(active_terms(calib) if terms is None else terms))
    order, onsite, couplings, info = terms_from_calib(selected, Om, delta, gamma,
                                                      order=order)
    order = list(map(int, order))
    W_np = build_mpo(onsite, couplings, n)
    W = [torch.as_tensor(w, dtype=tdtype, device=device) for w in W_np]
    mps = FormTorchMPS.product(n, psi0, device=device, dtype=tdtype)
    if order != list(range(n)):
        one = torch.ones(1, dtype=torch.float32, device=device)
        mps = FormTorchMPS([mps.B[a] for a in order], [one.clone() for _ in range(n + 1)],
                       [(0.0, 1.0)] * n)
    LP, RP = init_env(mps, W)
    pops = np.zeros((len(t), n), dtype=float)
    ent = np.zeros(len(t), dtype=float)
    def _pops():
        pm = expectation_pops(mps)
        pa = np.empty(n, dtype=float)
        pa[order] = pm
        return pa

    pops[0] = _pops()
    ent[0] = _entropy(mps)
    max_chi = 0
    for k in range(1, len(t)):
        span = float(t[k] - t[k - 1])
        nsub = 1 if max_step_ns is None else max(1, int(np.ceil(span / max_step_ns)))
        for a, b in zip(np.linspace(t[k - 1], t[k], nsub + 1)[:-1],
                        np.linspace(t[k - 1], t[k], nsub + 1)[1:]):
            sweep(mps, W, LP, RP, b - a, chi_max, truncerr,
                  taylor_tol, taylor_order, svd_device, svd_driver,
                  svd_method, guard_stats)
            max_chi = max(max_chi, max(len(s) for s in mps.S))
            if progress is not None:
                progress(float((k - 1 + (b - t[k - 1]) / span) / (len(t) - 1)))
        pops[k] = _pops()
        ent[k] = _entropy(mps)
    if progress is not None:
        progress(1.0)
    return dict(t=t, pops_atom=pops, S=ent, n=n, max_chi=max_chi,
                device=device, dtype=dtype, guard_stats=guard_stats)


def _entropy(mps):
    s = mps.S[len(mps.B) // 2].detach().cpu().numpy().astype(float)
    p = s * s
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)))

