# -*- coding: utf-8 -*-
"""Shared CUDA two-site TDVP kernel, including the CPU SVD branch.

Promoted from scripts/tdvp_fast/torch_tdvp.py after N24 benchmarks. The
prototype compatibility entry and the product backend use this same kernel.
"""
import math
import numpy as np
import torch

from .tdvp_dense import build_mpo, expectation_pops as _np_pops
from .local_expm import TAYLOR_MAX_ORDER

#: Taylor 收敛判据每隔这么多阶查一次（每次查 = 一次全规约 + 一次 .item() 强制同步）。
#: 少查只意味着多算两阶（更准），不会漏判；见 taylor_expm 里的注释。
_TAYLOR_CHECK_EVERY = 4

from .runtime import check_cancel as _check_cancel

_FORMS = {'A': (1.0, 0.0), 'B': (0.0, 1.0), 'Th': (1.0, 1.0),
          'G': (0.0, 0.0), 'C': (0.5, 0.5)}


def _check(cancel):
    _check_cancel(cancel=cancel)


class TorchMPS:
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
    device = mps.B[0].device
    dtype = mps.B[0].dtype
    LP = [None] * (n + 1)
    RP = [None] * (n + 1)
    LP[0] = torch.ones((1, W[0].shape[0], 1), dtype=dtype, device=device)
    RP[n] = torch.ones((1, W[n - 1].shape[1], 1), dtype=dtype, device=device)
    for i in range(n):
        LP[i + 1] = update_LP(LP[i], mps.get_B(i, 'A'), W[i])
    for i in range(n - 1, -1, -1):
        RP[i] = update_RP(RP[i + 1], mps.get_B(i, 'B'), W[i])
    return LP, RP


def _two_site_ops_blas(L, W_i, W_next, R):
    chiL = L.shape[0]
    d = W_i.shape[2]
    Dm = W_i.shape[1]
    chiR = R.shape[0]
    LW = torch.tensordot(L, W_i, dims=([1], [0]))       # (x,l,b,s,t)
    LW = LW.permute(0, 3, 4, 2, 1)                      # (x,s,t,b,l)
    LW2 = LW.permute(0, 1, 3, 4, 2).reshape(chiL * d * Dm, chiL * d)
    RW = torch.tensordot(W_next, R, dims=([1], [1]))    # (b,t,s,y,r)
    RW = RW.permute(0, 3, 1, 2, 4)                      # (b,y,t,s,r)
    RW2 = RW.permute(0, 3, 4, 1, 2).reshape(Dm * d * chiR, chiR * d)
    return LW2, RW2, (chiL, d, chiR, Dm)


def _matvec_two_blas(ops, theta, local=None):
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


def _one_site_ops_blas(L, W, R):
    chiL = L.shape[0]
    d = W.shape[2]
    Dm = W.shape[1]
    chiR = R.shape[0]
    LW = torch.tensordot(L, W, dims=([1], [0]))         # (x,l,b,s,t)
    LW = LW.permute(0, 3, 4, 2, 1)                      # (x,s,t,b,l)
    LW2 = LW.permute(0, 1, 3, 4, 2).reshape(chiL * d * Dm, chiL * d)
    R2 = R.permute(1, 2, 0).reshape(Dm * chiR, chiR)
    return LW2, R2, (chiL, d, chiR, Dm)


def _matvec_one_blas(ops, theta, local=None):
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


def two_site_step(mps, i, W, LP, RP, alpha, chi_max=200, truncerr=1e-10,
                  taylor_tol=1e-6, taylor_order=TAYLOR_MAX_ORDER, svd_device='cuda',
                  svd_driver=None, svd_method='svd', guard_stats=None,
                  krylov_dim=20, local=None):
    theta = mps.get_theta(i, 2)
    ops = _two_site_ops_blas(LP[i], W[i], W[i + 1], RP[i + 2])
    theta = local_expm(lambda th: _matvec_two_blas(ops, th, local), theta, alpha,
                       krylov_dim, taylor_tol, 'auto', taylor_order)
    chiL, d, d2, chiR = theta.shape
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
                  taylor_order=TAYLOR_MAX_ORDER, krylov_dim=20, local=None):
    theta = mps.get_theta(j, 1)
    ops = _one_site_ops_blas(LP[j], W[j], RP[j + 1])
    theta = local_expm(lambda th: _matvec_one_blas(ops, th, local), theta, alpha,
                       krylov_dim, taylor_tol, 'auto', taylor_order)
    mps.set_B(j, theta, (1.0, 1.0))


def _two_site_local(hi, hj):
    if hi.dim() == 1 and hj.dim() == 1:
        # 对角：两站点空间的 4 个对角元就是 h_i[s] + h_j[s']，直接拼，不用 kron
        return (hi.reshape(2, 1) + hj.reshape(1, 2)).reshape(4)
    eye = torch.eye(2, dtype=hi.dtype, device=hi.device)
    return torch.kron(hi, eye) + torch.kron(eye, hj)


def sweep(mps, W, LP, RP, dt_ns, chi_max=200, truncerr=1e-10,
          taylor_tol=1e-6, taylor_order=TAYLOR_MAX_ORDER, svd_device='cuda',
          svd_driver=None, svd_method='svd', guard_stats=None, krylov_dim=20,
          local=None, cancel=None):
    n = len(mps.B)
    dt = float(dt_ns) * (2.0 * math.pi * 1e-3)
    for i in range(0, n - 2):
        _check(cancel)
        h2 = _two_site_local(local[i], local[i + 1]) if local is not None else None
        two_site_step(mps, i, W, LP, RP, -0.5j * dt, chi_max, truncerr,
                      taylor_tol, taylor_order, svd_device, svd_driver,
                      svd_method, guard_stats, krylov_dim, h2)
        LP[i + 1] = update_LP(LP[i], mps.B[i], W[i])
        one_site_step(mps, i + 1, W, LP, RP, +0.5j * dt,
                      taylor_tol, taylor_order, krylov_dim,
                      None if local is None else local[i + 1])
    for i in range(n - 2, -1, -1):
        _check(cancel)
        alpha = -1.0j * dt if i == n - 2 else -0.5j * dt
        h2 = _two_site_local(local[i], local[i + 1]) if local is not None else None
        two_site_step(mps, i, W, LP, RP, alpha, chi_max, truncerr,
                      taylor_tol, taylor_order, svd_device, svd_driver,
                      svd_method, guard_stats, krylov_dim, h2)
        if i > 0:
            RP[i + 1] = update_RP(RP[i + 2], mps.B[i + 1], W[i + 1])
            one_site_step(mps, i, W, LP, RP, +0.5j * dt,
                          taylor_tol, taylor_order, krylov_dim,
                          None if local is None else local[i])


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
    mps = TorchMPS.product(n, psi0, device=device, dtype=tdtype)
    if order != list(range(n)):
        one = torch.ones(1, dtype=torch.float32, device=device)
        mps = TorchMPS([mps.B[a] for a in order], [one.clone() for _ in range(n + 1)],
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
