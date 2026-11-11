# -*- coding: utf-8 -*-
"""Local exponential action policy shared by the dense and CUDA TDVP kernels.

Both kernels must satisfy the **same contract**:

1. try a truncated Taylor series; stop when the last term is <= ``tol * ||theta||``;
2. if that does not happen within ``TAYLOR_MAX_ORDER`` terms, fall back to a
   full-reorthogonalised Lanczos expm with ``krylov_dim`` steps.

Only the linear algebra is per-backend (numpy / torch); the decision and its
constants live here.  The historical CUDA kernel used a *predicted* order and
returned the truncated sum unconditionally -- at ``|alpha|*||H||`` ~ 10 the tail
is ~1e4, so it silently exploded (norm ratio 263x measured).
"""

__all__ = ['TAYLOR_MAX_ORDER', 'taylor_expm', 'lanczos_expm', 'local_expm']

#: Maximum Taylor terms before falling back to Lanczos.
TAYLOR_MAX_ORDER = 24


def taylor_expm(matvec, theta, alpha, tol=1e-10, max_order=TAYLOR_MAX_ORDER):
    """exp(alpha*H) theta by a truncated Taylor series.

    Returns ``(out, order)`` when the last term is below ``tol * ||theta||``,
    otherwise ``(None, max_order)`` -- the caller must fall back to Lanczos.
    """
    import numpy as np
    norm0 = float(np.linalg.norm(theta))
    if norm0 == 0.0:
        return theta.copy(), 0
    out = theta.copy()
    term = theta.copy()
    for k in range(1, int(max_order) + 1):
        term = matvec(term) * (alpha / k)
        out = out + term
        if float(np.linalg.norm(term)) <= tol * norm0:
            return out, k
    return None, int(max_order)


def lanczos_expm(matvec, theta, alpha, krylov_dim=20, tol=1e-10):
    """exp(alpha*H) theta for Hermitian H, full reorthogonalisation."""
    import numpy as np
    norm0 = float(np.linalg.norm(theta))
    if norm0 == 0.0:
        return theta.copy()
    v = theta.reshape(-1) / norm0
    V = [v]
    alphas, betas = [], []
    for _ in range(int(krylov_dim)):
        w = matvec(V[-1].reshape(theta.shape)).reshape(-1)
        a = float(np.real(np.vdot(V[-1], w)))
        w = w - a * V[-1]
        if betas:
            w = w - betas[-1] * V[-2]
        for u in V:
            w = w - np.vdot(u, w) * u
        b = float(np.linalg.norm(w))
        alphas.append(a)
        if b < tol:
            break
        betas.append(b)
        V.append(w / b)
    m = len(alphas)
    if m == 0:
        return theta.copy()
    T = np.diag(alphas)
    if m > 1:
        T += np.diag(betas[:m - 1], 1) + np.diag(betas[:m - 1], -1)
    evals, evecs = np.linalg.eigh(T)
    coeff = evecs @ (np.exp(alpha * evals) * evecs[0, :])
    out = np.zeros_like(V[0])
    for j in range(m):
        out += coeff[j] * V[j]
    return (out * norm0).reshape(theta.shape)


def local_expm(matvec, theta, alpha, krylov_dim=20, tol=1e-10,
               method='auto', taylor_max_order=TAYLOR_MAX_ORDER):
    """Apply exp(alpha*H): Taylor when it converges, else Lanczos."""
    if method in ('taylor', 'auto'):
        out, order = taylor_expm(matvec, theta, alpha, tol, taylor_max_order)
        if out is not None:
            return out
        if method == 'taylor':
            raise RuntimeError('Taylor series did not converge; increase max_order')
    return lanczos_expm(matvec, theta, alpha, krylov_dim, tol)