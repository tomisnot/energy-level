"""Fast evolution path.

Two structural facts make the step cheap:

1. When every field profile is uniform (the red line: the 420/1013 STIRAP and
   DEX beams are ``space.kind="uniform"``), the local Hamiltonian is the SAME at
   every grid point, so its exponential is a single K x K unitary acting on the
   c-site -- one eigh per step, independent of N.  The old ``h1_apply`` Taylor
   path is only needed when the profiles are spatially varying.

2. The absorbing layer is SEPARABLE (three 1-D rates), so exp(-W(r) dt) is a
   product of three 1-site diagonal factors -- exact, bond-preserving, no SVD.
   This is also how the dense oracle applies it.

No compression happens anywhere in this path.
"""
import numpy as np

from src.core.evolve_util import CONV

from . import lr
from . import tn


def local_matrix(eng, envs):
    """The uniform K x K local H (diagonal + couplings + AC), absorber excluded."""
    K = int(eng.K)
    H = np.diag(np.asarray(eng.diag, complex)).astype(complex)
    for env, (field, plus, profile) in zip(envs, eng.ops):
        if float(env) == 0.0:
            continue
        # 裁零(subspace=exact)后 plus 可能是 scipy sparse；稠密化后再用。
        P = np.asarray(plus.toarray() if hasattr(plus, "toarray")
                       else plus, complex)
        H += float(env) * (P + P.conj().T)
    for env, (prof2, dvec) in zip(envs, getattr(eng, 'ac_ops', [])):
        if float(env) == 0.0 or not np.any(dvec):
            continue
        H[np.arange(K), np.arange(K)] += float(env) ** 2 * np.asarray(dvec, complex)
    return H


def local_step_fast(mps, eng, envs, dt, mean_shift=True, krylov=False,
                    order=None):
    """Exact local step, two equivalent backends.

    krylov=False: one K x K eigh (O(K^3)) -- exact, the oracle.
    krylov=True : interaction-picture Magnus + Taylor on the c-core:
                    exp(-i tau (D + H1)) = exp(-i tau D) exp(Omega1),
                    Omega1 = -i tau (g o H1), g_mn = (e^{iy}-1)/(iy),
                    y = tau (D_m - D_n),
                  with the Taylor applied to the (chi x K) c-core, cost
                  n_order * chi * K^2 -- O(K^2), independent of K^3.
    MEASURED LIMIT of krylov=True: the first Magnus term is O(tau^2); on the
    red-line plateau (tau*|H1| ~ 2 at dt=4 ns) the state error is ~1e-2, at
    dt=32 ns ~2e0.  Use it only when tau*|H1| <~ 0.5.  Default is the eigh.
    """
    if not lr.is_uniform(eng):
        raise ValueError('local_step_fast needs uniform profiles; use lr.local_step_prof')
    K = int(eng.K)
    H = local_matrix(eng, envs)
    tau = CONV * float(dt)
    if not krylov:
        w, V = np.linalg.eigh(H)
        shift = w.mean() if mean_shift else 0.0
        U = (V * np.exp(-1j * tau * (w - shift))[None, :]) @ V.conj().T
        mps.tensors[3] = np.einsum('pq,aqb->apb', U, mps.tensors[3])
        info = dict(uniform=True, krylov=False, order=0, tail=0.0, disc=0.0)
    else:
        D = np.asarray(eng.diag, complex).real
        H1 = H - np.diag(np.asarray(eng.diag, complex))
        y = tau * (D[:, None] - D[None, :])
        g = np.ones_like(y, complex)
        nz = np.abs(y) > 1e-12
        g[nz] = (np.exp(1j * y[nz]) - 1.0) / (1j * y[nz])
        Om = (-1j * tau) * (g * H1)
        b = float(np.linalg.norm(Om, 2))
        if order is None:
            order = int(np.ceil(1.5 * b)) + 20
        X = mps.tensors[3][:, :, 0]                    # (chi, K)
        acc = X.copy()
        term = X.copy()
        for k in range(1, int(order) + 1):
            term = (term @ Om.T) / float(k)
            acc = acc + term
        tail = float(np.linalg.norm(term) / max(np.linalg.norm(acc), 1e-300))
        shift = D.mean() if mean_shift else 0.0
        acc = acc * np.exp(-1j * tau * (D - shift))[None, :]
        mps.tensors[3] = acc[:, :, None]
        info = dict(uniform=True, krylov=True, order=int(order), bound=b,
                    tail=tail, disc=0.0)
    if getattr(eng, 'absorb', None) is not None:
        # position-space potential: the cores are in the k-gauge here
        lr.to_x(mps)
        for a in range(3):
            ph = np.exp(-np.asarray(eng.absorb[a], float) * float(dt))
            mps.tensors[a] = mps.tensors[a] * ph[None, :, None]
        lr.to_k(mps)
        info['absorb'] = True
    mps.center = 0
    return info


def step_fast(mps, eng, envs, dt, chi_max=64, truncerr=1e-12):
    """One Strang step on the fast path (kick | exact local | kick)."""
    lr.kick_half(mps, eng, dt, chi_max, truncerr)
    if lr.is_uniform(eng):
        info = local_step_fast(mps, eng, envs, dt, krylov=False)
    elif not any(float(e) != 0.0 for e in envs):
        # **所有场包络为零**：局域 H 只剩对角元（+吸收层），用精确的 1-site 相位。
        # 蓝线的阱在 t>=0 是关的，但它的空间剖面会静态地把引擎判成"非均匀"；
        # 按当步包络判断，避免自由飞行阶段掉进昂贵的 profile 路径。
        lr.diag_phase(mps, np.real(np.asarray(eng.diag)), CONV * float(dt))
        if getattr(eng, 'absorb', None) is not None:
            lr.to_x(mps)
            for a in range(3):
                ph = np.exp(-np.asarray(eng.absorb[a], float) * float(dt))
                mps.tensors[a] = mps.tensors[a] * ph[None, :, None]
            lr.to_k(mps)
        mps.center = 0
        info = dict(uniform=False, diag_only=True, tail=0.0, disc=0.0)
    else:
        info = lr.local_step_prof(mps, eng, envs, dt,
                                  chi_max=chi_max, truncerr=truncerr)
    lr.kick_half(mps, eng, dt, chi_max, truncerr)
    return info


# ----------------------------------------------------------------------
# Rank-compressed kick: exp(-i s (k + r_c)^2) as a low-rank (d x K) operator
# ----------------------------------------------------------------------
_KICK_CACHE = {}


def _block_ids(vals):
    uniq = np.unique(np.round(np.asarray(vals, float), 10))
    ids = np.searchsorted(uniq, np.round(np.asarray(vals, float), 10))
    return ids, uniq


def kick_mpo_ranked(eng, dt, axis, tol=1e-12):
    """Kick MPO with the *minimal* bond: the SVD rank of the (d x K) phase.

    ``exp(-i s (k+r_c)^2)`` as a matrix over (k, c) has rank <= min(d, K); for
    the red line the phase 2 s k r_c is ~1e-3 rad, so the rank collapses to 2-3.
    Returns (cores, discarded_fraction).
    """
    key = (id(eng), float(dt), int(axis), float(tol))
    if key in _KICK_CACHE:
        return _KICK_CACHE[key]
    s = 0.5 * (CONV * 0.5 * float(dt)) * float(eng.coeff)
    K = int(eng.K)
    k = np.asarray(eng.k[axis], float)
    blocks, rvals = _block_ids(np.asarray(eng.recoil[:, axis], float))
    P = len(rvals)
    ph = np.exp(-1j * s * (k[None, :, None] + rvals[None, None, :]) ** 2)
    A = ph[0]                                          # (d, P)
    u, sv, vh = np.linalg.svd(A, full_matrices=False)
    w = sv ** 2
    tail = np.concatenate((np.cumsum(w[::-1])[::-1][1:], np.zeros(1)))
    J = int(np.sum(tail > (tol ** 2) * w.sum())) + 1
    J = max(J, 1)
    disc = float(tail[J - 1] / max(w.sum(), 1e-300))
    shape = list(eng.shape)
    cores = []
    for a in range(3):
        da = shape[a]
        if a == axis:
            W = np.zeros((1, da, da, J), complex)
            idx = np.arange(da)
            W[0, idx, idx, :] = u[:, :J] * sv[None, :J]
        elif a < axis:
            W = np.zeros((1, da, da, 1), complex)
            W[0, :, :, 0] = np.eye(da, dtype=complex)
        else:
            W = np.zeros((J, da, da, J), complex)
            eye = np.eye(da, dtype=complex)
            for j in range(J):
                W[j, :, :, j] = eye
        cores.append(W)
    Wc = np.zeros((J, K, K, 1), complex)
    cc = np.arange(K)
    bfac = vh[:J].T[blocks]                            # (K, J)
    for j in range(J):
        Wc[j, cc, cc, 0] = bfac[:, j]
    cores.append(Wc)
    out = (cores, disc)
    _KICK_CACHE[key] = out
    return out


def kick_half_ranked(mps, eng, dt, chi_max=64, truncerr=1e-12, tol=1e-12):
    from .tn import MPS4
    disc = 0.0
    for axis in range(3):
        W, d = kick_mpo_ranked(eng, dt, axis, tol)
        cores, ds = tn.mpo_apply(mps, W, chi_max, truncerr)
        new = MPS4(cores, mps.chi_max, mps.truncerr, normalize=False)
        mps.tensors, mps.center = new.tensors, 0
        disc += d + ds
    mps.discarded_weight = getattr(mps, "discarded_weight", 0.0) + disc
    return disc


def step_fast_ranked(mps, eng, envs, dt, chi_max=64, truncerr=1e-12, tol=1e-12):
    kick_half_ranked(mps, eng, dt, chi_max, truncerr, tol)
    if lr.is_uniform(eng):
        info = local_step_fast(mps, eng, envs, dt)
    else:
        info = lr.local_step_prof(mps, eng, envs, dt, chi_max=chi_max,
                                  truncerr=truncerr)
    kick_half_ranked(mps, eng, dt, chi_max, truncerr, tol)
    return info


def _ip_matrix(H1, D, tau, c):
    """H1 in the D-interaction picture at time tau*c:  A[m,n] = e^{i y (Dm-Dn)} H1."""
    y = tau * c * (D[:, None] - D[None, :])
    return np.exp(1j * y) * H1


def _expm_apply(Om, X, order=None, tol=1e-15):
    """exp(Om) X by a Taylor series on the (chi x K) c-core, with a certificate."""
    b = float(np.linalg.norm(Om, 2))
    if order is None:
        order = int(np.ceil(1.5 * b)) + 20
    acc = X.copy()
    term = X.copy()
    for k in range(1, int(order) + 1):
        term = (term @ Om.T) / float(k)
        acc = acc + term
    tail = float(np.linalg.norm(term) / max(np.linalg.norm(acc), 1e-300))
    return acc, int(order), b, tail


def local_step_cfm4(mps, eng, envs, dt, mean_shift=True):
    """4th-order commutator-free Magnus local step (2 exponential applications).

    U = e^{-i tau D} exp(-i tau (a1 A1 + a2 A2)) exp(-i tau (a2 A1 + a1 A2))
    with A_j = H1 in the D-interaction picture at the two Gauss-Legendre nodes.
    Cost: 2 * n_order * chi * K^2 (no K^3).
    """
    if not lr.is_uniform(eng):
        raise ValueError('local_step_cfm4 needs uniform profiles')
    H = local_matrix(eng, envs)
    D = np.asarray(eng.diag, complex).real
    H1 = H - np.diag(np.asarray(eng.diag, complex))
    tau = CONV * float(dt)
    sq3 = np.sqrt(3.0)
    a1, a2 = (3.0 - 2.0 * sq3) / 12.0, (3.0 + 2.0 * sq3) / 12.0
    c1, c2 = 0.5 - sq3 / 6.0, 0.5 + sq3 / 6.0
    A1 = _ip_matrix(H1, D, tau, c1)
    A2 = _ip_matrix(H1, D, tau, c2)
    O1 = (-1j * tau) * (a1 * A1 + a2 * A2)
    O2 = (-1j * tau) * (a2 * A1 + a1 * A2)
    X = mps.tensors[3][:, :, 0]
    X, n1, b1, t1 = _expm_apply(O1, X)
    X, n2, b2, t2 = _expm_apply(O2, X)
    shift = D.mean() if mean_shift else 0.0
    X = X * np.exp(-1j * tau * (D - shift))[None, :]
    mps.tensors[3] = X[:, :, None]
    if getattr(eng, 'absorb', None) is not None:
        for a in range(3):
            ph = np.exp(-np.asarray(eng.absorb[a], float) * float(dt))
            mps.tensors[a] = mps.tensors[a] * ph[None, :, None]
    mps.center = 0
    return dict(uniform=True, cfm4=True, orders=[n1, n2], bounds=[b1, b2],
                tails=[t1, t2], disc=0.0)
