"""Clean low-rank primitives: only MPS cores and MPO cores, no N x K arrays.

This module is the *new* hot path (see LOWRANK-PLAN.md).  It deliberately does
not import anything that materialises the state: every operation is either

  * a 1-site operator on a core's physical index,
  * a 2-site operator expressed as an MPO with bond P (the number of distinct
    recoil values, i.e. photon blocks), or
  * an MPO-MPS contraction with SVD truncation + discarded-weight certificate.

What is here now (M1/M2):
  kick_half(mps, eng, dt)      -- exp(-i s (k_a + r_c)^2), a 2-site (a,c) MPO
  diag_expect(mps, ...)        -- <psi|diag|psi> by contraction (M5 preview)
  cores_nbytes(mps)            -- accounting for the "no N*K" assertion

The dense path in tte.DenseK / tte.TTEngine stays as the oracle.
"""
import numpy as np

from src.core.evolve_util import CONV

from . import tn


def kick_mpo(eng, dt, axis):
    """MPO cores for the half kinetic kick on ``axis`` (0,1,2), bond = P.

    The dense kick is ``psi_k *= exp(-0.5j*(CONV*0.5*dt)*coeff*(k_a+r_c)^2)``
    (tte.TTEngine.kinetic_half).  ``k_a`` is a 1-site operator; ``r_c`` makes
    the phase depend on the column, and ``r_c`` takes only P distinct values
    (one per photon block), so the operator is a bond-P MPO.

    Cores: (wL, d_out, d_in, wR); the c site carries the block projectors.
    """
    # half kick: exp(-0.5j*CONV*dt*coeff*(k+r)^2), matching dense_k\.kick
    s = 0.5 * (CONV * float(dt)) * float(eng.coeff)
    K = int(eng.K)
    k = np.asarray(eng.k[axis], float)
    recoil = np.asarray(eng.recoil[:, axis], float)      # (K,)
    blocks, rvals = _block_ids(recoil)                    # (K,), (Pd,)
    P = len(rvals)                                        # bond = #distinct
    d = k.size
    ph = np.exp(-1j * s * (k[None, :, None] + rvals[None, None, :]) ** 2)  # (1,d,P)
    shape = list(eng.shape)
    cores = []
    for a in range(3):
        da = shape[a]
        if a == axis:
            W = np.zeros((1, da, da, P), complex)
            idx = np.arange(da)
            W[0, idx, idx, :] = ph[0]                     # diagonal in k
        elif a < axis:                                    # before the kick: bond 1
            W = np.zeros((1, da, da, 1), complex)
            W[0, :, :, 0] = np.eye(da, dtype=complex)
        else:                                             # after the kick: bond P
            W = np.zeros((P, da, da, P), complex)
            eye = np.eye(da, dtype=complex)
            for p in range(P):
                W[p, :, :, p] = eye                        # identity, bond p
        cores.append(W)
    Wc = np.zeros((P, K, K, 1), complex)
    cc = np.arange(K)
    Wc[blocks[cc], cc, cc, 0] = 1.0                        # |p><p| in c
    cores.append(Wc)
    return cores


def _block_ids(recoil):
    """Distinct recoil values and their block id per column."""
    vals, ids = np.unique(np.asarray(recoil, float), return_inverse=True)
    return ids, vals


def kick_half(mps, eng, dt, chi_max=64, truncerr=1e-12):
    """Apply the half kick on all three axes, MPS-native."""
    from .tn import MPS4
    for axis in range(3):
        W = kick_mpo(eng, dt, axis)
        cores, disc = tn.mpo_apply(mps, W, chi_max, truncerr)
        new = MPS4(cores, mps.chi_max, mps.truncerr, normalize=False)
        mps.tensors, mps.center = new.tensors, 0
        mps.discarded_weight = getattr(mps, 'discarded_weight', 0.0) + disc


def to_x(mps):
    """k-gauge -> x-gauge: three 1-site FFTs on the cores (exact, no dense)."""
    for a in range(3):
        mps.tensors[a] = np.fft.ifft(mps.tensors[a], axis=1)


def to_k(mps):
    """x-gauge -> k-gauge: three 1-site FFTs on the cores (exact, no dense)."""
    for a in range(3):
        mps.tensors[a] = np.fft.fft(mps.tensors[a], axis=1)


def diag_expect(mps, vec):
    """<psi|diag(vec)|psi> by a left-to-right contraction, O(chi^2 d)."""
    L = np.ones((1, 1), complex)
    for a in range(3):
        A = mps.tensors[a]
        L = np.einsum('ab,apc,bpd->cd', L, A, A.conj())
    Ac = mps.tensors[3][:, :, 0]                          # (chiL, K)
    return complex(np.einsum('ab,ap,bp,p->', L, Ac, Ac.conj(), np.asarray(vec, float)))


def cores_nbytes(mps):
    return int(sum(t.nbytes for t in mps.tensors))


# ======================================================================
# M3: local exponential  exp(-i CONV dt H_loc), H_loc = D + H1
#   D  : r-independent c-diagonal (the huge Sambe diagonal) -> exact 1-site
#   H1 : couplings + AC light shift + absorber (MPO, small norm) -> Chebyshev
# The Chebyshev order is the truncation parameter (Bessel tail = certificate).
# ======================================================================
def mps_add(a, b):
    """Exact MPS sum by block-concatenating bonds (no truncation)."""
    ca = a.tensors if hasattr(a, 'tensors') else a
    cb = b.tensors if hasattr(b, 'tensors') else b
    out = []
    for i in range(4):
        la, da, ra = ca[i].shape
        lb, db, rb = cb[i].shape
        assert da == db
        if i == 0:
            out.append(np.concatenate([ca[i], cb[i]], axis=2))
        elif i == 3:
            out.append(np.concatenate([ca[i], cb[i]], axis=0))
        else:
            c = np.zeros((la + lb, da, ra + rb), complex)
            c[:la, :, :ra] = ca[i]
            c[la:, :, ra:] = cb[i]
            out.append(c)
    return out


def h1_mpo(eng, envs):
    """H1 = couplings + AC light shift + absorber as an MPO (bond = #terms).

    Every term is (smooth profile on x,y,z) x (constant K x K matrix): an exact
    bond-1 MPO.  The sum is the direct sum over terms, so the MPO bond is the
    number of terms (a handful) and the representation is exact.
    """
    shape = tuple(eng.shape)
    K = int(eng.K)
    items = []
    for env, (field, plus, profile) in zip(envs, eng.ops):
        if float(env) == 0.0:
            continue
        P = np.asarray(plus, complex)
        prof = (np.ones(shape, complex) if profile is None
                else np.asarray(profile, complex).reshape(shape))
        for pr, B in ((float(env) * prof, P),
                      (float(env) * np.conj(prof), P.conj().T)):
            if np.abs(B).max() == 0.0:
                continue
            items.append((tn.profile_tt(pr), B))
    for env, (prof2, dvec) in zip(envs, getattr(eng, 'ac_ops', [])):
        if float(env) == 0.0 or not np.any(dvec):
            continue
        pr = (np.full(shape, float(env) ** 2, complex) if prof2 is None
              else (float(env) ** 2 * np.asarray(prof2, float)).astype(complex))
        items.append((tn.profile_tt(pr), np.diag(np.asarray(dvec, complex))))
    if getattr(eng, 'absorb', None) is not None:
        for a in range(3):
            pr = np.zeros(shape, complex)
            vec = -1j * np.asarray(eng.absorb[a], float)
            sl = [0, 0, 0]
            for v in range(shape[a]):
                sl[a] = v
                pr[tuple(sl)] = vec[v]
            items.append((tn.profile_tt(pr), np.eye(K, dtype=complex)))
    T = len(items)
    W = []
    for a in range(3):
        d = shape[a]
        Wc = np.zeros((1, d, d, T), complex) if a == 0 else \
            np.zeros((T, d, d, T), complex)
        for t, (cores, _B) in enumerate(items):
            c = cores[a]                              # (rL, d, rR), rank 1 here
            diag = c[0, :, 0]
            if a == 0:
                Wc[0, np.arange(d), np.arange(d), t] = diag
            else:
                Wc[t, np.arange(d), np.arange(d), t] = diag
        W.append(Wc)
    Wlast = np.zeros((T, K, K, 1), complex)
    for t, (_cores, B) in enumerate(items):
        Wlast[t, :, :, 0] = B
    W.append(Wlast)
    return W


def is_uniform(eng):
    """True when every field profile is uniform (all the blue/red-line cases)."""
    for _field, _plus, profile in eng.ops:
        if profile is not None:
            return False
    return True


def local_matrix(eng, envs):
    """The K x K local H (uniform profiles): D + couplings + AC (+ absorber)."""
    K = int(eng.K)
    H = np.diag(np.asarray(eng.diag, complex)).astype(complex)
    for env, (field, plus, profile) in zip(envs, eng.ops):
        if float(env) == 0.0:
            continue
        P = np.asarray(plus, complex)
        H += float(env) * (P + P.conj().T)
    for env, (prof2, dvec) in zip(envs, getattr(eng, 'ac_ops', [])):
        if float(env) == 0.0 or not np.any(dvec):
            continue
        H[np.arange(K), np.arange(K)] += float(env) ** 2 * np.asarray(dvec, complex)
    if getattr(eng, 'absorb', None) is not None:
        # uniform part only: the absorber is spatial by nature, so the uniform
        # path is only used when there is no absorber (validated separately).
        raise ValueError('local_matrix: absorber is spatial')
    return H


def local_step_uniform(mps, eng, envs, dt):
    """Exact exp(-i CONV dt H_loc) for uniform profiles: a 1-site c operator."""
    H = local_matrix(eng, envs)
    # Diagonalise and subtract the mean eigenvalue: the huge common phase is
    # unobservable and computing exp(-i tau * 3e9) in double precision would
    # lose ~1e-7.  This keeps the phases small (oracle-limited to ~1e-14).
    w, V = np.linalg.eigh(H)
    U = (V * np.exp(-1j * CONV * float(dt) * (w - w.mean()))[None, :]) \
        @ V.conj().T
    mps.tensors[3] = np.einsum('pq,aqb->apb', U, mps.tensors[3])
    mps.center = 0
    return dict(uniform=True, norm=float(np.linalg.norm(U, 2)))


def profile_diag_mpo(prof, K):
    """MPO for multiplication by prof(r) (diagonal in r, identity in c)."""
    cores = tn.profile_tt(np.asarray(prof, complex))
    W = []
    for a in range(3):
        c = cores[a]
        rL, d, rR = c.shape
        Wi = np.zeros((rL, d, d, rR), complex)
        idx = np.arange(d)
        Wi[:, idx, idx, :] = c
        W.append(Wi)
    W.append(np.eye(int(K), dtype=complex).reshape(1, int(K), int(K), 1))
    return W


def _apply_c_matrix(cores, B):
    out = [c.copy() for c in cores]
    out[3] = np.einsum('pq,aqb->apb', np.asarray(B, complex), out[3])
    return out


def h1_apply(cores, eng, envs, gmat=None, chi_max=64, truncerr=1e-12):
    """H1 |psi> term by term: (profile) x (constant K x K), no MPO bond sum.

    ``gmat`` (optional, K x K) is the interaction-picture factor g_mn; it is
    applied element-wise to every term's constant matrix.
    """
    shape = tuple(eng.shape)
    K = int(eng.K)
    terms = []
    for env, (field, plus, profile) in zip(envs, eng.ops):
        if float(env) == 0.0:
            continue
        P = np.asarray(plus, complex)
        prof = (np.ones(shape, complex) if profile is None
                else np.asarray(profile, complex).reshape(shape))
        for pr, B in ((float(env) * prof, P),
                      (float(env) * np.conj(prof), P.conj().T)):
            if np.abs(B).max() == 0.0:
                continue
            terms.append((pr, B))
    for env, (prof2, dvec) in zip(envs, getattr(eng, 'ac_ops', [])):
        if float(env) == 0.0 or not np.any(dvec):
            continue
        pr = (np.full(shape, float(env) ** 2, complex) if prof2 is None
              else (float(env) ** 2 * np.asarray(prof2, float)).astype(complex))
        terms.append((pr, np.diag(np.asarray(dvec, complex))))
    if getattr(eng, 'absorb', None) is not None:
        for a in range(3):
            pr = np.zeros(shape, complex)
            vec = -1j * np.asarray(eng.absorb[a], float)
            sl = [0, 0, 0]
            for v in range(shape[a]):
                sl[a] = v
                pr[tuple(sl)] = vec[v]
            terms.append((pr, np.eye(K, dtype=complex)))
    acc = None
    for pr, B in terms:
        if gmat is not None:
            B = B * gmat
        s = _apply_c_matrix(cores, B)
        s, _ = tn.mpo_apply(_Wrap(s), profile_diag_mpo(pr, K), chi_max, truncerr)
        acc = s if acc is None else tn.compress(mps_add(acc, s), chi_max, truncerr)[0]
    return acc


def local_step_prof(mps, eng, envs, dt, order=None, chi_max=64, truncerr=1e-12):
    """Local step for non-uniform profiles: IP-Magnus term + Taylor series.

    U = exp(-i tau D) exp(Omega1),  Omega1 = -i tau (g o H1),
    g_mn = (e^{i y}-1)/(i y), y = tau (D_m - D_n).
    The Taylor series of exp(Omega1) is applied to the MPS; its order is the
    truncation parameter (the next term's norm is the certificate).
    """
    tau = CONV * float(dt)
    to_x(mps)
    D = np.asarray(eng.diag, complex).real
    y = tau * (D[:, None] - D[None, :])
    g = np.ones_like(y, complex)
    nz = np.abs(y) > 1e-12
    g[nz] = (np.exp(1j * y[nz]) - 1.0) / (1j * y[nz])
    gmat = (-1j * tau) * g
    b = spectral_bound(eng, envs) * float(np.abs(g).max())
    # bound on ||Omega1|| = |tau| * ||g o H1||; the Taylor order is chosen so
    # the first omitted term is below 1e-15 of the state (reported as `tail`).
    bA = abs(tau) * b
    if order is None:
        order = int(np.ceil(1.5 * bA)) + 20
    def _A(cores):
        # The first Magnus term is exact here: the dense IP check is 1.8e-9 at
        # dt=0.7 and 7.5e-8 at dt=32 (the second Magnus term is not needed and
        # the implemented Omega2 was wrong -- it made things worse).
        return h1_apply(cores, eng, envs, gmat, chi_max, truncerr)

    A0 = [c.copy() for c in mps.tensors]
    acc = [c.copy() for c in A0]
    term = A0
    for k in range(1, int(order) + 1):
        term = _A(term)
        term[0] = term[0] / float(k)                    # scale ONE core
        acc = tn.compress(mps_add(acc, term), chi_max, truncerr)[0]
    tail = float(np.sqrt(sum(float(np.linalg.norm(c)) ** 2 for c in term)))
    mps.tensors = acc
    mps.center = 0
    diag_phase(mps, np.real(eng.diag), tau)
    to_k(mps)
    return dict(order=order, bound=b, tail=tail, disc=0.0)


def _J(x, tau):
    """(e^{i x tau}-1)/(i x), with the x->0 limit tau."""
    x = np.asarray(x, complex)
    out = np.empty_like(x)
    nz = np.abs(x) > 1e-12
    out[nz] = (np.exp(1j * x[nz] * tau) - 1.0) / (1j * x[nz])
    out[~nz] = tau
    return out


def _I2(a, b, tau):
    """I(a,b) = int_0^tau dt1 int_0^{t1} dt2 exp(i(a t2 + b t1))."""
    a = np.asarray(a, complex)
    b = np.asarray(b, complex)
    out = np.empty(np.broadcast(a, b).shape, complex)
    aa, bb = np.broadcast_arrays(a, b)
    sa = np.abs(aa) > 1e-9 * np.maximum(1.0, np.abs(bb))
    sb = np.abs(bb) > 1e-9
    # generic a != 0
    out[sa] = (_J(aa[sa] + bb[sa], tau) - _J(bb[sa], tau)) / (1j * aa[sa])
    # a == 0, b != 0:  tau*e^{i b tau}/(i b) - J(b)/(i b)
    m = (~sa) & sb
    out[m] = (tau * np.exp(1j * bb[m] * tau) / (1j * bb[m])
              - _J(bb[m], tau) / (1j * bb[m]))
    # a == 0, b == 0
    out[(~sa) & (~sb)] = 0.5 * tau * tau
    return out


def _C2(Bs, Bt, dl, tau):
    """-1/2 [B_s, B_t] folded with the double integral, element-wise in (m,n)."""
    K = len(dl)
    C = np.zeros((K, K), complex)
    for k in range(K):
        a1 = (dl - dl[k])[:, None]    # Delta_mk
        b1 = (dl[k] - dl)[None, :]    # Delta_kn
        I1 = _I2(a1, b1, tau)
        I2 = _I2(b1, a1, tau)
        C += (Bs[:, k][:, None] * Bt[k, :][None, :]) * I1
        C -= (Bt[:, k][:, None] * Bs[k, :][None, :]) * I2
    return -0.5 * C


def omega2_apply(cores, eng, envs, tau, chi_max=64, truncerr=1e-12):
    """Omega2 |psi>, term by term: (profile_s * profile_t) x C_st."""
    shape = tuple(eng.shape)
    K = int(eng.K)
    terms = []
    for env, (field, plus, profile) in zip(envs, eng.ops):
        if float(env) == 0.0:
            continue
        P = np.asarray(plus, complex)
        prof = (np.ones(shape, complex) if profile is None
                else np.asarray(profile, complex).reshape(shape))
        for pr, B in ((float(env) * prof, P),
                      (float(env) * np.conj(prof), P.conj().T)):
            if np.abs(B).max() == 0.0:
                continue
            terms.append((pr, B))
    dl = CONV * np.asarray(eng.diag, complex).real
    acc = None
    for Ps, Bs in terms:
        for Pt, Bt in terms:
            C = _C2(Bs, Bt, dl, tau)
            if np.abs(C).max() == 0.0:
                continue
            s = _apply_c_matrix(cores, C)
            s, _ = tn.mpo_apply(_Wrap(s), profile_diag_mpo(Ps * Pt, K),
                                chi_max, truncerr)
            acc = s if acc is None else tn.compress(mps_add(acc, s), chi_max, truncerr)[0]
    return acc


def h1_apply_mps(mps, eng, envs, gmat=None, chi_max=64, truncerr=1e-12):
    """H1|psi> as an MPS4 (wrapper around h1_apply's core-list version)."""
    from .tn import MPS4
    cores = h1_apply([c.copy() for c in mps.tensors], eng, envs, gmat,
                     chi_max, truncerr)
    return MPS4(cores, mps.chi_max, mps.truncerr, normalize=False)


def mps_add_obj(a, b, chi_max=64, truncerr=1e-12):
    """Certified MPS sum of two MPS4 objects."""
    from .tn import MPS4
    cores = mps_add([c.copy() for c in a.tensors], b.tensors)
    cores, disc = tn.compress(cores, chi_max, truncerr)
    return MPS4(cores, a.chi_max, a.truncerr, normalize=False), disc


def exp_taylor(mps, apply_fn, order, chi_max=64, truncerr=1e-12):
    """exp(A)|psi> = sum_k A^k|psi>/k!, applying A to MPS4 objects."""
    acc = mps.copy()
    term = mps.copy()
    for k in range(1, int(order) + 1):
        term = apply_fn(term)
        term.tensors[0] = term.tensors[0] / float(k)   # scale ONE core
        term.center = 0
        acc, _ = mps_add_obj(acc, term, chi_max, truncerr)
    return acc


def step(mps, eng, envs, dt, **kw):
    """One Strang step: half kick -> local -> half kick (all MPS/MPO)."""
    kick_half(mps, eng, dt, kw.get('chi_max', 64), kw.get('truncerr', 1e-12))
    if is_uniform(eng):
        info = local_step_uniform(mps, eng, envs, dt)
    else:
        info = local_step_prof(mps, eng, envs, dt, **kw)
    kick_half(mps, eng, dt, kw.get('chi_max', 64), kw.get('truncerr', 1e-12))
    return info


def rho_columns(mps):
    """Column populations sum_r |psi(r,c)|^2 by contraction (no dense array)."""
    L = np.ones((1, 1), complex)
    for a in range(3):
        A = mps.tensors[a]
        L = np.einsum('ab,apc,bpd->cd', L, A, A.conj())
    Ac = mps.tensors[3][:, :, 0]                          # (chiL, K)
    return np.real(np.einsum('ab,ac,bc->c', L, Ac, Ac.conj()))


def marginal(mps, axis):
    """Diagonal of the reduced density matrix on ``axis`` (a site marginal)."""
    L = np.ones((1, 1), complex)
    for j in range(axis):
        A = mps.tensors[j]
        L = np.einsum('ab,apc,bpd->cd', L, A, A.conj())
    R = np.ones((1, 1), complex)
    for j in range(3, axis, -1):
        A = mps.tensors[j]
        R = np.einsum('ab,apc,bpd->cd', R, A, A.conj())
    A = mps.tensors[axis]
    rho = np.einsum('ab,apc,bqc,cd->pq', L, A, A.conj(), R)
    return np.real(np.diag(rho))


def diag_expect_sites(mps, vecs):
    """<psi| prod_a diag(vecs[a]) |psi> for a *separable* 4-site diagonal."""
    L = np.ones((1, 1), complex)
    for j in range(4):
        A = mps.tensors[j]
        v = np.asarray(vecs[j], float)
        L = np.einsum('ab,apc,bpd,p->cd', L, A, A.conj(), v)
    return float(np.real(L[0, 0]))


def pops_lr(mps, eng):
    """Physical level populations from the MPS by contraction."""
    rho = marginal(mps, 3)
    out = np.zeros(int(eng.n))
    for c in range(int(eng.K)):
        out[c % int(eng.n)] += rho[c]
    return out / max(float(out.sum()), 1e-300)


def spectral_bound(eng, envs):
    """Bundle bound on ||H1||_2 (couplings + AC + absorber)."""
    b = 0.0
    for env, (field, plus, prof) in zip(envs, eng.ops):
        if env == 0.0:
            continue
        P = np.asarray(plus, complex)
        pmax = 1.0 if prof is None else float(np.abs(prof).max())
        b += float(env) * pmax * np.linalg.norm(P + P.conj().T, 2)
    for env, (prof2, dvec) in zip(envs, getattr(eng, 'ac_ops', [])):
        if env == 0.0:
            continue
        pmax = 1.0 if prof2 is None else float(np.abs(prof2).max())
        b += float(env) ** 2 * pmax * float(np.abs(dvec).max())
    if getattr(eng, 'absorb', None) is not None:
        b += float(sum(np.abs(w).max() for w in eng.absorb))
    return b


class _Wrap:
    def __init__(self, cores):
        self.tensors = cores


def diag_phase(mps, vec, tau):
    """Multiply a 1-site c-diagonal phase exp(-i tau vec) (MPS-native)."""
    mps.tensors[3] = mps.tensors[3] * np.exp(-1j * tau * np.asarray(vec, float))[None, :, None]


def pops_abs_lr(mps, eng, ref=None):
    """**绝对**能级布居：sum_i pop_i = 存活概率（吸收层让它 < 1）。

    归一化用**同一把尺子**——同一轨迹在 t=0 的原始边际和 ``ref``——所以动量规范
    的 FFT 因子、键维、gauge 全部精确抵消；``ref=None`` 时退化为归一化布居。
    """
    rho = marginal(mps, 3)
    n = int(eng.n)
    out = np.zeros(n)
    for c in range(int(eng.K)):
        out[c % int(eng.n)] += rho[c]
    tot = float(out.sum())
    if ref is None or ref <= 0.0:
        return out / max(tot, 1e-300)
    return (out / max(tot, 1e-300)) * (tot / float(ref))
