# -*- coding: utf-8 -*-
"""Dense CPU two-site TDVP backend (finite open chain; no charge).

Product backend for ``manybody.solver='tdvp-dense'``.  It uses plain numpy
tensors (no TeNPy ``np_conserved`` objects) and the same Hamiltonian convention
as ``src/core/manybody/assemble.py``.  The sweep semantics match TeNPy's
``TwoSiteTDVPEngine``; ``scripts/tdvp_fast/`` keeps the benchmark driver and the
experimental CUDA port.  Cross-backend checks live in
``checks/manybody_tdvp_dense_selfcheck.py``.  The product wrapper supports
piecewise-constant drive segments, arbitrary Pauli strings and native dense-MPS
return_state; the pure
``evolve_dense`` helper below is the static research path.

Conventions
-----------
* local basis ``(|g>, |r>) = (0, 1)``; site 0 is MSB for full-space vectors,
  while MPS sites are stored in the explicit ``order`` (identity here).
* MPO tensor at site i: ``W[i][wL, wR, s_out, s_in]``.
* MPS tensor at site i: ``B[i][l, s, r]`` with canonical form ``(fL, fR)``:
  stored ``B = S_L**fL * A * S_R**fR``, matching TeNPy's form algebra.
"""
import os
import time
from contextlib import nullcontext

import numpy as np

from .local_expm import local_expm, taylor_expm, lanczos_expm  # noqa: F401

I2 = np.eye(2, dtype=complex)
NMAT = np.diag([0.0, 1.0]).astype(complex)
PMAT = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=complex)   # |r><g|
MMAT = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex)   # |g><r|
SXMAT = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
OPMAP = {'I': I2, 'Nhat': NMAT, 'N': NMAT, 'P': PMAT, 'M': MMAT, 'SX': SXMAT}


def build_mpo(onsite, couplings, n):
    """Build a position-dependent dense MPO from ``terms_from_calib`` output.

    One channel per (start site, opA, opB).  Channels are sorted by start site
    so that at bond i the active set is a prefix of the channel list; the local
    MPO bond dimension is therefore ``2 + #channels started before i`` rather
    than the full ``2 + #channels`` at every site.  This is exact (no
    approximation) and roughly halves the average contraction cost for a chain
    whose interactions start at different sites.
    """
    groups = {}
    for coeff, a, opA, b, opB in couplings:
        a, b = int(a), int(b)
        if a >= b:
            raise ValueError('couplings must satisfy a < b')
        groups.setdefault((a, opA, opB), []).append((b, complex(coeff)))

    keys = sorted(groups, key=lambda k: (k[0], k[1], k[2]))
    channel_of = {key: g for g, key in enumerate(keys, start=1)}
    G = len(keys)
    start_site = {g: key[0] for key, g in channel_of.items()}

    # local bond lists: boundary states are singleton; internal bonds carry
    # S0, the channels already started, and SD (done) as the last index.
    bonds = []
    for i in range(n + 1):
        if i == 0:
            bonds.append([0])
        elif i == n:
            bonds.append([-1])          # -1 is the right-boundary done state
        else:
            active = [g for g in range(1, G + 1) if start_site[g] < i]
            bonds.append([0] + active + [-1])
    pos = [{v: j for j, v in enumerate(lst)} for lst in bonds]

    W = [np.zeros((len(bonds[i]), len(bonds[i + 1]), 2, 2), dtype=complex)
         for i in range(n)]

    # identity / done channels (S0 propagates; SD propagates after an operator)
    for i in range(n - 1):
        W[i][pos[i][0], pos[i + 1][0]] += I2
    for i in range(1, n - 1):
        W[i][pos[i][-1], pos[i + 1][-1]] += I2
    W[n - 1][pos[n - 1][-1], pos[n][-1]] += I2

    # onsite terms
    for i, (delta, om2) in enumerate(onsite):
        op = complex(delta) * NMAT + complex(om2) * PMAT + np.conj(complex(om2)) * MMAT
        if i < n - 1:
            W[i][pos[i][0], pos[i + 1][-1]] += op
        else:
            W[n - 1][pos[n - 1][0], pos[n][-1]] += op

    # start / continue / end of every two-body channel
    for key in keys:
        g = channel_of[key]
        a = key[0]
        opA = key[1]
        W[a][pos[a][0], pos[a + 1][g]] += OPMAP[opA]
    for g in range(1, G + 1):
        a = start_site[g]
        for k in range(a + 1, n - 1):
            W[k][pos[k][g], pos[k + 1][g]] += I2
    for key in keys:
        g = channel_of[key]
        opB = key[2]
        for b, coeff in groups[key]:
            if b < n - 1:
                W[b][pos[b][g], pos[b + 1][-1]] += coeff * OPMAP[opB]
            else:
                W[n - 1][pos[n - 1][g], pos[n][-1]] += coeff * OPMAP[opB]
    return W


def mpo_dense(W):
    """Contract an MPO to a dense (2^n, 2^n) matrix (tiny-N validation only)."""
    n = len(W)
    d = 2
    # einsum subscripts must be letters (n <= 20 for this tiny-N helper)
    letters = 'abcdefghijklmnopqrstuvwxyz'
    if n > 10:
        raise ValueError('mpo_dense only supports n <= 10')
    subs = []
    for i in range(n):
        subs.append(letters[i] + letters[i + 1] + letters[10 + i] + letters[20 + i])
    out = ''.join(letters[10 + i] for i in range(n)) + ''.join(letters[20 + i] for i in range(n))
    H = np.einsum(','.join(subs) + '->' + out, *W)
    return H.reshape(d ** n, d ** n)


class DenseMPS:
    """Finite open MPS with TeNPy-compatible (fL, fR) canonical forms.

    ``S`` has length n+1 (S[0] = S[n] = [1]).  ``B[i]`` has shape
    ``(chi_i, 2, chi_{i+1})`` and its stored form is ``(fL, fR)``, meaning
    ``B = S_i**fL * A_i * S_{i+1}**fR``.
    """

    def __init__(self, B, S, form):
        self.B = list(B)
        self.S = list(S)
        self.form = list(form)
        self.norm = 1.0

    @classmethod
    def product(cls, n, spec=None, dtype=complex):
        """``spec``: None/string/sequence of local 2-vectors."""
        if spec is None:
            vecs = [np.array([1.0, 0.0], dtype=dtype) for _ in range(n)]
        elif isinstance(spec, str):
            s = spec.replace('|', '').replace('>', '').replace(' ', '')
            if len(s) != n or any(c not in 'gr' for c in s):
                raise ValueError('product state string must have length n over g/r')
            vecs = [np.array([1.0, 0.0], dtype=dtype) if c == 'g'
                    else np.array([0.0, 1.0], dtype=dtype) for c in s]
        else:
            vecs = [np.asarray(v, dtype=dtype).reshape(2) for v in spec]
            if len(vecs) != n:
                raise ValueError('product state needs n local vectors')
        B = [v.reshape(1, 2, 1) for v in vecs]
        S = [np.array([1.0], dtype=float)] + [np.array([1.0], dtype=float) for _ in range(n)]
        return cls(B, S, [(0.0, 1.0)] * n)

    @classmethod
    def from_tensors(cls, B, *, chi_max=None, truncerr=0.0):
        """任意开链张量 -> canonical DenseMPS；返回 (mps, 截断误差)。

        规范化只走 ``state.canonicalize_tensors``（与 TeNPy 路径同一份实现），
        存储形式为 TeNPy A-form（左正则张量 = S_i Γ_i），与 ``make_dense_state``
        的约定一致。
        """
        from .state import canonicalize_tensors
        tensors, S, trunc = canonicalize_tensors(B, chi_max=chi_max,
                                                  truncerr=truncerr)
        mps = cls(tensors, S, [(1.0, 0.0)] * len(tensors))
        mps.norm = 1.0
        return mps, float(trunc)

    _FORMS = {'A': (1.0, 0.0), 'B': (0.0, 1.0), 'Th': (1.0, 1.0),
              'G': (0.0, 0.0), 'C': (0.5, 0.5)}

    def get_B(self, i, form=None):
        fL, fR = self.form[i]
        if isinstance(form, str):
            form = self._FORMS[form]
        nfL, nfR = (fL, fR) if form is None else form
        if nfL is None:
            nfL = fL
        if nfR is None:
            nfR = fR
        B = self.B[i]
        if nfL != fL:
            B = B * (self.S[i] ** (nfL - fL))[:, None, None]
        if nfR != fR:
            B = B * (self.S[i + 1] ** (nfR - fR))[None, None, :]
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
            theta = np.tensordot(theta, Bk, axes=([2], [0]))
        return theta

    def to_dense(self):
        """Materialize the full state vector (tiny-N validation only).

        Uses the same mixed-canonical theta as ``mps_state_to_vector``; the
        old per-site (1,1) contraction multiplied every bond by its Schmidt
        values, so entangled states came out scaled by prod(S).
        """
        vec = np.array([1.0 + 0.0j])
        for i in range(len(self.B)):
            B = np.asarray(self.get_B(i, 'A'), complex)
            vec = np.tensordot(vec, B, axes=([-1], [0]))
            vec = vec.reshape(-1, B.shape[2])
        return vec.reshape(-1)

def update_LP(LP, B, W):
    """LP[i] (chiL, D_i, chiL) + B (chiL, d, chiR) + W -> LP[i+1] (chiR, D_{i+1}, chiR).

    Explicit pairwise contractions are much faster than a four-operand einsum:
    the latter lets numpy build an unnecessarily large intermediate.
    """
    # T1[a,k,s,b] = sum_l LP[l,a,k] B[l,s,b]^*
    T1 = np.tensordot(LP, B.conj(), axes=([0], [0]))          # (a,k,s,b)
    # T2[x,k,t,b] = sum_{a,s} W[a,x,s,t] T1[a,k,s,b]
    T2 = np.tensordot(W, T1, axes=([0, 2], [0, 2]))            # (x,t,k,b)
    T2 = T2.transpose(0, 2, 1, 3)                              # (x,k,t,b)
    # out[b,x,d] = sum_{k,t} T2[x,k,t,b] B[k,t,d]
    out = np.tensordot(T2, B, axes=([1, 2], [0, 1]))           # (x,b,d)
    return out.transpose(1, 0, 2)


def update_RP(RP, B, W):
    """RP[i] (chiL, D_i, chiL) + B (chiL, d, chiR) + W -> RP[i-1] (chiL, D_{i-1}, chiL)."""
    # T1[x,d,l,s] = sum_b RP[b,x,d] B[l,s,b]^*
    T1 = np.tensordot(RP, B.conj(), axes=([0], [2]))           # (x,d,l,s)
    T1 = T1.transpose(0, 1, 2, 3)
    # T2[a,d,l,t] = sum_{x,s} W[a,x,s,t] T1[x,d,l,s]
    T2 = np.tensordot(W, T1, axes=([1, 2], [0, 3]))            # (a,t,d,l)
    T2 = T2.transpose(0, 2, 3, 1)                              # (a,d,l,t)
    # out[l,a,k] = sum_{d,t} T2[a,d,l,t] B[k,t,d]
    out = np.tensordot(T2, B, axes=([1, 3], [2, 1]))           # (a,l,k)
    return out.transpose(1, 0, 2)


def init_env(mps, W):
    n = len(mps.B)
    LP = [None] * (n + 1)
    RP = [None] * (n + 1)
    LP[0] = np.ones((1, W[0].shape[0], 1), dtype=complex)
    RP[n] = np.ones((1, W[n - 1].shape[1], 1), dtype=complex)
    for i in range(n):
        LP[i + 1] = update_LP(LP[i], mps.get_B(i, 'A'), W[i])
    for i in range(n - 1, -1, -1):
        RP[i] = update_RP(RP[i + 1], mps.get_B(i, 'B'), W[i])
    return LP, RP


def two_site_step(mps, i, W, LP, RP, alpha, chi_max=200, truncerr=1e-10,
                  krylov_dim=20, tol=1e-10, method='auto', local=None):
    theta = mps.get_theta(i, 2)
    ops = _two_site_ops_blas(LP[i], W[i], W[i + 1], RP[i + 2])
    theta = local_expm(lambda th: _matvec_two_blas(ops, th, local), theta,
                       alpha, krylov_dim, tol, method)
    chiL, d, d2, chiR = theta.shape
    mat = theta.reshape(chiL * d, d2 * chiR)
    U, S, Vh = np.linalg.svd(mat, full_matrices=False)
    if S.size == 0:
        raise RuntimeError('empty SVD')
    keep = int(np.sum(S > max(truncerr * S[0], 1e-15)))
    keep = max(1, min(int(chi_max), keep, S.size))
    U = U[:, :keep]
    S = S[:keep]
    Vh = Vh[:keep, :]
    sn = float(np.linalg.norm(S))
    if sn > 0:
        mps.norm *= sn
        S = S / sn
    mps.set_B(i, U.reshape(chiL, d, keep), (1.0, 0.0))
    mps.S[i + 1] = S
    mps.set_B(i + 1, Vh.reshape(keep, d2, chiR), (0.0, 1.0))
    return keep, S


def one_site_step(mps, j, W, LP, RP, alpha, krylov_dim=20, tol=1e-10,
                  method='auto', local=None):
    theta = mps.get_theta(j, 1)
    ops = _one_site_ops_blas(LP[j], W[j], RP[j + 1])
    theta = local_expm(lambda th: _matvec_one_blas(ops, th, local), theta,
                       alpha, krylov_dim, tol, method)
    mps.set_B(j, theta, (1.0, 1.0))


def _two_site_local(hi, hj):
    """Kron of two single-site 2x2 local terms (onsite/drive), index (s,t)."""
    eye = np.eye(2, dtype=complex)
    return np.kron(hi, eye) + np.kron(eye, hj)


def sweep(mps, W, LP, RP, dt_ns, chi_max=200, truncerr=1e-10,
          krylov_dim=20, tol=1e-10, method='auto', one_site=True,
          local=None, cancel=None):
    n = len(mps.B)
    dt = float(dt_ns) * (2.0 * np.pi * 1e-3)
    for i in range(0, n - 2):
        check_cancel(cancel=cancel)
        h2 = _two_site_local(local[i], local[i + 1]) if local is not None else None
        two_site_step(mps, i, W, LP, RP, -0.5j * dt, chi_max, truncerr,
                      krylov_dim, tol, method, h2)
        LP[i + 1] = update_LP(LP[i], mps.B[i], W[i])
        if one_site:
            one_site_step(mps, i + 1, W, LP, RP, +0.5j * dt,
                          krylov_dim, tol, method,
                          None if local is None else local[i + 1])
    for i in range(n - 2, -1, -1):
        check_cancel(cancel=cancel)
        alpha = -1.0j * dt if i == n - 2 else -0.5j * dt
        h2 = _two_site_local(local[i], local[i + 1]) if local is not None else None
        two_site_step(mps, i, W, LP, RP, alpha, chi_max, truncerr,
                      krylov_dim, tol, method, h2)
        if i > 0:
            RP[i + 1] = update_RP(RP[i + 2], mps.B[i + 1], W[i + 1])
            if one_site:
                one_site_step(mps, i, W, LP, RP, +0.5j * dt,
                              krylov_dim, tol, method,
                              None if local is None else local[i])


def exchange_mpo(calib, n, order=None):
    """静态交换项（I2）的 MPO：E_xy 是「不含驱动场」的 ⟨H_XY⟩。

    calib 没开 I2 时返回空耦合的 W（期望值恒 0）；调用方据此决定是否输出。
    """
    from .couplings import active_terms
    from .dmrg import terms_from_calib
    if 'I2' not in active_terms(calib):
        return None          # 没有交换项：不输出 E_xy（不填 0 冒充物理量）
    selected = dict(calib, terms=['I2'])
    _order, onsite0, couplings, _info = terms_from_calib(
        selected, np.zeros(int(n), complex), np.zeros(int(n)), np.zeros(int(n)),
        order=order)
    return build_mpo(onsite0, couplings, int(n))


def expect_mpo(mps, W):
    """<ψ|H_MPO|ψ>（归一 MPS；W 与 mps 同序）。"""
    n = len(mps.B)
    if n == 0:
        return 0.0 + 0.0j
    # 左环境 L[ket_bond, bra_bond, mpo_bond]：归一 MPS 的 bra/ket 虚拟键不同，
    # 不能用单键环境（会少乘一次基变换）。逐站点收缩是 O(N χ³ W)。
    L = np.zeros((1, 1, W[0].shape[0]), complex)
    L[0, 0, 0] = 1.0
    for i in range(n):
        B = np.asarray(mps.get_B(i, 'A'), complex)
        T = np.einsum('abu,asr->bsur', L, B)
        T = np.einsum('bsur,btq->sturq', T, B.conj())
        L = np.einsum('sturq,uvst->rqv', T, W[i])
    return complex(L[0, 0, 0])


def expectation_pops(mps, op=NMAT):
    n = len(mps.B)
    out = np.zeros(n, dtype=float)
    for i in range(n):
        th = mps.get_theta(i, 1)
        out[i] = float(np.real(np.einsum('lsr,st,ltr->', th.conj(), op, th)))
    return out


def entropy_mid(mps):
    s = np.asarray(mps.S[len(mps.B) // 2], dtype=float)
    p = s * s
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)))


def evolve_dense(calib, psi0=None, t_grid=None, Om=None, delta=None,
                 gamma=None, terms=None, chi_max=200, truncerr=1e-10,
                 max_step_ns=None, krylov_dim=20, tol=1e-10, progress=None,
                 method='auto', order=None, W=None, one_site=True):
    """Standalone static finite two-site TDVP evolution (research path)."""
    from src.core.manybody.dmrg import terms_from_calib
    from src.core.manybody.couplings import active_terms

    n = len(calib.get('atoms') or [])
    if n < 2:
        raise ValueError('dense TDVP needs n >= 2')
    t = np.asarray(t_grid, float)
    if t.ndim != 1 or t.size < 2 or np.any(np.diff(t) < 0):
        raise ValueError('t_grid must be a nondecreasing 1-D array with >=2 points')
    Om = np.zeros(n, complex) if Om is None else np.asarray(Om, complex)
    delta = np.zeros(n) if delta is None else np.asarray(delta, float)
    gamma = np.zeros(n) if gamma is None else np.asarray(gamma, float)
    if np.any(np.abs(gamma) > 0.0):
        raise ValueError('dense TDVP prototype only supports gamma=0 (Hermitian)')
    selected = dict(calib, terms=list(active_terms(calib) if terms is None else terms))
    order, onsite, couplings, info = terms_from_calib(selected, Om, delta, gamma,
                                                      order=order)
    order = list(map(int, order))
    if W is None:
        W = build_mpo(onsite, couplings, n)
    mps = DenseMPS.product(n, psi0)
    if order != list(range(n)):
        mps = DenseMPS([mps.B[a] for a in order],
                       [np.array([1.0])] + [np.array([1.0]) for _ in range(n)],
                       [(0.0, 1.0)] * n)
    LP, RP = init_env(mps, W)
    t_total = float(t[-1] - t[0])
    max_step_ns = (None if max_step_ns is None or max_step_ns <= 0
                   else float(max_step_ns))
    pops = np.zeros((len(t), n), dtype=float)
    ent = np.zeros(len(t), dtype=float)
    def _pops():
        pm = expectation_pops(mps)
        pa = np.empty(n, dtype=float)
        pa = mps_to_atom(pm, order)
        return pa

    pops[0] = _pops()
    ent[0] = entropy_mid(mps)
    for k in range(1, len(t)):
        span = float(t[k] - t[k - 1])
        nsub = 1 if max_step_ns is None else max(1, int(np.ceil(span / max_step_ns)))
        for a, b in zip(np.linspace(t[k - 1], t[k], nsub + 1)[:-1],
                        np.linspace(t[k - 1], t[k], nsub + 1)[1:]):
            sweep(mps, W, LP, RP, b - a, chi_max, truncerr, krylov_dim, tol,
                  method, one_site)
            if progress is not None:
                progress(float((k - 1 + (b - t[k - 1]) / span) / (len(t) - 1)))
        pops[k] = _pops()
        ent[k] = entropy_mid(mps)
    if progress is not None:
        progress(1.0)
    return dict(t=t, pops_atom=pops, S=ent, n=n, chi=[len(s) for s in mps.S],
                max_chi=max(len(s) for s in mps.S))


def _two_site_ops_blas(L, W_i, W_next, R):
    """Precompute BLAS-ready matrices for the two-site effective H matvec."""
    chiL = L.shape[0]
    d = W_i.shape[2]
    Dm = W_i.shape[1]
    chiR = R.shape[0]
    # LW[x,s,t,b,l] -> rows (x,s,b), cols (l,s)
    LW = np.tensordot(L, W_i, axes=([1], [0]))       # (x,l,b,s,t)
    LW = LW.transpose(0, 3, 4, 2, 1)                  # (x,s,t,b,l)
    LW2 = LW.transpose(0, 1, 3, 4, 2).reshape(chiL * d * Dm, chiL * d)
    # RW[b,y,t,s,r] -> rows (b,t,r), cols (y,t2)  [after transpose below]
    RW = np.tensordot(W_next, R, axes=([1], [1]))     # (b,t,s,y,r)
    RW = RW.transpose(0, 3, 1, 2, 4)                  # (b,y,t,s,r)
    # rows (b,s,r) [s is the input physical t of site i+1], cols (y,t2)
    RW2 = RW.transpose(0, 3, 4, 1, 2).reshape(Dm * d * chiR, chiR * d)
    return LW2, RW2, (chiL, d, chiR, Dm)


def _matvec_two_blas(ops, theta, local=None):
    LW2, RW2, (chiL, d, chiR, Dm) = ops
    th1 = theta.reshape(chiL * d, d * chiR)
    tmp1 = LW2 @ th1                                  # (chiL*d*D, d*chiR)
    tmp = tmp1.reshape(chiL, d, Dm, d, chiR)
    tmp2 = tmp.reshape(chiL * d, Dm * d * chiR)
    out = tmp2 @ RW2                                  # (chiL*d, chiR*d)
    out = out.reshape(chiL, d, chiR, d).transpose(0, 1, 3, 2)
    if local is not None:
        # 时间依赖的**单体**项不进 MPO：每步只在这里加一次（控制点再密也不重建）。
        out = out + np.einsum('ljr,ij->lir',
                              theta.reshape(chiL, d * d, chiR), local
                              ).reshape(chiL, d, d, chiR)
    return out


def _one_site_ops_blas(L, W, R):
    chiL = L.shape[0]
    d = W.shape[2]
    Dm = W.shape[1]
    chiR = R.shape[0]
    LW = np.tensordot(L, W, axes=([1], [0]))          # (x,l,b,s,t)
    LW = LW.transpose(0, 3, 4, 2, 1)                  # (x,s,t,b,l)
    LW2 = LW.transpose(0, 1, 3, 4, 2).reshape(chiL * d * Dm, chiL * d)
    # R[y,b,r] -> rows (b,r), cols y
    R2 = R.transpose(1, 2, 0).reshape(Dm * chiR, chiR)
    return LW2, R2, (chiL, d, chiR, Dm)


def _matvec_one_blas(ops, theta, local=None):
    LW2, R2, (chiL, d, chiR, Dm) = ops
    th1 = theta.reshape(chiL * d, chiR)
    tmp1 = LW2 @ th1                                  # (chiL*d*D, chiR)
    tmp = tmp1.reshape(chiL * d, Dm * chiR)
    out = tmp @ R2                                    # (chiL*d, chiR)
    out = out.reshape(chiL, d, chiR)
    if local is not None:
        out = out + np.einsum('ljr,ij->lir', theta, local)
    return out


# ---------------------------------------------------------------------------
# Product entry point
# ---------------------------------------------------------------------------
from .runtime import (CancelToken, RunCancelled, StateInvariantError,  # noqa: F401
                      check_cancel, guard_local_norms, report_progress,
                      reject_options, segment_drive, time_steps, mps_to_atom)
from .results import time_result


def make_dense_state(mps, order):
    """Serialize the live dense MPS (raw tensors/forms/S, no 2^N materialization).

    The tensors are copied **as the engine holds them**: re-canonicalising here
    would change the mixed-canonical gauge mid-run and break bit-exact
    continuation.  S entries are cropped to their bond (a rank-deficient bond
    legitimately has trailing zeros) and validated by ``_load_dense_state``.
    """
    tensors, S = [], []
    for i, B in enumerate(mps.B):
        bond = int(B.shape[2]) if i + 1 < len(mps.B) else 1
        s = np.asarray(mps.S[i + 1] if i + 1 < len(mps.S) else [1.0], float)
        if s.size > bond:
            if np.any(s[bond:] != 0):
                raise ValueError('S[%d] 比 bond %d 长且尾部非零；拒绝写出不一致的原生态'
                                 % (i + 1, bond))
            s = s[:bond]
        tensors.append(np.array(B, copy=True))
        S.append(s)
    head = np.asarray(mps.S[0] if mps.S else [1.0], float)
    out_S = [head] + S
    return dict(
        kind='mps', backend='tdvp-dense', version=1,
        order=list(map(int, order)), local_basis=['g', 'r'],
        n_atoms=len(order), norm=float(mps.norm),
        tensors=tensors, S=out_S,
        forms=[tuple(f) for f in mps.form])


def _load_dense_state(state, n, order):
    if state.get('backend') != 'tdvp-dense' or state.get('version') != 1:
        raise ValueError('tdvp-dense 原生态需要 backend=tdvp-dense, version=1')
    if state.get('local_basis') != ['g', 'r']:
        raise ValueError('tdvp-dense 原生态的局部基必须是 g/r')
    if list(map(int, state.get('order') or [])) != list(map(int, order)):
        raise ValueError('tdvp-dense 原生态的 order 必须与本次 mps_order 一致')
    tensors = [np.asarray(B, complex) for B in (state.get('tensors') or [])]
    S = [np.asarray(x, float) for x in (state.get('S') or [])]
    forms = [tuple(f) for f in (state.get('forms') or [])]
    if len(tensors) != n or len(S) != n + 1 or len(forms) != n:
        raise ValueError('tdvp-dense 原生态的张量/S/form 长度与 N 不匹配')
    for i, B in enumerate(tensors):
        if B.ndim != 3 or B.shape[1] != 2:
            raise ValueError('tdvp-dense 原生态 B[%d] 形状必须是 (chi,2,chi)' % i)
        if i == 0 and B.shape[0] != 1 or i == n - 1 and B.shape[2] != 1:
            raise ValueError('tdvp-dense 原生态必须开链（两端 bond=1）')
        if i + 1 < n and B.shape[2] != tensors[i + 1].shape[0]:
            raise ValueError('tdvp-dense 原生态相邻 bond 不连续')
    for i, s in enumerate(S):
        bond = tensors[i].shape[0] if i < n else 1
        if s.ndim != 1 or len(s) != bond:
            raise ValueError('tdvp-dense 原生态 S[%d] 长度 %d ≠ 该键 bond %d'
                             % (i, len(s), bond))
        if not np.isfinite(s).all() or np.any(s < 0.0):
            raise ValueError('tdvp-dense 原生态 S[%d] 必须是有限的非负值' % i)
    norm = float(state.get('norm', 0.0))
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError('tdvp-dense 原生态 norm 必须为有限正数')
    mps = DenseMPS(tensors, S, forms)
    mps.norm = norm
    return mps


def dense_state_from_spec(spec, n, order, *, chi_max=None, truncerr=0.0):
    """psi0 紧凑语法 -> (DenseMPS, info)。

    乘积态走原路径（bond=1、S=1、B-form，与改前逐位一致）；叠加式/全空间态矢
    走 state.mps_tensors_from_spec 的同一份编译（A-form + Schmidt 值）。
    """
    from .state import mps_tensors_from_spec, product_vectors
    compiled = (isinstance(spec, np.ndarray)
                or (isinstance(spec, (list, tuple)) and len(spec) > 1
                    and spec and spec[0] == 'sup'))
    if not compiled:
        vectors = product_vectors(spec, n)
        if vectors is None:
            raise ValueError('tdvp-dense 不支持 psi0=ground；请用 ed 或先给乘积初态')
        mps = DenseMPS([np.asarray(vectors[a], complex).reshape(1, 2, 1)
                        for a in order],
                       [np.ones(1) for _ in range(n + 1)], [(0.0, 1.0)] * n)
        mps.norm = 1.0
        return mps, dict(mode='product', n_terms=1, max_bond=1, trunc_err=0.0,
                         exact=True, order=list(map(int, order)))
    tensors, S, info = mps_tensors_from_spec(
        spec, n, order, chi_max=chi_max, truncerr=truncerr)
    mps = DenseMPS(tensors, S, [(1.0, 0.0)] * n)
    mps.norm = 1.0
    return mps, info


def _observables_local(mps, n):
    mats = dict(sx=SXMAT,
                sy=np.array([[0.0, -1.0j], [1.0j, 0.0]], complex),
                sz=np.diag([1.0, -1.0]).astype(complex),
                sp=PMAT, sm=MMAT)
    out = {k: np.zeros(n, complex) for k in mats}
    phase = np.full(n, np.nan)
    for i in range(n):
        th = mps.get_theta(i, 1)
        for k, op in mats.items():
            out[k][i] = np.einsum('lsr,st,ltr->', th.conj(), op, th)
        amp = abs(out['sm'][i])
        if amp > 1e-12:
            phase[i] = float(np.angle(out['sm'][i]))
    out['phase'] = phase
    return out


def _blas_thread_limit():
    """Opt-in BLAS thread cap for this run (EL_TDVP_BLAS_THREADS).

    BLAS threads are process-global; the backend does not choose them by
    default.  Small systems are faster with 1 thread, larger ones with ~8.
    """
    raw = os.environ.get('EL_TDVP_BLAS_THREADS')
    if not raw:
        return nullcontext()
    try:
        from threadpoolctl import threadpool_limits
        n = int(raw)
        if n <= 0:
            return nullcontext()
        return threadpool_limits(limits=n)
    except Exception:
        return nullcontext()


_PAULI_DENSE = {
    'x': np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex),
    'y': np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex),
    'z': np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex),
}


def _pauli_expectation_dense(mps, specs):
    """<psi|P|psi> for Pauli strings, specs in MPS order.

    Transfer-matrix contraction on the finite MPS (no 2^N materialization):
    E' [rB,rK] = sum E[lB,lK] conj(B[lB,s,rB]) O[s,t] B[lK,t,rK].
    Uses form 'B' on every site so the bond singular values are included once.
    """
    n = len(mps.B)
    if not specs:
        return []
    Bs = [mps.get_B(i, 'B') for i in range(n)]
    out = []
    for spec in specs:
        ops = {int(s): _PAULI_DENSE[ax] for s, ax in spec['terms']}
        E = np.ones((1, 1), dtype=complex)
        for i in range(n):
            B = Bs[i]
            T = np.tensordot(E, B.conj(), axes=([0], [0]))   # (lK,s,rB)
            O = ops.get(i)
            if O is None:
                E = np.tensordot(T, B, axes=([0, 1], [0, 1]))
            else:
                T2 = np.tensordot(T, O, axes=([1], [0])).transpose(0, 2, 1)
                E = np.tensordot(T2, B, axes=([0, 1], [0, 1]))
        out.append(complex(E[0, 0]))
    return out


@time_result(approximation='two-site TDVP (dense CPU)')
def evolve_tdvp_dense(calib, psi0=None, t_grid=None, Om=None, delta=None,
                      gamma=None, terms=None, segments=None, progress_arr=None,
                      log=None, chi_max=200, truncerr=1e-10, max_step_ns=None,
                      krylov_dim=20, krylov_tol=1e-10, mps_order=None,
                      want_observables=False, want_corr=False, want_entropy=True,
                      link_pairs=None, loops=None, plan=None, return_state=False,
                      charge_sector=None, pauli_strings=None, drive_interp='left',
                      checkpoint_out=None, checkpoint_every_ns=None, probe_steps=0,
                      cancel=None, eta=None, **kwargs):
    """Dense CPU two-site TDVP (finite open chain; no charge/corr).

    Supports piecewise-constant drive segments and arbitrary Pauli strings.
    The two-body MPO is **static**: a segment's time-dependent onsite term is
    added to the local effective Hamiltonian at every step, so control points
    closer than dt no longer trigger MPO/environment rebuilds.
    """
    reject_options(kwargs)
    if plan is not None and plan.get('projected'):
        raise ValueError('tdvp-dense 不支持 projected HamiltonianPlan；请用 ed')
    if charge_sector is not None:
        raise ValueError('tdvp-dense 不支持 charge_sector；请用 tdvp')
    if link_pairs or loops:
        raise ValueError('tdvp-dense 暂不支持 link_pairs/loops；请用 tdvp')
    if want_corr:
        raise ValueError('tdvp-dense 暂不支持 corr；请用 tdvp/ed')
    if gamma is not None and np.any(np.asarray(gamma) != 0):
        raise ValueError('tdvp-dense 只支持厄米演化 gamma=0')

    n = len(calib.get('atoms') or [])
    if n < 2:
        raise ValueError('tdvp-dense 需要至少 2 个原子')
    t = np.asarray(t_grid, float)
    if t.ndim != 1 or t.size < 2 or not np.isfinite(t).all() or np.any(np.diff(t) < 0):
        raise ValueError('tdvp-dense 时间网格须为至少两个单调不减的有限点')
    Om = np.zeros(n, complex) if Om is None else np.asarray(Om, complex)
    delta = np.zeros(n) if delta is None else np.asarray(delta, float)
    gamma = np.zeros(n) if gamma is None else np.asarray(gamma, float)
    if Om.shape != (n,) or delta.shape != (n,) or gamma.shape != (n,):
        raise ValueError('tdvp-dense 的 Om/delta/gamma 长度必须等于原子数')
    from .couplings import active_terms
    from .dmrg import terms_from_calib
    from .observables import normalize_pauli_strings, pauli_specs_to_mps_order

    selected = dict(calib, terms=list(active_terms(calib) if terms is None else terms))
    order, onsite, couplings, info = terms_from_calib(selected, Om, delta, gamma,
                                                      order=mps_order)
    order = list(map(int, order))
    use_segments = bool(segments)
    # 有分段时 MPO 只装两体项；单体（δ/Ω）每步作为局域 2x2 加进有效 H。
    W = build_mpo([(0.0, 0j)] * n if use_segments else onsite, couplings, n)

    if isinstance(psi0, dict) and psi0.get('kind') == 'mps':
        mps = _load_dense_state(psi0, n, order)
        psi0_conversion = dict(mode='native', n_terms=1,
                               max_bond=int(max(len(s) for s in mps.S)),
                               trunc_err=0.0, exact=True, order=list(order))
    else:
        mps, psi0_conversion = dense_state_from_spec(
            psi0, n, order, chi_max=chi_max, truncerr=truncerr)
    LP, RP = init_env(mps, W)
    from .observables import eta_pattern
    eta_eff = eta_pattern(calib, n, eta) if want_observables else None
    # E_xy = 不含驱动场的交换项 ⟨H_XY⟩（与驱动/失谐无关）。
    W_xy = exchange_mpo(calib, n, order=order) if want_observables else None

    def _local_at(mid):
        """MPS 顺序的逐站点局域 2x2（δ/Ω），与 build_mpo 的 onsite 同一公式。"""
        om_k, de_k = segment_drive(mid, segments, n, interp=drive_interp)
        return np.array([complex(de_k[order[i]]) * NMAT
                         + 0.5 * om_k[order[i]] * PMAT
                         + 0.5 * np.conj(om_k[order[i]]) * MMAT
                         for i in range(n)])

    max_step_ns = (None if max_step_ns is None or float(max_step_ns) <= 0
                   else float(max_step_ns))
    n_t = len(t)
    pops = np.zeros((n_t, n), float)
    ent = np.zeros(n_t, float)
    e_xy = np.zeros(n_t, float)
    obs_series = None
    if want_observables:
        obs_series = {k: np.zeros((n_t, n), complex)
                      for k in ('sx', 'sy', 'sz', 'sp', 'sm')}
        obs_series['phase'] = np.full((n_t, n), np.nan)

    pauli_specs_atom = normalize_pauli_strings(pauli_strings, n_atoms=n)
    pauli_specs_mps = None
    pauli_labels = None
    if pauli_specs_atom:
        pauli_specs_mps = pauli_specs_to_mps_order(pauli_specs_atom, order)
        pauli_labels = [s['label'] for s in pauli_specs_atom]
    pauli_series = (np.zeros((n_t, len(pauli_specs_mps)), complex)
                    if pauli_specs_mps else None)

    def _pops_atom():
        pm = expectation_pops(mps)
        pa = np.empty(n, float)
        pa = mps_to_atom(pm, order)
        return pa

    def _record(k):
        pops[k] = _pops_atom()
        ent[k] = entropy_mid(mps) if want_entropy else 0.0
        if W_xy is not None:
            e_xy[k] = float(np.real(expect_mpo(mps, W_xy)))
        if obs_series is not None:
            o = _observables_local(mps, n)
            for key in ('sx', 'sy', 'sz', 'sp', 'sm', 'phase'):
                arr = np.empty(n, dtype=o[key].dtype)
                arr[order] = o[key]
                obs_series[key][k] = arr
        if pauli_series is not None:
            pauli_series[k] = _pauli_expectation_dense(mps, pauli_specs_mps)
        if progress_arr is not None:
            from src.core.progress import set_progress
            set_progress(progress_arr, 1, (k + 1) / n_t, '记录')

    probe_steps = int(probe_steps or 0)
    if probe_steps < 0:
        raise ValueError('probe_steps 必须 >= 0')
    checkpoint_every = (None if checkpoint_every_ns is None
                        else float(checkpoint_every_ns))
    if checkpoint_every is not None and checkpoint_every <= 0:
        raise ValueError('checkpoint_every_ns 必须 > 0')
    if checkpoint_every is not None and not checkpoint_out:
        raise ValueError('checkpoint_every_ns 需要同时给 checkpoint_out（周期文件以它为基名）')
    next_ckpt = checkpoint_every if checkpoint_out else None
    periodic = []
    last_t = 0.0
    stopped = False
    frames = n_t
    n_internal = 0
    n_segment_local_steps = 0
    chi_series = []
    t_start = time.perf_counter()

    def _periodic(t_ns):
        from .state import save_periodic_checkpoint
        meta = save_periodic_checkpoint(make_dense_state(mps, order),
                                        checkpoint_out, t_ns)
        periodic.append(meta['file'])
        return meta

    check_cancel(progress_arr, cancel)
    _record(0)
    chi_series.append(int(max(len(s) for s in mps.S)))
    try:
        with _blas_thread_limit():
            for k in range(1, n_t):
                # 子步数先求出来：帧内也报进度，避免 npts 小时整条只有几个点。
                bounds = list(time_steps(t[k - 1], t[k], segments, max_step_ns))
                for sub, (a, b) in enumerate(bounds):
                    check_cancel(progress_arr, cancel)
                    if progress_arr is not None:
                        from src.core.progress import set_progress
                        set_progress(progress_arr, 1,
                                     ((k - 1) + (sub + 1) / max(1, len(bounds)))
                                     / max(1, n_t - 1), '传播')
                    local = _local_at(0.5 * (float(a) + float(b))) if use_segments else None
                    if local is not None:
                        n_segment_local_steps += 1
                    sweep(mps, W, LP, RP, float(b - a), chi_max, truncerr,
                          krylov_dim, krylov_tol, method='auto',
                          local=local, cancel=cancel)
                    n_internal += 1
                    last_t = float(b)
                    chi = int(max(len(s) for s in mps.S))
                    chi_series.append(chi)
                    guard_local_norms(expectation_pops(mps, I2),
                                      backend='tdvp-dense', t_ns=last_t,
                                      chi=chi, tol=1e-8)
                    if next_ckpt is not None and last_t >= next_ckpt - 1e-12:
                        _periodic(last_t)
                        next_ckpt = last_t + checkpoint_every
                    check_cancel(progress_arr, cancel)
                    if log is not None:
                        log('[tdvp-dense] t=%.6g chi=%d' % (b, chi))
                    if probe_steps and n_internal >= probe_steps:
                        stopped = True
                        break
                if stopped:
                    frames = k
                    break
                _record(k)
    except RunCancelled:
        if checkpoint_out and n_internal:
            _periodic(last_t)
        raise
    if stopped:
        t = t[:frames]
        pops = pops[:frames]
        ent = ent[:frames]
        if obs_series is not None:
            obs_series = {key: value[:frames] for key, value in obs_series.items()}
        if pauli_series is not None:
            pauli_series = pauli_series[:frames]
    if progress_arr is not None:
        from src.core.progress import set_progress
        set_progress(progress_arr, 2, 1.0)

    states = [{'label': 'atom%d@%s' % (a['id'], tuple(a.get('pos', ()))),
               'atom_id': a['id']} for a in calib['atoms']]
    elapsed = time.perf_counter() - t_start
    err = dict(backend='tdvp-dense', algorithm='two-site-dense', n_atoms=n,
               n_t=len(t), chi_max=int(chi_max), truncerr=float(truncerr),
               max_chi=int(max(len(s) for s in mps.S)),
               chi_actual_max=int(max(chi_series) if chi_series else 0),
               chi_series=chi_series,
               max_step_ns=max_step_ns, n_internal_steps=n_internal,
               internal_steps=n_internal,
               seconds_per_step=(elapsed / n_internal if n_internal else None),
               seconds_total=elapsed,
               mps_order=order, norm_end=float(mps.norm),
               local_expm='taylor/lanczos auto',
               psi0_conversion=psi0_conversion,
               blas_threads=(int(os.environ['EL_TDVP_BLAS_THREADS'])
                             if os.environ.get('EL_TDVP_BLAS_THREADS') else None),
               **({'partial': True, 'probe': dict(
                   requested=probe_steps, done_steps=n_internal,
                   t_reached=last_t, chi_series=chi_series,
                   seconds_per_step=(elapsed / n_internal if n_internal else None))}
                  if stopped else {}))
    if use_segments:
        err['n_segments'] = len(segments)
        err['segment_model_builds'] = 0          # 两体 MPO 固定，单体每步现加
        err['segment_local_steps'] = n_segment_local_steps
        err['drive_interp'] = drive_interp
    if periodic:
        err['checkpoint_periodic'] = list(periodic)
    if pauli_specs_mps:
        err['pauli_count'] = len(pauli_specs_mps)
    obs = None
    if obs_series is not None:
        obs = dict(obs_series)
        obs['n_exc'] = pops.sum(axis=1)
        if W_xy is not None:
            obs['E_xy'] = e_xy
        if eta_eff is not None:
            obs['P_z'] = (obs_series['sz'] @ eta_eff) / float(n)
        if want_entropy:
            obs['S_ent'] = ent
    if pauli_series is not None:
        if obs is None:
            obs = {}
        obs['pauli_strings'] = pauli_series
        obs['pauli_string_labels'] = pauli_labels
    loss = 1.0 - float(mps.norm) if mps.norm is not None else None
    state_obj = (make_dense_state(mps, order)
                 if (return_state or (checkpoint_out and not stopped)) else None)
    if checkpoint_out and not stopped:
        from .state import save_state_checkpoint
        err['checkpoint'] = save_state_checkpoint(state_obj, checkpoint_out)
    elif checkpoint_out and stopped:
        err['checkpoint_note'] = ('probe_steps 提前结束：不写最终 checkpoint_out，'
                                  '只保留周期 checkpoint')
    return dict(t=t, pops=pops, pops_atom=pops, states=states,
                method='manybody', backend='tdvp-dense',
                S=ent if want_entropy else None, corr=None, loss=loss,
                error_report=err, observables=obs, diag=None,
                **({'state': state_obj} if return_state and state_obj is not None else {}))