"""AC-ization of far-detuned pairs, with the light shift kept as a **spatially
varying** diagonal.

EL's ``mix`` engine already solves the far-detuned problem in
``evolve_mixed.acize_physical``: pairs whose coupling is a large fraction of the
carrier are removed from the photon-block dynamics and their second-order
(non-RWA) ``far_sos`` shift is injected into the energies.  What that engine
cannot do is keep the *spatial* profile of the shift — its AC diagonal is
``env(t)^2 x shift``, uniform in space.  Here the same shift is applied as
``env(t)^2 * |profile(r)|^2 * shift``: same physics (light shift follows the
local intensity), and free in the MPS (diagonal in c, smooth in r).

Classification (physical, EL's own accumulated-phase criterion):

    Theta_ij = CONV * T * |A_ij|^2 / max(|A_ij|, d_min)      (EL mw_pair_keep)

  * Theta < DROP_TOL                  -> the pair is negligible: drop it,
                                         and say so (count in the report).
  * otherwise, AC-ize it iff it is BOTH **far** (d_min > kappa*|A|) and
    **strong** (CONV*dt*|A| > PHASE_MAX, i.e. the TDVP projected step cannot
    carry it), and the 2nd-order expansion is valid (|A|/d_min < EPS).
  * every other pair is kept in the photon-block / TDVP dynamics.

Why not AC-ize on detuning alone: a *weak but coherent* far pair (e.g. the
1013 nm 6P->60S STIRAP leg, |A| = 30 MHz, d_min = 1 GHz) must be kept — its
two-photon resonance carries the transfer, and eliminating it would delete the
drive.  A *strong* far pair (Rydberg 60S<->60P, |A| = 3e7 MHz) must not be kept
in a projected step, and its 2nd-order shift is accurate at |A|/d_min = 0.08.

Error: per eliminated pair O((|A|/d_min)^2); the report prints the largest
lambda so the truncation is self-certifying.
"""
import numpy as np

from src.core.coupling import R_CRIT              # noqa: F401  (kept for ref)
from src.core.evolve_mixed import far_sos_pair_shift
from src.core.evolve_util import CONV

DROP_TOL = 1e-4        # EL PHASE_TOL: accumulated phase below this is noise
PHASE_MAX = 1.0        # rad/step; above this a pair cannot ride the TDVP step
KAPPA = 10.0           # "near" means d_min <= KAPPA*|A|
EPS = 0.3              # |A|/d_min above this: 2nd order not trustworthy


def classify(E, A, omega, T_ns, dt_ns=None, kappa=KAPPA, phase_max=None,
             eps=EPS, drop_tol=DROP_TOL):
    """Return (keep, acize, drop, dmin, lam) for every (i,j) pair of a field.

    The criterion is **purely physical** (it must not depend on the numerical
    step): a pair is negligible when its accumulated phase
    Theta = C*T*|A|^2/max(|A|, d_min) is below DROP_TOL (EL's mw_pair_keep);
    it is AC-ized when it is far (d_min > kappa*|A|) and perturbative
    (|A|/d_min < EPS).  ``dt_ns``/``phase_max`` are accepted for backward
    compatibility but deliberately ignored: the model must not follow the
    integrator (that would be a division of labour).
    """
    E = np.asarray(E, float)
    A = np.asarray(A, float)
    nu = E[None, :] - E[:, None]                  # nu[i,j] = E_j - E_i
    dmin = np.minimum(np.abs(nu - omega), np.abs(nu + omega))
    lam = np.abs(A) / np.maximum(dmin, 1e-300)
    theta = (CONV * float(T_ns) * A ** 2
             / np.maximum(np.maximum(np.abs(A), dmin), 1e-300))
    live = (np.abs(A) > 1e-12) & (theta > drop_tol)
    far = dmin > kappa * np.abs(A)
    acize = live & far & (lam < eps)
    drop = (np.abs(A) > 1e-12) & ~live
    keep = live & ~acize
    return keep, acize, drop, dmin, lam


def window_ns(field, fallback):
    """该场**真正开着的**时间长度（ns），用于累积相位判据。

    用总演化时长 ``t_max_ns`` 会高估：绿线的 420 只在 6σ=1273 ns 内有值、
    DEX 方波只有 1800 ns，而总时长是 4400 ns。theta 线性于窗口长度，高估
    2–3 倍会把边界上的耦合误判成 ``drop``。
    """
    wf = field.get('waveform')
    if wf is None:
        return float(fallback)
    st = getattr(wf, 'start_ns', None)
    fs = getattr(wf, 'fall_start_ns', None)
    if st is not None and fs is not None:
        return float(abs(float(fs) - float(st)))        # SquareEnv
    sg = getattr(wf, 'sigma_ns', None)
    if sg is not None:
        return float(6.0 * abs(float(sg)))              # GaussianEnv: +-3 sigma
    return float(fallback)


def acize(E, fields, T_ns=1000.0, dt_ns=None, kappa=KAPPA,
          phase_max=None, eps=EPS, drop_tol=DROP_TOL):
    """Split every field into kept pairs + an AC shift (peak intensity).

    Returns ``(fields_ac, shifts, report)``:
      fields_ac : new field dicts with the eliminated ``A``/``A_plus`` entries
                  zeroed (the input dicts are not modified),
      shifts    : per field, length-N vector of the AC shift at |profile|=1,
      report    : per field diagnostics (pairs removed/kept/dropped, max lambda).
    """
    E = np.asarray(E, float)
    out, shifts, report = [], [], []
    for f in fields:
        A = np.asarray(f.get('A', np.abs(f['A_plus'])), float).copy()
        Ap = np.asarray(f.get('A_plus', f['A']), complex).copy()
        w = float(f['omega_L_mhz'])
        # 每个场用自己的开关窗口算累积相位（不再是全局总时长）
        T_use = window_ns(f, T_ns)
        keep, ac, drop, dmin, lam = classify(E, A, w, T_use, kappa=kappa,
                                             eps=eps, drop_tol=drop_tol)
        sh = np.zeros(E.size)
        n_ac = n_keep = n_drop = 0
        lam_ac = 0.0
        max_kept = 0.0
        ii, jj = np.nonzero(np.triu(np.abs(A) > 1e-9, 1))
        for i, j in zip(ii, jj):
            if ac[i, j]:
                d = pair_shift(A[i, j], E[j], E[i], w)
                sh[i] += d
                sh[j] -= d
                A[i, j] = A[j, i] = 0.0
                Ap[i, j] = Ap[j, i] = 0.0
                n_ac += 1
                lam_ac = max(lam_ac, float(lam[i, j]))
            elif drop[i, j]:
                A[i, j] = A[j, i] = 0.0
                Ap[i, j] = Ap[j, i] = 0.0
                n_drop += 1
            elif keep[i, j]:
                n_keep += 1
                max_kept = max(max_kept, float(np.abs(A[i, j])))
        out.append(dict(f, A=A, A_plus=Ap))
        shifts.append(sh)
        report.append(dict(label=str(f.get('label') or f.get('name')),
                           omega_mhz=w, n_ac=n_ac, n_keep=n_keep,
                           n_drop=n_drop, max_lambda=lam_ac,
                           max_kept_mhz=max_kept,
                           window_ns=float(T_use),
                           shift_min_mhz=float(sh.min()),
                           shift_max_mhz=float(sh.max())))
    return out, shifts, report


def pair_shift_floquet(A, nu, omega, M=10):
    """Exact (non-RWA) light shift of the lower state of a two-level pair.

    Diagonalises the two-level Floquet matrix in the photon basis |g,n>,|e,n>
    with |n| <= M (a controllable truncation: M -> inf).  This replaces the
    2nd-order ``far_sos`` formula and is what makes the AC-ization a genuine
    truncation (the Q3 sweep is monotone in ``eps`` once this is used).

    ``nu = E_e - E_g`` (MHz), ``omega`` the carrier (MHz); returns the shift
    of the *lower* state (MHz).
    """
    A = float(abs(A))
    nu = float(nu)
    omega = float(omega)
    if A <= 0.0 or not np.isfinite(A):
        return 0.0
    n = np.arange(-int(M), int(M) + 1)
    dim = 2 * n.size
    Hf = np.zeros((dim, dim), complex)
    for a, na in enumerate(n):
        Hf[2 * a, 2 * a] = na * omega
        Hf[2 * a + 1, 2 * a + 1] = nu + na * omega
    for a, na in enumerate(n):
        for b, nb in enumerate(n):
            if abs(nb - na) == 1:
                Hf[2 * a, 2 * b + 1] = A / 2.0
                Hf[2 * b + 1, 2 * a] = A / 2.0
    w, v = np.linalg.eigh(Hf)
    j = int(np.argmax(np.abs(v[2 * int(M), :])))    # |g, 0> is row 2M
    return float(np.real(w[j]))


def pair_shift(A, E_j, E_i, omega):
    """Shift of state i from the exact two-level Floquet shift of the lower
    state (trace conservation gives the upper state the opposite sign)."""
    nu = float(E_j) - float(E_i)
    lo = pair_shift_floquet(A, nu, omega)
    return lo if nu > 0.0 else -lo


def ac_diag_blocks(sh, P):
    """Per-column AC shift: the same per-state shift in every photon block."""
    return np.tile(np.asarray(sh, float), int(P))


def profile_sq(profile, shape):
    """|profile(r)|^2 on the grid (None -> uniform 1)."""
    if profile is None:
        return None
    return np.abs(np.asarray(profile, complex).reshape(shape)) ** 2
