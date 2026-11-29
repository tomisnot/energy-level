"""General thermal head: potential + temperature + tolerance -> state.

**The only numerical knob is ``tol``.**  Nothing here is a "scenario": the
principal axes come from the Hessian at the minimum, all three axes run the
same code path, and the number of Gaussians is *derived* from the trap (its
measured anharmonicity) and the tolerance.

State representation: a mixture of **mixed Gaussians**, each with an
independent position width and momentum width,

    rho = sum_i w_i G(c_i, s_i, sigma_p)          (sigma_p = sigma_k exact)

so the momentum marginal is *exact* (no momentum quadrature): for
H = p^2/2m + V the thermal momentum marginal is Gaussian with
``sigma_k = sqrt(m kT)/hbar`` for **any** V, and a mixed Gaussian carries that
width directly.

Algorithm
---------
1. Hessian at the minimum -> principal axes + frequencies (a rotated Hessian
   is refused loudly: the axis-aligned table cannot represent cross terms).
2. per-axis exact 1-D Gibbs along the axis (finite differences + tridiagonal
   eigh, quantum corrections included).
3. budget from physics: ``n0 = ceil(sqrt(eta/tol))`` with
   ``eta = |omega(+-sigma) - omega(0)| / omega(0)`` the measured
   anharmonicity (L1 ~ eta/n^2, so n ~ sqrt(eta/tol)); then a ladder
   (n0/2, n0, 2 n0) of nnls fits picks the smallest n whose L1 <= tol.
   A harmonic axis gives eta ~ 0 -> n = 1, which is exact.
4. tensor product of the three per-axis mixtures + the *local-Hessian* width
   correction (the general form of "sigma_r ~ w(z)"): the width of axis a at
   a component displaced along another axis b follows the local frequency.
5. momentum width = sigma_k (exact, same on every axis).

Cost: 3 tridiagonal eigensolves (~10 ms each) + 3 nnls fits (~5 ms) + a
vectorised correction -> ~0.1 s, essentially independent of n.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np
from scipy.constants import atomic_mass, hbar, k as kb
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import nnls
from scipy.special import ndtri

M_KG = 86.909180527 * atomic_mass
H = 6.62607015e-34
HBAR = hbar
KB = kb
KIN = (HBAR * 1e6) ** 2 / (2.0 * M_KG) / H / 1e6      # MHz * um^2


# ======================================================================
# potentials
# ======================================================================
@dataclass
class GaussianBeam:
    """Single focused Gaussian beam: V = -U0 w0^2/w(z)^2 exp(-2 rho^2/w(z)^2)."""
    w0_um: float = 1.0
    lambda_nm: float = 840.0
    U0_mhz: float = 0.88376
    axis: int = 2
    origin_um: tuple = (0.0, 0.0, 0.0)

    def __post_init__(self):
        self.zr_um = float(np.pi * self.w0_um ** 2 / (self.lambda_nm * 1e-3))

    def V(self, x, y, z):
        arr = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float),
                                  np.asarray(z, float))
        r = arr[self.axis]
        rho2 = sum(arr[a] ** 2 for a in range(3) if a != self.axis)
        w = self.w0_um * np.sqrt(1.0 + (r / self.zr_um) ** 2)
        return -self.U0_mhz * (self.w0_um / w) ** 2 * np.exp(-2.0 * rho2 / w ** 2)

    def frequency(self, axis, r_um=0.0):
        """Local harmonic frequency (rad/s) of lab axis ``axis`` at beam coord r."""
        U0 = self.U0_mhz * H * 1e6                      # J
        if axis == self.axis:
            f = 1.0 + (r_um / self.zr_um) ** 2
            curv = 2.0 * U0 / (self.zr_um * 1e-6) ** 2 * (3.0 / f ** 3 - 2.0 / f ** 4)
            return float(np.sqrt(np.abs(curv) / M_KG))
        w = self.w0_um * np.sqrt(1.0 + (r_um / self.zr_um) ** 2)
        U = U0 / (1.0 + (r_um / self.zr_um) ** 2)
        curv = 4.0 * U / (w * 1e-6) ** 2
        return float(np.sqrt(np.abs(curv) / M_KG))


class CallablePotential:
    def __init__(self, fn):
        self.V = fn


def hessian(pot, x0=(0.0, 0.0, 0.0), h=1e-3):
    x0 = np.asarray(x0, float)
    Hm = np.zeros((3, 3))
    for i in range(3):
        for j in range(i, 3):
            def v(di, dj):
                p = x0.copy()
                p[i] += di
                p[j] += dj
                return float(pot.V(*p))
            if i == j:
                Hm[i, i] = (v(h, 0) - 2.0 * v(0, 0) + v(-h, 0)) / h ** 2
            else:
                Hm[i, j] = Hm[j, i] = (v(h, h) - v(h, -h) - v(-h, h)
                                       + v(-h, -h)) / (4.0 * h ** 2)
    return Hm


def principal_axes(pot, x0=(0.0, 0.0, 0.0)):
    ev, vec = np.linalg.eigh(hessian(pot, x0))
    rot = float(np.degrees(np.max(np.arccos(
        np.clip(np.max(np.abs(vec), axis=0), -1, 1)))))
    return ev, vec, rot


# ======================================================================
# exact 1-D Gibbs state along one axis
# ======================================================================
def thermal_1d(pot, axis, box_um=4.0, npts=4096,
               T_K=3.6967767434511654e-06, solve_half_um=None):
    """Exact thermal density along one lab axis, truncated to ``box_um``."""
    solve = float(solve_half_um or 2.5 * box_um)
    s = np.linspace(-solve, solve, int(npts))
    ds = s[1] - s[0]
    args = [np.zeros_like(s), np.zeros_like(s), np.zeros_like(s)]
    args[axis] = s
    U = np.asarray(pot.V(*args), float)
    main = 2.0 * KIN / ds ** 2 + U
    off = np.full(int(npts) - 1, -KIN / ds ** 2)
    ev_all = eigh_tridiagonal(main, off, eigvals_only=True)
    n_bound = int(np.sum(ev_all < 0.0))
    if n_bound == 0:
        raise ValueError('no bound states along axis %d in this box' % axis)
    ev, evec = eigh_tridiagonal(main, off, select='i',
                                select_range=(0, n_bound - 1))
    kT = KB * T_K / (H * 1e6)
    w = np.exp(-(ev - ev.min()) / kT)
    w /= w.sum()
    dens = np.sum(w[None, :] * np.abs(evec) ** 2, axis=1)
    dens /= np.sum(dens) * ds
    keep = np.abs(s) <= box_um
    tail = float(1.0 - np.sum(dens[keep]) * ds)
    d = np.where(keep, dens, 0.0)
    d /= np.sum(d) * ds
    sigma = float(np.sqrt(np.sum(d * s ** 2) * ds))
    return dict(s=s, ds=ds, dens=d, sigma=sigma, tail=tail, n_bound=n_bound,
                half_um=float(box_um), solve_half_um=solve, axis=int(axis))


def sigma_thermal(omega, T_K):
    """Density width of a 1-D thermal oscillator (quantum, exact)."""
    x = HBAR * omega / (KB * T_K)
    nbar = 1.0 / np.expm1(min(x, 700.0))
    return float(np.sqrt(HBAR / (2.0 * M_KG * omega)) * np.sqrt(2 * nbar + 1)
                 * 1e6)


def sigma_k(T_K):
    """Thermal momentum width (rad/um) -- exact for any V."""
    return float(np.sqrt(M_KG * KB * T_K) / HBAR * 1e-6)


# ======================================================================
# per-axis mixture fit, budget derived from the anharmonicity
# ======================================================================
def _gauss(s, d, w):
    return np.exp(-(s - d) ** 2 / (2.0 * w ** 2)) / (np.sqrt(2 * np.pi) * w)


def _l1_on_axis(ax, comps):
    s, ds, dens = ax['s'], ax['ds'], ax['dens']
    model = np.zeros_like(s)
    for d, wdt, wt in comps:
        model += wt * _gauss(s, d, wdt)
    model /= np.sum(model) * ds
    return float(np.sum(np.abs(model - dens)) * ds), model


def _dictionary(ax, sigma_scale, n_fit=401):
    zf = np.linspace(-ax['half_um'], ax['half_um'], int(n_fit))
    dzf = zf[1] - zf[0]
    dens = np.interp(zf, ax['s'], ax['dens'])
    dens = np.maximum(dens, 0.0)
    dens /= np.sum(dens) * dzf
    widths = sigma_scale * np.array([0.33, 0.54, 0.76, 0.98, 1.30, 1.73])
    step = max(0.22 * sigma_scale, dzf)
    ds_grid = np.arange(-4.0 * sigma_scale, 4.0 * sigma_scale + 0.5 * step, step)
    cols, info = [], []
    for wdt in widths:
        for d in ds_grid:
            cols.append(_gauss(zf, d, wdt))
            info.append((float(d), float(wdt)))
    A = np.asarray(cols).T
    return zf, dzf, dens, A, info, len(dens), dens


def _rescale_sigma(ax, comps):
    """Dilate the mixture to the exact Gibbs sigma (keeps the second moment)."""
    zf = np.linspace(-ax['half_um'], ax['half_um'], 401)
    dzf = zf[1] - zf[0]

    def model(cs):
        m = np.zeros_like(zf)
        for d, wdt, x in cs:
            m += x * _gauss(zf, d, wdt)
        m /= np.sum(m) * dzf
        return m

    m = model(comps)
    sig = float(np.sqrt(np.sum(m * zf ** 2) * dzf))
    tgt = float(ax['sigma'])
    if sig > 0 and abs(sig / tgt - 1.0) > 5e-3:
        sc = tgt / sig
        comps = [(d * sc, wdt * sc, x) for d, wdt, x in comps]
    return comps


def _fit_ladder(ax, sigma_scale, nmax):
    """Nested fits with the sigma penalty: increasing n can only improve."""
    zf, dzf, dens, A, info, npts, b = _dictionary(ax, sigma_scale)
    coef, _ = nnls(A, dens)
    order = np.argsort(coef)[::-1]
    dd = np.array([x[0] for x in info])
    ww = np.array([x[1] for x in info])
    # a symmetric density is fitted by symmetric *pairs*: selecting a single
    # atom of a pair produces a skewed state (L1 ~ 0.7).  Always add the mirror.
    mlist = [int(np.argmin((dd + d) ** 2 + (ww - w) ** 2 * 1e-6))
             for d, w in zip(dd, ww)]
    rows, sel, used = [], [], set()
    for n in range(1, int(nmax) + 1):
        j = int(order[n - 1])
        if coef[j] <= 1e-14:
            break
        for k in (j, mlist[j]):
            if k not in used:
                used.add(k)
                sel.append(k)
        c2, _ = nnls(A[:, sel], dens)
        comps = [(info[i][0], info[i][1], float(c))
                 for i, c in zip(sel, c2) if c > 1e-12]
        ws = np.sum([c[2] for c in comps]) or 1.0
        comps = [(d, wdt, c / ws) for d, wdt, c in comps]
        l1 = _l1_on_axis(ax, comps)[0]
        rows.append(dict(n=n, l1=float(l1), comps=comps))
    return rows


def fit_axis(ax, eta, tol, sigma_scale, nmax=256):
    """Budget from physics + a monotone measurement: the smallest n with L1<=tol.

    ``n0 = ceil(sqrt(eta/tol))`` is only the *starting guess* (L1 ~ eta/n^2);
    the measured ladder is the truth.
    """
    n0 = int(np.clip(np.ceil(np.sqrt(max(eta, 1e-12) / max(tol, 1e-12))), 1, 512))
    nmax = int(min(max(n0 * 2, 64), 256))
    rows = _fit_ladder(ax, sigma_scale, nmax)
    ladder, chosen = [], None
    for r in rows:
        comps = _rescale_sigma(ax, r['comps'])
        l1 = _l1_on_axis(ax, comps)[0]
        ladder.append(dict(n=int(r['n']), l1=float(l1)))
        chosen = dict(n=r['n'], l1=float(l1), comps=comps)
        if l1 <= tol:
            break
    if chosen is None:
        raise ValueError('fit produced no components')
    return dict(n=int(chosen['n']), l1=float(chosen['l1']),
                comps=chosen['comps'], eta=float(eta), tol=float(tol),
                ladder=ladder, sigma_um=float(ax['sigma']),
                tail=float(ax['tail']), n_bound=int(ax['n_bound']))


# ======================================================================
# the head
# ======================================================================
@dataclass
class HeadTable:
    """Mixture of *mixed* Gaussians: c, position width s, momentum width sp."""
    c: np.ndarray            # (N,3) um
    s: np.ndarray            # (N,3) um   (density std, position)
    sp: np.ndarray           # (N,3) rad/um (momentum std; exact thermal)
    w: np.ndarray            # (N,)
    certificates: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    def __len__(self):
        return len(self.w)

    def sigma(self):
        w = self.w / self.w.sum()
        mean = w @ self.c
        var = w @ (self.s ** 2) + w @ (self.c ** 2) - mean ** 2
        return np.sqrt(np.maximum(var, 0.0))

    def el_table(self, path=None, n_mom=8, provenance=''):
        """Expand each mixed Gaussian into pure ones for EL's mixture table.

        A mixed Gaussian (V_x, V_p) is the convolution of a pure Gaussian of
        width ``s0 = hbar/(2 sigma_p)`` with a Gaussian distribution of centres
        (width sqrt(V_x - s0^2)) and momenta (width sigma_p).  The expansion is
        the *consumer's* representation; the engine state stays mixed.
        """
        sp = float(np.mean(self.sp))
        s0 = float(0.5 / sp)                              # um  (1/(2 sigma_k))
        rows = []
        for i in range(len(self)):
            dsp = np.sqrt(np.maximum(self.s[i] ** 2 - s0 ** 2, 1e-12))
            for j in range(int(n_mom)):
                for a in range(3):
                    pass
                u = (j + 0.5) / n_mom
                z = ndtri(np.clip(u, 1e-9, 1 - 1e-9))
                # one common fractional position per row (decorrelated axes)
                zz = ndtri(np.clip(((j + 0.5) / n_mom + (np.arange(3) + 1) / 7.0)
                                   % 1.0, 1e-9, 1 - 1e-9))
                cc = self.c[i] + dsp * zz
                kk = sp * zz
                rows.append([*cc, *([s0] * 3), *kk, self.w[i] / n_mom])
        cols = ['x_um', 'y_um', 'z_um', 'sx_um', 'sy_um', 'sz_um',
                'kx_per_um', 'ky_per_um', 'kz_per_um', 'weight']
        payload = dict(columns=cols, rows=[[float(v) for v in r] for r in rows],
                       units=dict(length='um', momentum='rad/um'),
                       meta=dict(provenance=provenance or 'head_general',
                                 n_rows=len(rows), mixed_n=len(self),
                                 certificates=self.certificates))
        if path:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            with open(path, 'w', encoding='utf-8') as fh:
                json.dump(payload, fh, ensure_ascii=False, indent=1)
        return payload


def build(pot, T_K=3.6967767434511654e-06, tol=1e-4,
          box_um=(4.0, 4.0, 4.0), npts=4096, n_fit=401):
    """Build the head: the only numerical knob is ``tol``."""
    ev, vec, rot = principal_axes(pot)
    if rot > 1.0:
        raise ValueError('principal axes rotated by %.1f deg; the axis-aligned '
                         'table cannot represent cross terms' % rot)
    om = np.sqrt(np.abs(ev) * H * 1e6 / (M_KG * 1e-12))      # rad/s
    lab = [int(np.argmax(np.abs(vec[:, k]))) for k in range(3)]
    if sorted(lab) != [0, 1, 2]:
        raise ValueError('principal axes do not align with the lab axes')
    order = [lab.index(a) for a in range(3)]                 # lab -> eig
    om_lab = [float(om[order[a]]) for a in range(3)]

    states, fits, eta_self = {}, {}, []
    for a in range(3):
        st = thermal_1d(pot, a, box_um=box_um[a], npts=npts, T_K=T_K)
        states[a] = st
        sg = sigma_thermal(om_lab[a], T_K)
        # measured anharmonicity of this axis (local frequency at +-sigma)
        sig = st['sigma']
        if hasattr(pot, 'frequency'):
            w0 = pot.frequency(a, 0.0)
            wp = pot.frequency(a, +sig)
            wm = pot.frequency(a, -sig)
            eta = max(abs(wp - w0), abs(wm - w0)) / max(w0, 1e-30)
        else:
            eta = 0.0
        eta_self.append(float(eta))
        fits[a] = fit_axis(st, eta, tol, sg)

    # tensor product of the three per-axis mixtures
    idx = np.stack([g.ravel() for g in np.meshgrid(
        *[np.arange(len(fits[a]['comps'])) for a in range(3)], indexing='ij')], -1)
    c = np.zeros((len(idx), 3))
    s = np.zeros((len(idx), 3))
    w = np.ones(len(idx))
    for a in range(3):
        comps = fits[a]['comps']
        c[:, a] = [comps[i][0] for i in idx[:, a]]
        s[:, a] = [comps[i][1] for i in idx[:, a]]
        w *= np.array([comps[i][2] for i in idx[:, a]])

    # local-Hessian width correction (vectorised): axes *other* than the
    # displacement axis follow the local frequency at the component centre
    if hasattr(pot, 'frequency'):
        for a in range(3):
            if a == pot.axis:
                continue
            om_loc = np.array([pot.frequency(a, z) for z in c[:, pot.axis]])
            om_ref = pot.frequency(a, 0.0)
            s[:, a] *= np.vectorize(lambda o: sigma_thermal(max(o, 1e-9), T_K))(
                om_loc) / sigma_thermal(max(om_ref, 1e-9), T_K)

    sp = np.full_like(s, sigma_k(T_K))

    cert = dict(
        tol=float(tol),
        axis_l1=[fits[a]['l1'] for a in range(3)],
        axis_n=[fits[a]['n'] for a in range(3)],
        axis_ladder=[fits[a]['ladder'] for a in range(3)],
        axis_eta=eta_self,
        axis_sigma=[float(states[a]['sigma']) for a in range(3)],
        axis_tail=[float(states[a]['tail']) for a in range(3)],
        axis_n_bound=[int(states[a]['n_bound']) for a in range(3)],
        omega_lab_hz=om_lab,
        sigma_k_per_um=float(sigma_k(T_K)),
        n_rows=int(len(w)),
    )
    # cross-axis separability: frequency of axis a at +-sigma of axis b
    eta_cross = 0.0
    if hasattr(pot, 'frequency'):
        for b in range(3):
            for sg in (+1, -1):
                for a in range(3):
                    if a == b:
                        continue
                    rel = abs(pot.frequency(a, sg * states[b]['sigma'])
                              - om_lab[a]) / om_lab[a]
                    eta_cross = max(eta_cross, rel)
    cert['eta_cross'] = float(eta_cross)
    return HeadTable(c=c, s=s, sp=sp, w=w, certificates=cert,
                     meta=dict(T_K=float(T_K), box_um=list(box_um),
                               axis_mixtures=[[[float(v) for v in comp]
                                               for comp in fits[a]['comps']]
                                              for a in range(3)]))


# ======================================================================
# position-marginal state distance (closed form)
# ======================================================================
def _ov1(d1, s1, d2, s2):
    sc = s1 ** 2 + s2 ** 2
    return (np.sqrt(2.0 * s1 * s2 / sc) * np.exp(-(d1 - d2) ** 2 / (4.0 * sc))) ** 2


def tr_product_pos(ta, tb):
    out = 1.0
    for k in range(3):
        A, B = ta.meta['axis_mixtures'][k], tb.meta['axis_mixtures'][k]
        da = np.array([c[0] for c in A])[:, None]
        sa = np.array([c[1] for c in A])[:, None]
        wa = np.array([c[2] for c in A])
        db = np.array([c[0] for c in B])[None, :]
        sb = np.array([c[1] for c in B])[None, :]
        wb = np.array([c[2] for c in B])
        out *= float(wa @ _ov1(da, sa, db, sb) @ wb)
    return out


def hs_pos(ta, tb):
    aa, bb, ab = tr_product_pos(ta, ta), tr_product_pos(tb, tb), tr_product_pos(ta, tb)
    return float(np.sqrt(max(aa + bb - 2 * ab, 0.0)))


def to_legacy(table, n_mom=8):
    """Expand the mixed Gaussians into pure rows for the analytic ensemble.

    A mixed Gaussian (V_x, V_p) is a convolution of a pure Gaussian of width
    ``s0 = hbar/(2 sigma_p)`` with a Gaussian distribution of centres and
    momenta; the ensemble's own free-flight already spreads the pure width, so
    the *centre* spread carries the position variance and the sampled momentum
    carries the thermal width -- exactly the legacy ``d/s/sr/kx/ky/kz`` form.
    """
    import numpy as _np
    sp = float(_np.mean(table.sp))
    s0 = float(0.5 / sp)                                      # um
    rows = []
    for i in range(len(table)):
        dsp = _np.sqrt(_np.maximum(table.s[i] ** 2 - s0 ** 2, 1e-12))
        for j in range(int(n_mom)):
            z = ndtri(_np.clip(((j + 0.5) / n_mom + (_np.arange(3) + 1) / 7.0)
                               % 1.0, 1e-9, 1 - 1e-9))
            c = table.c[i] + dsp * z
            k = sp * z
            rows.append((c[2], s0, s0, k[0], k[1], k[2],
                         table.w[i] / n_mom,
                         float(c[0]), float(c[1])))
    d = _np.array([r[0] for r in rows])
    s = _np.array([r[1] for r in rows])
    sr = _np.array([r[2] for r in rows])
    kx = _np.array([r[3] for r in rows])
    ky = _np.array([r[4] for r in rows])
    kz = _np.array([r[5] for r in rows])
    w = _np.array([r[6] for r in rows])
    w = w / w.sum()
    return dict(d=d, s=s, sr=sr, weights=w, kx=kx, ky=ky, kz=kz,
                comp=_np.arange(len(rows)),
                counts=_np.ones(len(rows), int),
                meta=dict(source='head_general', sigma_r_um=float(sr.mean()),
                          n_rows=int(len(rows)), T_K=table.meta.get('T_K')))


def report(t, ref=None, axes=('x', 'y', 'z')):
    c = t.certificates
    lines = ['tol=%.0e  n_rows=%d  n_axis=%s' % (c['tol'], len(t), c['axis_n'])]
    lines.append('  omega/2pi = %s Hz' % [round(o / (2 * np.pi), 1)
                                          for o in c['omega_lab_hz']])
    for a in range(3):
        lines.append('  %s: eta=%.3f  n=%d  L1=%.2e  sigma=%.4f um  tail=%.1e'
                     % (axes[a], c['axis_eta'][a], c['axis_n'][a],
                        c['axis_l1'][a], c['axis_sigma'][a], c['axis_tail'][a]))
        lines.append('     ladder: %s' % ', '.join(
            'n=%d L1=%.1e' % (r['n'], r['l1']) for r in c['axis_ladder'][a]))
    lines.append('  sigma_k=%.3f /um  eta_cross=%.2e'
                 % (c['sigma_k_per_um'], c['eta_cross']))
    if ref is not None:
        lines.append('  vs ref: HS(pos)=%.3e' % hs_pos(t, ref))
    return '\n'.join(lines)


if __name__ == '__main__':
    import time
    beam = GaussianBeam(w0_um=1.0, lambda_nm=840.0, U0_mhz=0.88376, axis=2)
    t0 = time.perf_counter()
    t = build(beam, tol=1e-4)
    print('tol=1e-4: %.2f s' % (time.perf_counter() - t0))
    print(report(t))
    t0 = time.perf_counter()
    t2 = build(beam, tol=1e-5)
    print()
    print('tol=1e-5: %.2f s' % (time.perf_counter() - t0))
    print(report(t2, t))
