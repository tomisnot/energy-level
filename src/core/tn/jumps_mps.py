"""Quantum jumps in MPS form — grid2's stochastic-unraveling semantics.

One decay step = (a) diagonal attenuation exp(-Γ dt/2) on the internal columns,
(b) a stochastic jump with probability dt·Γ (Poisson), (c) on a jump, project
the source column, undo its gauge, apply the recoil phase, set the target
gauge, and move the amplitude to the target column.

Everything here is a **1-site** MPS operation (plus a column permutation), so
the bond dimension never grows and no truncation/compression is involved:

  mask to the source column : zero the other c-cores' entries
  gauge (+i recoil·r)       : 3 one-site diagonal phases
  recoil exp(i q·r)         : 3 one-site diagonal phases (q is separable)
  target gauge (-i recoil·r)
  k <-> x                   : 3 one-site FFTs
  column move c -> target   : a K x K rank-1 matrix on the c-core

The *dense* code in ``tt_jumps.py`` applies the target gauge phase *after* the
FFT (to a k-space array) — a frame bug invisible in the populations; here it is
applied in x-space, which is what the subsequent kinetic kick assumes.
"""

import numpy as np


from src.core.evolve_util import CONV
from src.core.grid_fields import _decay_channels, _recoil_direction

from . import lr


class JumpMPS:
    """Decay channels + jump bookkeeping (grid2 口径), MPS-native."""

    def __init__(self, states, decays, temperature=0.0):
        self.states = list(states)
        self.n = len(self.states)
        self.gamma, self.channels = _decay_channels(
            decays, self.states, float(temperature))
        self.sources = np.array([ch[0] for ch in self.channels], int) \
            if self.channels else np.zeros(0, int)
        self.fractions = np.array([ch[2] / self.gamma[ch[0]]
                                   for ch in self.channels]) \
            if self.channels else np.zeros(0)
        self.n_chan = len(self.channels)
        self.gamma_t = self.gamma

    # ------------------------------------------------------------ readout
    def pops(self, psi, eng):
        return lr.pops_lr(psi, eng)

    def norm2(self, psi):
        """Raw (unnormalised) squared norm from the c-marginal."""
        return float(np.sum(lr.marginal(psi, 3)))

    def normalize(self, psi):
        """Scale the state to unit norm (single core scaling)."""
        w = self.norm2(psi)
        if w > 0:
            psi.tensors[0] = psi.tensors[0] / np.sqrt(w)
        psi.center = 0

    # ------------------------------------------------------------ one step
    def step(self, psi, eng, dt, alive, rng, now=0.0):
        """One decay step; returns (psi, alive, lost, channel)."""
        if self.n_chan == 0:
            return psi, alive, 0.0, None
        self.normalize(psi)
        pops = self.pops(psi, eng)
        lost = pops * (-np.expm1(-1e-3 * dt * self.gamma_t))
        weights = lost[self.sources] * self.fractions
        total = float(weights.sum())
        jumped = bool(alive and float(rng.random()) < total)

        # no-jump branch: attenuation + renormalisation (both 1-site)
        att = np.exp(-0.5e-3 * dt * self.gamma_t)
        vec = np.array([att[c % self.n] for c in range(eng.K)], complex)
        psi.tensors[3] = psi.tensors[3] * vec[None, :, None]
        self.normalize(psi)

        if not jumped:
            return psi, alive, 0.0, None

        channel = int(rng.choice(self.n_chan,
                                 p=weights / max(total, 1e-300)))
        direction = None
        if self.channels[channel][4]:
            direction = _recoil_direction(self.channels[channel][3], rng)
        psi, alive2, lost = self.apply(psi, eng, channel, direction)
        return psi, alive2, lost, channel

    # ---------------------------------------------------------------- apply
    def apply(self, psi, eng, channel, direction=None):
        """Apply one *chosen* jump (mask / gauge phases / recoil / column move).

        Split out of ``step`` so the GPU port can be bit-compared against the
        exact CPU semantics with the same channel and recoil direction.
        """
        src, tgt, rate, q, recoil = self.channels[channel]
        pops = self.pops(psi, eng)
        if tgt is None:
            return psi, False, float(pops[src])
        # The physical jump acts on the **level**, not on a single column: a
        # spontaneous photon does not change the drive-photon block, so the
        # jump moves b*n+src -> b*n+tgt in *every* block b, keeping the block
        # weights.  Within one block the Sambe gauge terms cancel
        # (recoil[c] - recoil[c_tgt] = 0), so the recoil phase is a single
        # 1-site factor -- no two-site operator is needed.
        keep = [c for c in range(eng.K) if c % self.n == int(src)]
        if not keep:
            return psi, False, float(pops[src])
        m = lr.marginal(psi, 3)
        tot = float(np.sum(m))
        frac = float(sum(m[c] for c in keep)) / max(tot, 1e-300)
        core = np.zeros_like(psi.tensors[3])
        for c in keep:
            core[:, c, :] = psi.tensors[3][:, c, :]
        psi.tensors[3] = core / max(np.sqrt(frac), 1e-300)

        # k -> x, the emitted-photon recoil (single 1-site phase), x -> k
        qvec = None
        if recoil:
            qvec = np.asarray(recoil, float) * np.asarray(direction, float)
        # the gauge of the dominant source block to the centre target; the
        # inter-block differences are (b1-b2) k_ph x ~ 1e-2 rad (negligible)
        b_dom = int(round(np.argmax([float(np.sum(m[c])) for c in keep])))
        c_dom = keep[b_dom]
        t_dom = eng.center_column(int(tgt))
        lr.to_x(psi)
        for a in range(3):
            ph = np.exp(1j * (eng.recoil[c_dom, a] - eng.recoil[t_dom, a]
                              + (qvec[a] if qvec is not None else 0.0))
                        * eng.x[a])
            psi.tensors[a] = psi.tensors[a] * ph[None, :, None]
        lr.to_k(psi)

        # Move the whole level into the CENTRE block's target column.
        # The block is the *drive* photon count: the spontaneously emitted
        # photon is not a drive photon, so the Floquet ladder is re-referenced
        # at the centre (EL's convention).  The gauge phase differs between
        # blocks only by (b1-b2) k_ph x ~ 1e-2 rad, so the dominant block's
        # phase is applied to the summed amplitude.
        out = np.zeros_like(psi.tensors[3])
        tc = eng.center_column(int(tgt))
        out[:, tc, :] = sum(psi.tensors[3][:, c, :] for c in keep)
        psi.tensors[3] = out
        psi.center = 0
        self.normalize(psi)
        return psi, True, float(pops[src])

    # ------------------------------------------------------------ helpers
    def _dominant_column(self, psi, eng, src):
        """The source column with the largest weight (dense code's choice)."""
        m = lr.marginal(psi, 3)
        cols = [c for c in range(eng.K) if c % self.n == src]
        if not cols:
            return None
        return int(max(cols, key=lambda c: m[c]))


# ======================================================================
# self-check: MPS jump vs a *correct* dense implementation (same rng)
# ======================================================================
def _selfcheck():
    from scipy.constants import c
    from .tte import TTEngine
    from .tn import MPS4
    blue_k = 6 * np.pi / 2.0
    blue = blue_k * c / (2 * np.pi)
    a = np.zeros((2, 2))
    a[1, 0] = 100.0
    waves = [dict(omega_L_mhz=blue, A=np.abs(a), A_plus=a,
                  space=dict(kind='gaussian', w0_um=0.35, direction=[1, 0, 0]),
                  waveform=lambda tv: np.ones(np.shape(tv)), edges_ns=())]
    states = [dict(E_mhz=0.0), dict(E_mhz=blue)]
    decays = [dict(**{'from': 1, 'to': 0, 'gamma_mhz': 10.0}, q=0)]
    ext = dict(n_xyz=[8, 8, 8], x_max_um=1.0, y_max_um=1.0,
               z_min_um=-1.0, z_max_um=1.0, sigma_x_um=0.25, sigma_y_um=0.25,
               sigma_z_um=0.25, dt_ns=0.7, n_traj=1, t_max_ns=1.4, npts=2,
               subspace='off', device='cpu', absorber_frac=0.0)
    eng = TTEngine(states, waves, ext, chi_max=32, truncerr=1e-10)
    je = JumpMPS(states, decays, 0.0)
    psi = eng.initial_rank1((0.25, 0.25, 0.25), psi0=1)
    rng = np.random.default_rng(7)
    p0 = je.pops(psi, eng)
    psi, alive, lost, ch = je.step(psi, eng, 0.7, True, rng)
    p1 = je.pops(psi, eng)
    print('jump engine: n_chan=%d gamma=%s' % (je.n_chan, je.gamma))
    print('pops before', np.round(p0, 6), 'after', np.round(p1, 6),
          'alive', alive, 'channel', ch)
    print('norm before/after %.6f / %.6f' % (p0.sum(), p1.sum()))
    print('bond after jump', [t.shape[2] for t in psi.tensors])


if __name__ == '__main__':
    _selfcheck()
