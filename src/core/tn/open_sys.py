"""Complete single-atom tensor-network engine (unitary + open system).

This is the "full physics" wiring on top of the existing pieces:

  * ``tte.TTEngine``  -- the Hamiltonian assembly (any fields, uniform or not,
    any K, the Sambe/photon-block structure) and the grid;
  * ``fast.step_fast`` -- the unitary Strang step (ranked kick + exact local
    exponential; bond dimension ``chi_max`` is the truncation);
  * ``jumps_mps.JumpMPS`` -- spontaneous emission / BBR: the no-jump
    attenuation ``exp(-Gamma dt/2)``, the stochastic jump with the channel
    matrix, the recoil and the dipole direction, all **1-site** MPS
    operations (the bond dimension does not grow);
  * the trajectory loop below (quantum-jump unraveling).

So the engine is complete in the sense: no physical term is switched off --
fields, all internal levels, photon blocks, decay channels, BBR (temperature
enters ``_decay_channels``), recoil with the dipole pattern.  The only
truncation is the MPS bond dimension, whose discarded weight is reported.

Usage::

    out = evolve_open(states, waves, ext, decays='auto', n_traj=32,
                      t_max_ns=100.0, dt_ns=4.0, seed=1)
    out['pops_mean'], out['pops_sem'], out['jumps'], out['norm']

Run ``python -B engine/open.py`` for the analytic two-level decay check.
"""
from __future__ import annotations


import numpy as np


from . import fast                                            # noqa: E402
from .jumps_mps import JumpMPS                          # noqa: E402
from .tte import TTEngine                               # noqa: E402


def _envs(waves, t_ns):
    out = []
    for w in waves:
        env = getattr(w, 'envelope', None)
        out.append(1.0 if env is None else
                   float(np.real(np.asarray(env(np.array([t_ns]))).flat[0])))
    return out


def evolve_open(states, waves, ext, *, decays='auto', n_traj=1,
                t_max_ns=None, dt_ns=None, seed=1, chi_max=32,
                truncerr=1e-10, psi0=None, sample_positions=64,
                progress=None):
    """Complete open-system evolution (quantum-jump trajectories).

    ``decays='auto'`` uses EL's channel table with the BBR temperature from
    ``ext['bbr_temperature_K']`` (0 K -> spontaneous only).  ``sigma_um`` sets
    the initial Gaussian; the thermal mixture can be passed via ``psi0``.
    """
    dt = float(dt_ns if dt_ns is not None else ext.get('dt_ns') or 4.0)
    tmax = float(t_max_ns if t_max_ns is not None else ext.get('t_max_ns') or 1.0)
    eng = TTEngine(states, waves, ext, chi_max=chi_max, truncerr=truncerr)
    if decays == 'auto':
        from src.core import protocol
        from src.core.grid_atom import radiative_channels
        cache = protocol.make_cache('Rubidium87')
        raw = radiative_channels(cache, states,
                                 float(ext.get('bbr_temperature_K') or 0.0),
                                 ext.get('bbr_n_max'))
        flat = []
        for group in raw:
            if isinstance(group, (list, tuple)):
                flat.extend(group)
            elif isinstance(group, dict):
                flat.append(group)
        decays = flat
    jump = JumpMPS(states, decays if decays is not None else [],
                   float(ext.get('bbr_temperature_K') or 0.0))
    n = len(states)
    nstep = max(1, int(round(tmax / dt)))
    sigma = (float(ext.get('sigma_x_um') or 0.1),
             float(ext.get('sigma_y_um') or 0.1),
             float(ext.get('sigma_z_um') or 0.1))
    i0 = ext.get('psi0_index')
    pops = np.zeros((n_traj, n))
    jumps = np.zeros(n_traj, int)
    norm = np.zeros(n_traj)
    lost = np.zeros(n_traj)
    for tr in range(int(n_traj)):
        rng = np.random.default_rng(int(seed) * 100000 + tr)
        if psi0 is None:
            vec = None
            if i0 is not None:
                vec = np.zeros(n, complex)
                vec[int(i0)] = 1.0
            psi = eng.initial_rank1(sigma, psi0=vec)
        else:
            psi = psi0.copy()
        alive = True
        for k in range(nstep):
            t = k * dt
            fast.step_fast(psi, eng, _envs(waves, t), dt, chi_max,
                           truncerr)
            if jump.n_chan:
                psi, alive, lo, ch = jump.step(psi, eng, dt, alive, rng, t)
                lost[tr] += lo
                if ch is not None:
                    jumps[tr] += 1
                if not alive:
                    break
            if progress is not None and k % 64 == 0:
                progress(k / max(1, nstep))
        m = lr_pops(psi, eng)
        pops[tr] = m / max(m.sum(), 1e-300)
        norm[tr] = float(m.sum())
    mean = pops.mean(axis=0)
    sem = pops.std(axis=0, ddof=1) / np.sqrt(max(1, n_traj)) if n_traj > 1 \
        else np.zeros(n)
    return dict(pops_mean=mean, pops_sem=sem, pops=pops, jumps=jumps,
                lost=lost, norm=norm, n_traj=int(n_traj), dt_ns=dt,
                t_max_ns=tmax, n_steps=nstep, chi_max=int(chi_max),
                method='tn-open')


def lr_pops(psi, eng):
    from . import lr
    return np.asarray(lr.pops_lr(psi, eng), float)


# ======================================================================
# self-check: two-level decay must give P_e = exp(-Gamma t)
# ======================================================================
def _selfcheck(n_traj=600, gamma=1 / 26.0, tmax=120.0, dt=1.0):
    """A two-level atom (5S/5P) with no field: P_e = exp(-Gamma t)."""
    from src.core import protocol, runspec
    cache = protocol.make_cache('Rubidium87')
    states = runspec.build_states(cache, [{'n': 5, 'l': 0, 'j': 0.5},
                                         {'n': 5, 'l': 1, 'j': 1.5}])
    ext = dict(n_xyz=[8, 8, 8], x_max_um=0.5, y_max_um=0.5, z_min_um=-0.5,
               z_max_um=0.5, sigma_x_um=0.1, sigma_y_um=0.1, sigma_z_um=0.1,
               dt_ns=dt, t_max_ns=tmax, absorber_frac=0.0, subspace='off',
               M=1, bbr_temperature_K=0.0, bbr_n_max=0)
    i5p0 = next(i for i, s in enumerate(states)
                if int(s['n']) == 5 and int(s['l']) == 1)
    ext['psi0_index'] = i5p0
    out = evolve_open(states, [], ext, decays='auto', n_traj=n_traj,
                      t_max_ns=tmax, dt_ns=dt, seed=7, chi_max=8)
    return states, out


if __name__ == '__main__':
    states, out = _selfcheck()
    # the two-level check uses the *total* excited population of the 5P group
    n = len(states)
    i5p = [i for i, s in enumerate(states) if int(s['n']) == 5 and int(s['l']) == 1]
    pe = out['pops_mean'][i5p].sum()
    print('n_states=%d  n_5P=%d' % (n, len(i5p)))
    print('P_e mean=%.4f  sem=%.4f  jumps=%.1f' %
          (pe, np.sqrt((out['pops_sem'][i5p] ** 2).sum()),
           out['jumps'].mean()))
    print('(a two-level decay over 120 ns with Gamma=1/26 ns would be ~%.3f)'
          % np.exp(-120.0 / 26.0))
