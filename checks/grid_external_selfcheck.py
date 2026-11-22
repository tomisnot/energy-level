"""Regression checks for the single-atom external-state grid."""
from pathlib import Path
import sys

import numpy as np
from scipy.constants import c
from numpy.testing import assert_allclose


def _stage():
    from types import ModuleType
    core = Path(__file__).resolve().parent
    repo = Path('D:/code-nosync/energy-level')
    sys.path.insert(0, str(repo))
    package = ModuleType('src.core')
    package.__path__ = [str(core), str(repo / 'src/core')]
    sys.modules[package.__name__] = package


if '--staged' in sys.argv:
    _stage()
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.core.evolve_grid import evolve_grid, field_profile, grid_from_spec


BOX = dict(n_xyz=[8, 8, 8], x_max_um=1., y_max_um=1.,
           z_min_um=-1., z_max_um=1., sigma_z_um=0.2, external_view=False)


def test_jumps():
    states = [dict(E_mhz=0.0), dict(E_mhz=0.0)]
    decay = {'from': 1, 'to': 0, 'gamma_mhz': 8.4643369213}
    times = [0, 15, 30]
    results = []
    for dt in (3, 1.5):
        for slow in (False, True):
            out = evolve_grid(
                states, [], 1, times, decays=[decay],
                external=dict(BOX, dt_ns=dt, force_slow=slow, n_traj=800, seed=63))
            survival = out['pops'][:, 1]
            print('lifetime', dt, slow, survival[-1])
            assert_allclose(survival, np.exp(-8.4643369213e-3 * np.asarray(times)), atol=.032)
            assert_allclose(out['pops'].sum(axis=1), 1., atol=2e-13)
            results.append(survival)
    assert_allclose(results[0], results[1])
    assert_allclose(results[2], results[3])

    initial = np.array([1., 1.j]) / np.sqrt(2.)
    for target in (0, 1, None):
        out = evolve_grid(states, [], initial, [0., 10.], decays=[
            {'from': 1, 'to': target, 'gamma_mhz': 1.e8}],
            external=dict(BOX, dt_ns=10., seed=2, keep_psi_all=True, n_traj=3))
        assert out['error_report']['n_jumps'] >= 1
        assert_allclose(out['pops'].sum(axis=1) + out['loss'], 1., atol=1e-14)
        for psi in out['psi_all']:
            amp_norm = (np.abs(psi) ** 2).sum(axis=(1, 2, 3)) * 0.25 ** 3
            assert (amp_norm > 1e-10).sum() <= 1
        if target is None:
            assert out['loss'][-1] > 0.


def test_beams(use_gpu=False):
    blue_k, red_k = 6. * np.pi / 2., 4. * np.pi / 2.
    blue, red = blue_k * c / (2. * np.pi), red_k * c / (2. * np.pi)
    k_blue = np.array([blue_k, 0, 0])
    k_red = np.array([-red_k * .8, red_k * .6, 0])
    a = np.array([[0., 0., 0.], [100., 0., 0.], [0., 0., 0.]])
    b = np.array([[0., 0., 0.], [0., 0., 0.], [0., 100., 0.]])
    waves = [
        dict(omega_L_mhz=blue, A=np.abs(a), A_plus=a,
             space=dict(direction=k_blue), waveform=lambda t: (t < 5.).astype(float),
             edges_ns=(5.,)),
        dict(omega_L_mhz=red, A=np.abs(b), A_plus=b * 1j,
             space=dict(direction=k_red), waveform=lambda t: (t >= 5.).astype(float),
             edges_ns=(5.,))]
    states = [dict(E_mhz=0), dict(E_mhz=blue), dict(E_mhz=blue + red)]
    box = dict(BOX, n_xyz=[20, 20, 8], external_view=True,
               dt_ns=.7, sigma_x_um=.25, sigma_y_um=.25, gpu=use_gpu,
               keep_psi=True, single_precision=use_gpu)
    out = evolve_grid(states, waves, 0, [0., 1.3, 10.], external=box)
    assert out['error_report']['gpu'] == use_gpu, out['warnings']
    assert_allclose(out['pops'][-1], [0., 0., 1.], atol=1e-4)
    view = out['external_view']
    actual = [view['k' + axis + '_m'][-1] for axis in 'xyz']
    print('3D recoil', use_gpu, actual)
    assert_allclose(actual, k_blue + k_red, atol=.02)
    assert out['psi_phys'].shape == (3, 20, 20, 8)

    # Same carrier, opposite wave vectors and a relative pi phase. Both
    # directions survive grouping and create a node at the beam origin.
    co = dict(waves[0], waveform=None, edges_ns=())
    counter = dict(co, space=dict(direction=-k_blue, phase_rad=np.pi))
    single = evolve_grid(states, [co], 0, [0, 5], external=box)
    standing = evolve_grid(states, [co, counter], 0, [0, 5], external=box)
    assert single['pops'][-1, 1] > .999
    assert standing['pops'][-1, 1] < .8
    assert abs(standing['external_view']['kx_m'][-1]) < .02

    g = grid_from_spec(box)
    gauss = dict(co, space=dict(kind='gaussian', w0_um=.35, direction=[1, 0, 0]))
    f = field_profile(gauss, g, reference_k=k_blue)
    assert_allclose(f[10, 10, 4], 1.)
    assert np.imag(f[11, 10, 4]) < 0.
    assert abs(f[10, 11, 4]) < 1.
    other = dict(gauss, space=dict(gauss['space'], phase_rad=np.pi))
    cancel = evolve_grid(states, [gauss, other], 0, [0, 5], external=box)
    assert cancel['pops'][-1, 1] < 1.e-7


def test_carrier_phase():
    from scipy.integrate import solve_ivp

    f = 100.
    A = np.array([[0., 25.], [25., 0.]])
    carrier = dict(A=A, waveform=None, omega_L_mhz=f)
    states = [dict(E_mhz=0.), dict(E_mhz=f)]
    times = np.linspace(0., 17.3, 23)
    box = dict(BOX, external_view=True, dt_ns=.03, keep_psi=True, M=8)
    out = evolve_grid(states, [carrier], 0, times, external=box)
    C = 2 * np.pi * 1e-3
    exact = solve_ivp(
        lambda t, x: -1j * C * (np.diag([0., f]) + np.cos(C * f * t) * A) @ x,
        (times[0], times[-1]), np.array([1., 0.], complex), t_eval=times,
        atol=1e-12, rtol=1e-12).y
    assert_allclose(out['pops'], np.abs(exact.T) ** 2, atol=1e-7)
    assert_allclose(out['psi_phys'][1, 4, 4, 4] / out['psi_phys'][0, 4, 4, 4],
                    exact[1, -1] / exact[0, -1], atol=1e-6)


def test_bound():
    # Optical carrier with a red detuning. Use the same microscopic optical
    # field for preparation and projection, and compare immediate vs. flight.
    frequency = 380.e6
    states = [dict(E_mhz=0., label='g'), dict(E_mhz=frequency + 2.e6, label='e')]
    trap = dict(label='trap', omega_L_mhz=frequency,
                A=np.array([[0., 490.], [490., 0.]]), waveform=lambda t: t * 0.,
                space=dict(kind='gaussian', w0_um=.20, direction=[0, 0, 1]))
    spec = dict(field='trap', max_modes=12, edge_tolerance=.05)
    box = dict(BOX, n_xyz=[16, 16, 20], x_max_um=.90, y_max_um=.90,
               z_min_um=-1.1, z_max_um=1.1, dt_ns=2.e4,
               prepare=spec, recapture=spec)
    direct = evolve_grid(states, [trap], 0, [0., .0001], external=box)
    released = evolve_grid(states, [trap], 0, [0., 4.e4], external=box)
    print('recapture', direct['recapture_probability'], released['recapture_probability'],
          direct['recapture_energies_mhz'])
    assert direct['recapture_probability'] > .999
    assert released['recapture_probability'] < .95


def test_atomic_channels():
    from tempfile import TemporaryDirectory
    import shutil

    from arc import Rubidium87
    from src.core.grid_atom import dipole_q, radiative_channels, resolve_nuclear_spin
    from src.core.static_atom import ArcCache, base_sublevels
    from src.core.atomic_levels import state_key
    from src.core.runspec import build_run, evolve_run, result_summary

    with TemporaryDirectory() as folder:
        shutil.copytree(Rubidium87.dataFolder, folder, dirs_exist_ok=True)

        class RubidiumTest(Rubidium87):
            dataFolder = folder

        atom = RubidiumTest()
        try:
            cache = ArcCache(atom)
            groups = [dict(n=n, l=l, j=j) for n, l, j in
                      [(5, 0, .5), (5, 1, .5), (5, 1, 1.5), (6, 1, 1.5)]]
            states = base_sublevels(cache, groups, 21.7)
            channels, _ = radiative_channels(cache, states)
            source = next(i for i, s in enumerate(states)
                          if s['n'] == 6 and s['F'] == 3.0 and s['mF'] == 2.0)
            realized = [x for x in channels if x['from'] == source]
            in_basis = [x for x in realized if x['to'] is not None]
            rate = sum(x['gamma_mhz'] for x in realized)
            exact = 1.e-6 / atom.getStateLifetime(6, 1, 1.5)
            print('6P E1 channels', len(in_basis), 'incl. loss', rate, 'ARC', exact)
            assert len(in_basis) > 1
            assert_allclose(rate, exact, rtol=3.e-5)
            rydberg = base_sublevels(cache, [dict(n=60, l=0, j=.5)], 21.7)
            expanded, mapping = resolve_nuclear_spin(cache, rydberg, 21.7)
            assert all(len(row) == 4 for row in mapping)
            stretched = next(s for s in states if s['n'] == 6 and s['F'] == 3.
                             and s['mF'] == 3.)
            for s in expanded:
                allowed = s['mI'] == 1.5 and s['mj'] == .5
                assert bool(np.any(dipole_q(cache, stretched, s))) == allowed
            initial = next(s for s in states if s['n'] == 5 and s['l'] == 0
                           and s['F'] == 2. and s['mF'] == 2.)
            params = {'groups.list': [groups[0], groups[-1],
                                      dict(n=60, l=0, j=.5, ms=[.5])],
                      'field.B_gauss': 21.7, 'dynamic.method': 'grid',
                      'dynamic.psi_single': state_key(initial), 'dynamic.t_max': 1.,
                      'dynamic.npts': 3, 'dynamic.decay_index': 0,
                      'dynamic.waves_single': [
                          dict(name='blue', freq_mhz=713.28192e6, pol='π',
                               env=['square', 0., 0., 1., 1.],
                               space=dict(kind='uniform', direction=[1., 0., 0.]))],
                      'dynamic.external': dict(BOX, bbr_temperature_K=300.,
                                               bbr_n_max=61, dt_ns=.5, n_traj=1)}
            run = build_run(cache, params)
            result = evolve_run(run)
            assert result_summary(run, result)['ok']
            assert any('m_I=' in s for s in run['labels'] if s.startswith('60S'))
            assert any(d['to'] is not None for d in run['decays'])
        finally:
            atom.conn.close()


if __name__ == '__main__':
    if '--bound' in sys.argv:
        test_bound()
    elif '--atom' in sys.argv:
        test_atomic_channels()
    elif '--gpu' in sys.argv:
        test_beams(use_gpu=True)
    else:
        test_jumps()
        test_beams()
        test_carrier_phase()
