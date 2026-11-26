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

# 本自检**固定**对照归档引擎（见 archive/README.md）：这些基线数字由它产生，
# 生产引擎是 src/core/grid2（torch）；这里换引擎会让基线失去意义。
from archive.evolve_grid_legacy import evolve_grid
from src.core.grid_geometry import field_profile, grid_from_spec


BOX = dict(n_xyz=[8, 8, 8], x_max_um=1., y_max_um=1.,
           z_min_um=-1., z_max_um=1., sigma_z_um=0.2, external_view=False)


def test_jumps(subspace='off'):
    states = [dict(E_mhz=0.0), dict(E_mhz=0.0)]
    decay = {'from': 1, 'to': 0, 'gamma_mhz': 8.4643369213}
    times = [0, 15, 30]
    results = []
    for dt in (3, 1.5):
        for slow in (False, True):
            out = evolve_grid(
                states, [], 1, times, decays=[decay],
                external=dict(BOX, dt_ns=dt, force_slow=slow, n_traj=800, seed=63,
                              subspace=subspace))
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
            external=dict(BOX, dt_ns=10., seed=2, keep_psi_all=True, n_traj=3,
                          subspace=subspace))
        assert out['error_report']['n_jumps'] >= 1
        assert_allclose(out['pops'].sum(axis=1) + out['loss'], 1., atol=1e-14)
        for psi in out['psi_all']:
            amp_norm = (np.abs(psi) ** 2).sum(axis=(1, 2, 3)) * 0.25 ** 3
            assert (amp_norm > 1e-10).sum() <= 1
        if target is None:
            assert out['loss'][-1] > 0.


def test_beams(use_gpu=False, subspace='off'):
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
               keep_psi=True, single_precision=use_gpu, subspace=subspace)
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


def test_carrier_phase(subspace='off'):
    from scipy.integrate import solve_ivp

    f = 100.
    A = np.array([[0., 25.], [25., 0.]])
    carrier = dict(A=A, waveform=None, omega_L_mhz=f)
    states = [dict(E_mhz=0.), dict(E_mhz=f)]
    times = np.linspace(0., 17.3, 23)
    box = dict(BOX, external_view=True, dt_ns=.03, keep_psi=True, M=8, subspace=subspace)
    out = evolve_grid(states, [carrier], 0, times, external=box)
    C = 2 * np.pi * 1e-3
    exact = solve_ivp(
        lambda t, x: -1j * C * (np.diag([0., f]) + np.cos(C * f * t) * A) @ x,
        (times[0], times[-1]), np.array([1., 0.], complex), t_eval=times,
        atol=1e-12, rtol=1e-12).y
    assert_allclose(out['pops'], np.abs(exact.T) ** 2, atol=1e-7)
    assert_allclose(out['psi_phys'][1, 4, 4, 4] / out['psi_phys'][0, 4, 4, 4],
                    exact[1, -1] / exact[0, -1], atol=1e-6)


def test_subspace_jump(use_gpu=False):
    frequency = 20.e6
    states = [dict(E_mhz=e) for e in (0., frequency, 0., frequency)]
    a = np.zeros((4, 4), complex)
    a[3, 2] = 100j
    pulse = dict(omega_L_mhz=frequency, A=np.abs(a), A_plus=a,
                 waveform=lambda t: (t >= 1).astype(float), edges_ns=(1.,))
    decay = dict(gamma_mhz=1.e6, q=0, **{'from': 1, 'to': 2})
    t = [0., 1., 6.]
    box = dict(BOX, dt_ns=1., M=1, seed=19, keep_psi=True,
               external_view=True, gpu=use_gpu, single_precision=use_gpu)
    tol = 2.e-6 if use_gpu else 2.e-10
    for slow in (False, True):
        dense = evolve_grid(states, [pulse], 1, t, decays=[decay],
                            external=dict(box, force_slow=slow))
        compact = evolve_grid(states, [pulse], 1, t, decays=[decay],
                              external=dict(box, force_slow=slow, subspace='exact'))
        report = compact['error_report']
        assert report['gpu'] == use_gpu, compact['warnings']
        assert report['n_jumps'] == 1
        assert report['max_active_channels'] == report['max_block_dim'] == 2
        assert_allclose(compact['pops'][1], [0., 0., 1., 0.], atol=tol)
        assert compact['pops'][-1, 3] > .999
        for key in ('pops', 'psi_phys', 'loss'):
            assert_allclose(compact[key], dense[key], atol=tol, rtol=0)
        assert_allclose(compact['external_view']['kz_marg'],
                        dense['external_view']['kz_marg'], atol=tol, rtol=0)


def test_grid_diagnostics(use_gpu=False):
    states = [dict(E_mhz=float(i) * 200) for i in range(6)]
    initial = np.array([0, 1j, 0, 0, 0, 2]) / np.sqrt(5)
    options = dict(BOX, n_xyz=[8, 10, 12], x0_um=.1, z0_um=.2,
                   k0_xyz_per_um=[3., -1., 2.], dt_ns=1., keep_psi=True,
                   gpu=use_gpu, single_precision=use_gpu, subspace='exact',
                   external_view=True)
    out = evolve_grid(states, [], initial, [0., 1.], external=options)
    assert out['error_report']['gpu'] == use_gpu, out['warnings']
    assert out['error_report']['max_active_channels'] == 2
    assert out['psi_phys'].shape == (6, 8, 10, 12)
    assert not np.any(out['psi_phys'][[0, 2, 3, 4]])

    grid = grid_from_spec(options)
    wave = out['psi_phys'].astype(complex)
    density = abs(wave) ** 2
    rho = density.sum(axis=0)
    spectrum = (abs(np.fft.fftn(wave, axes=(1, 2, 3))) ** 2).sum(axis=0)
    spectrum /= spectrum.sum()
    kx, ky, kz = (grid['k' + axis] for axis in 'xyz')
    k2 = sum(axis ** 2 for axis in np.ix_(kx, ky, kz))
    dv = grid['dv']
    view, obs = out['external_view'], out['observables']
    tol = 2.e-6 if use_gpu else 2.e-12
    assert_allclose(out['pops'][-1], density.sum(axis=(1, 2, 3)) * dv, atol=tol)
    assert_allclose(out['pops_err'], 0)
    assert_allclose(view['slice'][-1], rho.sum(axis=1).T * dv, atol=tol)
    assert_allclose(view['slice_yz'][-1], rho.sum(axis=0).T * dv, atol=tol)
    assert_allclose(view['slice_xy'][-1], rho.sum(axis=2).T * dv, atol=tol)
    assert_allclose(view['kz_marg'][-1], np.fft.fftshift(spectrum.sum(axis=(0, 1))),
                    atol=tol)
    assert_allclose(view['kperp'][-1].sum(), 1, atol=tol)
    assert_allclose(obs['k2_mean_per_um2'][-1], (spectrum * k2).sum(), atol=tol)
    assert_allclose(obs['z_mean_um'][-1], (rho * grid['z']).sum() * dv, atol=tol)

    options['external_view'] = False
    light = evolve_grid(states, [], initial, [0., 1.], external=options)
    assert light['external_view'] is None
    for key, value in obs.items():
        assert_allclose(light['observables'][key], value, atol=tol)


def test_detector(use_gpu=False):
    states = [dict(E_mhz=0., label='g'), dict(E_mhz=32., label='e'),
              dict(E_mhz=98., label='other')]
    initial = np.array([1., 2j, 0.]) / np.sqrt(5)
    region = [[-.5, .25], None, [.0, .5]]
    spec = dict(region_um=region, state_labels=['e'])
    readout = dict(source='detector', bright_if_event=.9, bright_if_no_event=.08)
    options = dict(BOX, n_xyz=[8, 10, 12], x0_um=-.2, z0_um=.15,
                   detector=spec, calibrated_readout=readout, keep_psi=True, gpu=use_gpu)
    grid = grid_from_spec(options)
    for subspace in ('off', 'exact'):
        result = evolve_grid(states, [], initial, [0., 12.], external=dict(
            options, subspace=subspace))
        assert result['error_report']['gpu'] == use_gpu, result['warnings']
        wave = result['psi_phys']
        rho = abs(wave) ** 2
        mask_x = (grid['x'] >= -.5) & (grid['x'] < .25)
        mask_z = (grid['z'] >= .0) & (grid['z'] < .5)
        expected = rho[1, mask_x][:, :, mask_z].sum() / rho.sum()
        assert_allclose(result['detector']['probability'][-1], expected,
                        atol=3e-7, rtol=0)
        assert result['detector']['stderr'] is None
        calibrated = result['calibrated_readout']
        assert_allclose(calibrated['event_probability'], result['detector']['probability'])
        assert_allclose(calibrated['bright_probability'], .08 + .82 * calibrated['event_probability'])
        assert calibrated['bright_stderr'] is None
        lost = evolve_grid(states, [], 1, [0., 1.],
                           external=dict(options, subspace=subspace, n_traj=3, dt_ns=1.),
                           decays=[{'from': 1, 'to': None, 'gamma_mhz': 1e6}])
        assert lost['loss'][-1] == 1
        assert lost['detector']['probability'][1] == lost['detector']['stderr'][1] == 0
        assert_allclose(lost['calibrated_readout']['bright_probability'][1], .08)
        assert lost['calibrated_readout']['bright_stderr'][1] == 0
    with np.testing.assert_raises_regex(ValueError, '超出计算盒'):
        evolve_grid(states, [], 0, [0., 1.], external=dict(
            options, detector=dict(region_um=[[-2, 2], None, None])))
    with np.testing.assert_raises_regex(ValueError, '需要配置 dynamic.external.detector'):
        evolve_grid(states, [], 0, [0., 1.], external=dict(options, detector=None))
    with np.testing.assert_raises_regex(ValueError, 'bright_if_event'):
        evolve_grid(states, [], 0, [0., 1.], external=dict(
            options, calibrated_readout=dict(readout, bright_if_event=np.nan)))


def test_fluorescence(use_gpu=False, subspace='off'):
    from unittest.mock import patch
    from src.core import evolve_grid as grid_engine
    from src.core.grid_fluorescence import GridFluorescence

    states = [dict(E_mhz=150.*i, label=label) for i, label in enumerate(('g', 'e', 'upper'))]
    decays = [{'from': 2, 'to': 1, 'gamma_mhz': 1e6, 'q': 0},
              {'from': 1, 'to': 0, 'gamma_mhz': 1e6, 'q': 1}]
    box = dict(BOX, dt_ns=1., n_traj=3, seed=19, keep_psi=True,
               subspace=subspace, gpu=use_gpu)
    times = [0., 1., 2.]
    spec = dict(window_ns=[0., 2.], efficiency=.25, count_threshold=2,
                transitions=[['upper', 'e'], ['e', 'g']])
    baseline = evolve_grid(states, [], 2, times, external=box, decays=decays)
    result = evolve_grid(states, [], 2, times,
                         external=dict(box, fluorescence=spec), decays=decays)
    assert result['error_report']['gpu'] == use_gpu, result['warnings']
    assert result['error_report']['n_jumps'] == 6
    for key in ('pops', 'loss', 'psi_phys'):
        np.testing.assert_array_equal(result[key], baseline[key])
    counted = result['fluorescence']
    assert_allclose([counted['bright_probability'], counted['mean_counts'],
                     counted['count_variance'], counted['bright_stderr']],
                    [.0625, .5, .375, 0.], rtol=0, atol=1e-14)
    gated = evolve_grid(states, [], 2, times, decays=decays, external=dict(
        box, fluorescence=dict(spec, window_ns=[1., 2.])))['fluorescence']
    assert_allclose([gated['bright_probability'], gated['mean_counts']], [0., .25])
    selected = evolve_grid(states, [], 2, times, decays=decays, external=dict(
        box, fluorescence=dict(spec, transitions=[['upper', 'e']],
                               count_threshold=1)))['fluorescence']
    assert_allclose([selected['bright_probability'], selected['mean_counts']], [.25, .25])

    spec = dict(window_ns=[0., 2.], efficiency=1.,
                cone=dict(axis=[0, 0, 1], half_angle_deg=30.))
    with patch.object(grid_engine, '_recoil_direction', side_effect=[
            np.array([0., 0., 1.]), np.array([0., 0., -1.])]):
        result = evolve_grid(states, [], 2, times, decays=decays,
                             external=dict(box, n_traj=1, fluorescence=spec))
    assert_allclose(result['fluorescence']['mean_counts'], 1.)
    assert_allclose(result['fluorescence']['bright_probability'], 1.)

    loss = {'from': 1, 'to': None, 'gamma_mhz': 1e6}
    lost = evolve_grid(states, [], 2, times, decays=[decays[0], loss], external=dict(
        box, fluorescence=dict(window_ns=[0., 2.], efficiency=.25)))
    result = lost['fluorescence']
    assert_allclose([lost['loss'][-1], result['bright_probability'],
                     result['unresolved_loss_probability'],
                     result['bright_upper_from_unresolved_loss']], [1., .25, 1., 1.])

    spontaneous = []
    _, channels = grid_engine._decay_channels(decays[:1], states, 300.,
                                              spontaneous_rates=spontaneous)
    rr = GridFluorescence(dict(window_ns=times[::2], efficiency=1.),
                          states, times, channels, spontaneous)
    rr.start_trajectory()
    direction = np.array([0., 0., 1.])
    rr.emitted(0, 1., direction)
    rr.emitted(1, 2., direction)
    rr.finish_trajectory()
    fraction = decays[0]['gamma_mhz'] / channels[0][2]
    assert 0 < fraction < 1
    assert_allclose(rr.result()['mean_counts'], fraction)
    with np.testing.assert_raises_regex(ValueError, 'fluorescence.efficiency'):
        GridFluorescence(dict(window_ns=times[::2], efficiency=None), states,
                         times, channels, spontaneous)
    with np.testing.assert_raises_regex(ValueError, '未找到解析的自发辐射跃迁'):
        evolve_grid(states, [], 2, times, decays=decays, external=dict(
            box, fluorescence=dict(window_ns=[0., 2.], efficiency=1.,
                                    transitions=[['g', 'e']])))


def test_bound(subspace='off'):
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
               prepare=spec, recapture=spec, subspace=subspace)
    direct = evolve_grid(states, [trap], 0, [0., .0001], external=box)
    released = evolve_grid(states, [trap], 0, [0., 4.e4], external=dict(
        box, calibrated_readout=dict(source='recapture', bright_if_event=.9)))
    print('recapture', direct['recapture_probability'], released['recapture_probability'],
          direct['recapture_energies_mhz'])
    assert direct['recapture_probability'] > .999
    assert released['recapture_probability'] < .95
    calibrated = released['calibrated_readout']
    assert calibrated['event_probability'] == released['recapture_probability']
    assert calibrated['bright_probability'] == .9 * released['recapture_probability']
    assert calibrated['bright_stderr'] is None

    accelerated = evolve_grid(states, [trap], 0, [0., 4.e4], external=dict(
        box, recapture=dict(spec, max_modes=1, projector=dict(orders=[16, 32, 64], tolerance=1e-5))))
    estimates = accelerated['recapture_projection']
    assert estimates['gram_error'] > 0.
    assert estimates['lower'] <= released['recapture_probability'] <= estimates['upper']
    assert_allclose(accelerated['recapture_probability'], released['recapture_probability'],
                    rtol=0., atol=1e-6)
    assert not len(accelerated['recapture_energies_mhz'])
    assert accelerated['error_report']['bound_readout'][-1]['method'] == 'lanczos_projector'


def test_bound_coupled_complement(subspace='off'):
    frequency = 380.e6
    states = [dict(E_mhz=e, label=label) for e, label in
              [(0., 'g'), (frequency + 2.e6, 'e'), (frequency + 9.e6, 'h')]]
    trap = dict(label='trap', omega_L_mhz=frequency,
                A=np.array([[0., 490., 0.], [490., 0., 50.], [0., 50., 0.]]),
                waveform=lambda t: t * 0.,
                space=dict(kind='gaussian', w0_um=.20, direction=[0, 0, 1]))
    spec = dict(field='trap', max_modes=16, edge_tolerance=.2)
    box = dict(BOX, n_xyz=[10, 10, 12], x_max_um=.9, y_max_um=.9,
               z_min_um=-1.1, z_max_um=1.1, dt_ns=2.e4, prepare=spec, recapture=spec,
               subspace=subspace)
    result = evolve_grid(states, [trap], 0, [0., 200.], external=box)
    assert len(result['recapture_energies_mhz']) == 6
    assert_allclose(result['recapture_probability'], .99992624, rtol=0, atol=2e-7)


def test_bound_subspace():
    from archive.evolve_grid_legacy import _assemble_grid_fields
    from src.core.evolve_util import CONV
    from src.core.grid_bound import bound_modes, laboratory_modes
    from src.core.grid_bound_modes import TrapBasis

    carrier = 380.e6
    grid = grid_from_spec(dict(BOX, n_xyz=[10, 10, 12], x_max_um=.9, y_max_um=.9,
                               z_min_um=-1.1, z_max_um=1.1))
    trap = dict(label='trap', omega_L_mhz=carrier,
                A=np.array([[0., 490., 0., 0.], [490., 0., 50., 0.],
                            [0., 50., 0., 0.], [0., 0., 0., 0.]]),
                waveform=lambda t: t*0.,
                space=dict(kind='gaussian', w0_um=.20, direction=[0, 0, 1]))
    energies = np.array([0., carrier + 2.e6, carrier + 9.e6, -.01])
    geo, shifts, dense = _assemble_grid_fields([trap], energies, dict(M=1), grid)
    _, _, sparse = _assemble_grid_fields([trap], energies, dict(M=1), grid, compact=True)
    channel = geo['p_center'] * len(energies)
    opts = dict(max_modes=16, edge_tolerance=.2)
    full_report, compact_report = {}, {}
    levels, modes = bound_modes(grid, geo, shifts, dense, channel, 1.,
                                report=full_report, **opts)
    compact_levels, compact_modes = bound_modes(
        grid, geo, shifts, sparse, channel, 1., compact=True, report=compact_report, **opts)
    assert 0 < len(levels)
    assert len(compact_modes.columns) < geo['dim']
    assert_allclose(levels, compact_levels, rtol=0, atol=2e-12)
    assert_allclose(modes[..., compact_modes.columns], compact_modes.vectors, rtol=0, atol=2e-9)
    assert_allclose(full_report['edge_weights'], compact_report['edge_weights'], rtol=0, atol=2e-12)

    tv = 137.0
    lab = laboratory_modes(modes.copy(), geo, shifts, grid, tv, len(energies))
    basis = TrapBasis([compact_modes], geo, shifts, grid, tv, len(energies))
    ids, wave = basis.sample(0)
    assert_allclose(lab[0][..., ids], wave, rtol=0, atol=2e-9)
    assert_allclose(basis.overlaps(lab[0], np.arange(len(energies))), np.eye(len(lab))[0],
                    rtol=0, atol=2e-10)

    tight = max(1e-8, 1.1 * CONV * 200 * max(compact_report['mode_residual_mhz']))
    for tolerance, dimension, expansions in [(1e-4, 1, 0), (tight, len(compact_modes.columns), 1)]:
        report = {}
        approx_levels, approx_modes = bound_modes(
            grid, geo, shifts, sparse, channel, 1., compact=True, report=report,
            reduction=dict(tolerance=tolerance, window_ns=200.), **opts)
        assert report['accepted_dimension'] == dimension
        assert report['expansions'] == expansions
        residual_integral = CONV * 200 * max(report['mode_residual_mhz'])
        assert residual_integral <= tolerance
        assert_allclose(report['residual_integral'], residual_integral, rtol=1e-13)
        assert_allclose(approx_levels, levels, atol=2e-9 if expansions == 0 else 2e-12,
                        rtol=0)
        if expansions == 0:
            approximate = TrapBasis([approx_modes], geo, shifts, grid, tv, len(energies))
            overlap = approximate.overlaps(lab[0], np.arange(len(energies)))
            assert abs(overlap[0])**2 > 1 - 1e-9

    spec = dict(field='trap', reduction=dict(tolerance=1e-4, window_ns=200.), **opts)
    box = dict(BOX, n_xyz=[10, 10, 12], x_max_um=.9, y_max_um=.9,
               z_min_um=-1.1, z_max_um=1.1, prepare=spec, recapture=spec,
               dt_ns=200., subspace='exact')
    result = evolve_grid([dict(E_mhz=e) for e in energies], [trap], 0, [0., 200.],
                         external=box)
    reports = result['error_report']['bound_readout']
    assert [row['stage'] for row in reports] == ['prepare', 'recapture']
    assert all(row['method'] == 'local_schur' for row in reports)
    assert_allclose(result['recapture_energies_mhz'], levels, atol=2e-9, rtol=0)

    detuned = energies.copy()
    detuned[1] = carrier - 1e6
    bad_geo, bad_shifts, bad_ops = _assemble_grid_fields([trap], detuned, dict(M=1), grid)
    with np.testing.assert_raises_regex(ValueError, '开放通道'):
        bound_modes(grid, bad_geo, bad_shifts, bad_ops, channel, 1., **opts)

    trap['A'][1, 3] = trap['A'][3, 1] = 50
    geo, shifts, connected = _assemble_grid_fields([trap], energies, dict(M=1), grid,
                                                   compact=True)
    with np.testing.assert_raises_regex(ValueError, '连通补空间'):
        bound_modes(grid, geo, shifts, connected, channel, 1., compact=True, **opts)


def test_bound_shared_component():
    from scipy.fft import dst
    from archive.evolve_grid_legacy import _assemble_grid_fields
    from src.core.grid_bound import _bound_partition
    from src.core.grid_subspace import ReachableBlocks

    # Coupling between opposite sides of Q need not close the target window.
    thresholds = np.array([0., -.08, 100.])
    fields = np.array([[0., 0., .5], [0., 0., .8], [.5, .8, 0.]])
    _, dim, shift, _, lower, upper, _ = _bound_partition(thresholds, fields, [0],
                                                        np.array([.001, .02]))
    values = np.linalg.eigvalsh(np.diag(thresholds + .001) + fields)
    assert dim == 1 and values[0] < lower < shift < values[1] < 0. < upper

    carrier = 380.e6
    energies = np.array([0., .0015, carrier + .008, carrier + 10.])
    states = [dict(label=label, E_mhz=energy)
              for label, energy in zip(('g0', 'g1', 'e', 'far'), energies)]
    coupling = np.zeros((4, 4))
    coupling[2:, :2] = [[.03, .024], [.1, .06]]
    trap = dict(label='trap', omega_L_mhz=carrier, A=coupling, A_plus=coupling,
                waveform=lambda t: t * 0.,
                space=dict(kind='gaussian', w0_um=.33, direction=[0, 0, 1]))
    recapture = dict(field='trap', state_labels=['g0'], max_modes=60, edge_tolerance=.8)
    box = dict(BOX, x_max_um=.9, y_max_um=.9, z_min_um=-.9, z_max_um=.9,
               M=1, subspace='exact', keep_psi=True)
    times = [0., 300.]
    initial = np.array([1., 1j, 0., 0.]) / np.sqrt(2.)
    modes = evolve_grid(states, [trap], initial, times, external=dict(box, recapture=recapture))
    selected = dict(recapture, state_labels=['g0', 'g1'],
                    projector=dict(orders=[48, 96], tolerance=1e-4))
    projected = evolve_grid(states, [trap], initial, times, external=dict(box, recapture=selected))
    assert len(projected['error_report']['bound_readout']) == 1
    for result in (modes, projected):
        report = result['error_report']['bound_readout'][0]
        assert report['primary_dimension'] == 3
        assert report['accepted_dimension'] == report['connected_channels'] == 4

    grid = grid_from_spec(box)
    geometry, shifts, ops = _assemble_grid_fields([trap], energies, dict(M=1), grid, compact=True)
    center = geometry['p_center'] * len(states)
    columns, _ = ReachableBlocks(ops, geometry['dim']).close([center], (0,))
    dim = len(columns)
    interior = np.ix_(*(grid[a][1:] for a in 'xyz'))
    lengths = tuple(grid['n' + a] - 1 for a in 'xyz')
    sines = [dst(np.eye(count), type=1, norm='ortho', axis=0) for count in lengths]
    transform = np.kron(np.kron(sines[0], sines[1]), sines[2])
    k_axes = np.ix_(*(np.pi * np.arange(1, grid['n' + a]) / (grid['n' + a] * grid['d' + a])
                      for a in 'xyz'))
    kinetic = grid['kinetic_coefficient'] * sum(axis**2 for axis in k_axes)
    t_matrix = (transform.T * kinetic.ravel()) @ transform
    size = kinetic.size
    hamiltonian = np.zeros((size * dim, size * dim), complex)
    raising = ops[0][1][columns][:, columns].toarray()
    profile = ops[0][2][1:, 1:, 1:].ravel()
    phases = []
    for i, channel in enumerate(columns):
        gauge = np.exp(1j * sum(axis * k for axis, k in zip(interior, shifts[channel])))
        phases.append(gauge.ravel())
        hamiltonian[i::dim, i::dim] = phases[-1].conj()[:, None] * t_matrix * phases[-1]
        hamiltonian[i::dim, i::dim] += geometry['diag'][channel] * np.eye(size)
        for j in range(dim):
            hamiltonian[i::dim, j::dim] += np.diag(
                profile * raising[i, j] + profile.conj() * raising[j, i].conj())
    values, vectors = np.linalg.eigh(hamiltonian)
    bound = values < 0.
    assert_allclose(modes['recapture_energies_mhz'], values[bound], atol=5e-10, rtol=0.)
    phys = modes['psi_phys'][:, 1:, 1:, 1:]
    probe = np.column_stack([phys[channel % len(states)].ravel() * phase.conj()
                             for channel, phase in zip(columns, phases)])
    probability = np.linalg.norm(vectors[:, bound].conj().T @ probe.ravel())**2 * grid['dv']
    assert_allclose([modes['recapture_probability'], projected['recapture_probability']],
                    probability, atol=2e-8, rtol=0.)


def test_bound_far_schur():
    """远失谐补空间的解析 Schur 消去（`inverse_mode="schur_far"`）对拍。

    真实 840 nm 阱的结构是同型的：near 只剩基态流形，5P 全部在 far（20–357 THz
    之外）。这里把两个上侧态都放到载频 +27.23 THz，于是 dim=4、near=2/far=2，
    显式束缚模可以秒级给出独立真值。
    """
    carrier = 380.e6
    detune = 27.23e6
    energies = np.array([0., .0015, carrier + detune + .008, carrier + detune + 10.])
    states = [dict(label=label, E_mhz=energy)
              for label, energy in zip(('g0', 'g1', 'e', 'far'), energies)]
    coupling = np.zeros((4, 4))
    coupling[2:, :2] = [[150., 120.], [700., 420.]]
    trap = dict(label='trap', omega_L_mhz=carrier, A=coupling, A_plus=coupling,
                waveform=lambda t: t * 0.,
                space=dict(kind='gaussian', w0_um=.33, direction=[0, 0, 1]))
    recapture = dict(field='trap', state_labels=['g0'], max_modes=60, edge_tolerance=.8)
    box = dict(BOX, x_max_um=.9, y_max_um=.9, z_min_um=-.9, z_max_um=.9,
               M=1, subspace='exact', keep_psi=True)
    initial = np.array([1., 1j, 0., 0.]) / np.sqrt(2.)
    times = [0., 300.]
    projected = dict(recapture, state_labels=['g0', 'g1'],
                     projector=dict(orders=[48, 96], tolerance=1e-4))
    explicit = evolve_grid(states, [trap], initial, times,
                           external=dict(box, recapture=recapture))
    reference = evolve_grid(states, [trap], initial, times,
                            external=dict(box, recapture=projected))
    reduced = evolve_grid(states, [trap], initial, times,
                          external=dict(box, recapture=projected,
                                        inverse_mode='schur_far'))
    report = reduced['error_report']['bound_readout'][0]
    assert report['inverse'] == 'schur_far'
    assert report['near_channels'] == 2 and report['far_channels'] == 2
    assert report['far_neglected_ratio'] < 1e-3   # measured ~3e-5..1e-4; 1e-6 was over-strict
    assert report['inverse_basis'] == 'sine'
    assert_allclose([reference['recapture_probability'],
                     reduced['recapture_probability'],
                     explicit['recapture_probability']],
                    explicit['recapture_probability'], atol=1e-9, rtol=0.)
    assert len(explicit['recapture_energies_mhz']) > 0


def test_spectral_projector(backend='cpu'):
    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import LinearOperator
    from src.core.spectral_projector import estimate_projector

    rng = np.random.default_rng(19)
    dim = 16
    thresholds = np.array([-.2, .05, .2])
    vectors = rng.normal(size=(dim, 3)) + 1j * rng.normal(size=(dim, 3))
    vectors[:, -1] = 0
    diagonal = np.diag(np.linspace(-2, 2, dim))
    for coupling in (-.3, -.3j):
        upper = np.diag(np.full(dim - 1, coupling), 1)
        operator = diagonal + upper + upper.conj().T
        result, norms, bounds = estimate_projector(csr_matrix(operator), vectors, [8, dim],
                                                   thresholds, backend=backend, return_bounds=True)
        energies, modes = np.linalg.eigh(operator)
        weights = np.abs(modes.conj().T @ vectors[:, :2]) ** 2
        probabilities = (energies < thresholds[:, None]) @ weights
        reference = probabilities / norms[:2]
        assert_allclose(result[dim][:, :2], reference, atol=2e-12, rtol=0)
        for lower, upper in bounds.values():
            assert np.all(lower[:, :2] <= reference + 2e-12)
            assert np.all(upper[:, :2] >= reference - 2e-12)
        assert_allclose(norms, (np.abs(vectors) ** 2).sum(axis=0))
        assert_allclose(result[dim][:, 2], 0.)
    if backend == 'cpu':
        identity = LinearOperator((dim, dim), matvec=lambda x: x, dtype=float)
        result, _ = estimate_projector(identity, vectors[:, :1], [2], [.5, 1.5],
                                       backend=backend)
        assert_allclose(result[2][:, 0], [0., 1.])


def test_native_bound_projection(cache, subspace):
    from src.core.runspec import build_run, evolve_run, result_summary

    recapture = dict(field='trap', max_modes=28, edge_tolerance=.2)
    params = {'groups.list': [dict(n=5, l=0, j=.5, Fs=[[2, 2]]),
                              dict(n=5, l=1, j=.5, Fs=[[2, 2]]),
                              dict(n=5, l=1, j=1.5, Fs=[[2, 2], [3, 2]])],
              'field.B_gauss': 0., 'dynamic.method': 'grid',
              'dynamic.psi_single': ['F', 5, 0, .5, 2],
              'dynamic.t_max': 12000., 'dynamic.npts': 2, 'dynamic.decay_index': 1,
              'dynamic.waves_single': [dict(
                  name='trap', freq_mhz=c / .84, pol='π', intensity=3e5,
                  env=['square', 30000., 0., 1., 31000.],
                  space=dict(kind='gaussian', direction=[1, 0, 0], w0_um=.2))],
              'dynamic.external': dict(BOX, n_xyz=[12, 12, 14], x_max_um=.9, y_max_um=.9,
                                       z_min_um=-1.1, z_max_um=1.1, sigma_z_um=.16,
                                       M=1, subspace=subspace, recapture=recapture)}
    reference = evolve_run(build_run(cache, params))
    recapture['projector'] = dict(orders=[16, 32, 64], tolerance=1e-4)
    run = build_run(cache, params)
    result = evolve_run(run)
    summary = result_summary(run, result)
    report = summary['recapture_projection']
    block = summary['bound_readout'][0]
    assert block['accepted_dimension'] == block['connected_channels'] > 1
    assert summary['recapture_n_bound'] is None
    assert report['absolute_error'] <= report['tolerance']
    assert len(reference['recapture_energies_mhz']) > 0
    assert 0 < reference['recapture_probability'] < 1
    assert_allclose(summary['recapture_probability'], reference['recapture_probability'],
                    atol=1e-7, rtol=0.)
    assert result['data_schema']['quantities']['recapture_projection.absolute_error']['axes'] == []
    recapture['projector'] = dict(orders=[2], tolerance=1e-10)
    with np.testing.assert_raises_regex(ValueError, '超出误差预算'):
        evolve_run(build_run(cache, params))


def test_atomic_channels(subspace='off'):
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
                                               bbr_n_max=61, dt_ns=.5, n_traj=1,
                                               subspace=subspace,
                                               detector=dict(region_um=[None] * 3),
                                               calibrated_readout=dict(source='detector',
                                                                       bright_if_event=.9),
                                               fluorescence=dict(window_ns=[0., 1.],
                                                                 efficiency=.1))}
            run = build_run(cache, params)
            result = evolve_run(run)
            summary = result_summary(run, result)
            assert summary['ok']
            assert_allclose(summary['detector']['probability'], 1. - result['loss'][-1])
            assert result['data_schema']['quantities']['detector.probability']['axes'] == ['time']
            assert 0 <= summary['fluorescence']['bright_probability'] <= 1
            assert 'fluorescence.mean_counts' in result['data_schema']['quantities']
            assert_allclose(summary['calibrated_readout']['bright_probability'],
                            .9 * summary['detector']['probability'])
            assert summary['calibrated_readout']['time_ns'] == 1.
            assert result['data_schema']['quantities'][
                'calibrated_readout.bright_probability']['axes'] == ['time']
            assert result['error_report'].get('subspace', 'off') == subspace
            assert any('m_I=' in s for s in run['labels'] if s.startswith('60S'))
            assert any(d['to'] is not None for d in run['decays'])

            params.update({'groups.list': [dict(groups[0], Fs=[[2., 2.]])],
                           'dynamic.decay_index': 1,
                           'dynamic.waves_single': [dict(
                               name='trap', freq_mhz=c / .84, pol='π', intensity=1.e8,
                               env=['square', 0., 0., 1., 1.],
                               space=dict(kind='gaussian', direction=[1, 0, 0], w0_um=1.))],
                           'dynamic.external': dict(
                               thermal_rr=dict(frequencies_hz=[20000., 3800.], temperature_K=4e-6,
                                               spacing_um=.16, box_um=3., orders=[16, 32],
                                               samples=3, repeats=2, detection_survival=.4),
                               calibrated_readout=dict(source='recapture', bright_if_event=.8,
                                                       bright_if_no_event=.1))})
            run = build_run(cache, params, t_grid=[0., 40000.])
            result = evolve_run(run)
            rr = result['thermal_rr']
            calibrated = result_summary(run, result)['calibrated_readout']
            assert calibrated['time_ns'] == [0., 40000.]
            assert_allclose(rr['probability'], .4 * rr['bound'])
            assert_allclose(calibrated['event_probability'], rr['bound'])
            assert_allclose(calibrated['bright_probability'], .1 + .7 * rr['bound'])
            assert rr['sem'][-1] > 0
            assert_allclose(calibrated['bright_stderr'], .7 * rr['sem'] / .4)
            test_native_bound_projection(cache, subspace)
        finally:
            atom.conn.close()


if __name__ == '__main__':
    subspace = 'exact' if '--subspace' in sys.argv else 'off'
    if '--bound' in sys.argv:
        test_bound(subspace=subspace)
        test_bound_coupled_complement(subspace=subspace)
        test_bound_subspace()
        test_bound_shared_component()
        test_bound_far_schur()
        test_spectral_projector()
    elif '--atom' in sys.argv:
        test_atomic_channels(subspace=subspace)
    elif '--gpu' in sys.argv:
        test_beams(use_gpu=True, subspace=subspace)
        test_subspace_jump(use_gpu=True)
        test_grid_diagnostics(use_gpu=True)
        test_detector(use_gpu=True)
        test_fluorescence(use_gpu=True, subspace=subspace)
        test_spectral_projector(backend='cuda')
    else:
        test_jumps(subspace=subspace)
        test_beams(subspace=subspace)
        test_carrier_phase(subspace=subspace)
        test_subspace_jump()
        test_grid_diagnostics()
        test_detector()
        test_fluorescence(subspace=subspace)