"""Numerical witnesses for the single-atom TN propagation fast paths."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose
from scipy import fft
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.core.evolve_util import CONV
from src.core.grid_bound import _mode_count_floor
from src.core.grid_bound_modes import PackedModes, TrapBasis
from src.core.grid_modes import _trap_modes
from src.core.tn import engine, prepare, tn
from src.core.tn.bound_basis import BoundBasis
from src.core.tn.bound_shift import shifted_projector
from src.core.tn.bound_spectrum import _Block, _interior_probe, _spectral_weights
from src.core.tn.jumps_mps import Jumps
from src.core.tn.readout import BoundMPO, PhaseSpaceMPO, build_recapture
from src.core.tn.spatial import cross_profile
from src.core.grid_fields import DecayOperators, JumpSampler
from src.core.grid_geometry import field_profile, grid_from_spec, wave_k
from src.core.waveforms import SquareEnv


def pulse(wavelength, power, start, end):
    coupling = np.zeros((4, 4))
    coupling[1, 0] = coupling[3, 2] = power
    return dict(kind='exact', omega_L_mhz=299792458. * 1e3 / wavelength,
                A_plus=coupling, edges_ns=(start, end),
                waveform=SquareEnv(start, 0., fall_start_ns=end),
                space=dict(kind='uniform', direction=[0., 0., 1.]))


def check_propagation():
    first = pulse(840., 38., 0., 26.)
    carrier = first['omega_L_mhz']
    near = 299792458. * 1e3 / (carrier + 8.5)
    fields = [first, pulse(near, 19., 0., 14.), pulse(840., 38., 88., 100.)]
    states = [dict(label=label, E_mhz=energy) for label, energy in
              zip(('g', 'e', 'other g', 'other e'), (0., carrier, 20., carrier + 20.))]
    grid = [0., 9., 23., 45.5, 83., 106., 148.]
    external = dict(n_traj=4, traj_batch=1, gpu=False)
    solver = dict(n_xyz=8, dt_ns=4., per_freq_M=1)
    varying = [dict(fields[0], waveform=SquareEnv(0., 18., fall_start_ns=26.),
                    edges_ns=(0., 18., 26., 44.)), *fields[1:]]
    fine = dict(solver, dt_ns=1.)
    one = engine.evolve_tn(states, varying, 0, grid, external=external, **fine)
    full = engine.evolve_tn(states, varying, 0, grid, external=dict(external, traj_batch=4), **fine)
    with patch.object(engine, '_resident_batches', return_value=1):
        sequential = engine.evolve_tn(states, varying, 0, grid, external=external, **fine)
    assert_allclose(one['pops'], full['pops'], atol=1e-12)
    assert_allclose(one['pops'], sequential['pops'], atol=1e-12)
    assert one['error_report']['uniform_eigensolves'] < sequential['error_report']['uniform_eigensolves']
    assert one['error_report']['uniform_spectral_reuses'] > 0

    decays = [{'from': 1, 'to': 0, 'gamma_mhz': 7.}, {'from': 1, 'gamma_mhz': 4.},
              {'from': 3, 'to': 2, 'gamma_mhz': 2.}]
    options = dict(solver, external=dict(external, n_traj=12, traj_batch=4, seed=7), decays=decays)
    merged = engine.evolve_tn(states, fields, 0, grid, **options)
    terminal = engine.evolve_tn(states, fields, 0, [grid[0], grid[-1]], **options)
    with patch.object(engine.TTEngine, 'squeeze', return_value=(None, None)):
        unpacked = engine.evolve_tn(states, fields, 0, grid, **options)
    assert_allclose(merged['pops'][-1], terminal['pops'][-1], atol=1e-12)
    assert_allclose(merged['radiative_loss'][-1], terminal['radiative_loss'][-1], atol=1e-12)
    assert_allclose(merged['pops'], unpacked['pops'], atol=1e-10)
    assert_allclose(merged['radiative_loss'], unpacked['radiative_loss'], atol=1e-12)
    assert merged['error_report']['n_radiative_steps_skipped'] > 0
    assert merged['error_report']['min_dark_columns'] < merged['error_report']['K_reduced']


def check_spatial_propagation(gpu=False):
    from src.core.grid2.engine import evolve_grid2

    reference = pulse(840., 28., 0., 8.)
    reference['space']['direction'] = [1., 0., 0.]
    carrier = reference['omega_L_mhz']
    states = [dict(label=label, E_mhz=energy) for label, energy in
              zip(('g', 'e', 'other g', 'other e'), (0., carrier, 20., carrier + 20.))]
    n_xyz = [12, 10, 8]
    ext = dict(gpu=gpu, sigma_um=[.18, .21, .24], box_um=[-.75, .75])
    grid = grid_from_spec(dict(ext, n_xyz=n_xyz), dense_kinetic=False)
    k_ref = wave_k(reference) * np.array(reference['space']['direction'])
    times = [0., 8.]
    for direction, axis in (([-1., 0., 0.], 'x'), ([-.5, np.sqrt(.375), np.sqrt(.375)], None)):
        tilted = pulse(840., 16., 0., 8.)
        tilted['space'] = dict(kind='uniform', direction=direction, origin_um=[.1, -.2, .3], phase_rad=.7)
        dense_profile = field_profile(tilted, grid, k_ref)
        factors = field_profile(tilted, grid, k_ref, structured=True)
        product = np.einsum('x,y,z->xyz', *(np.ones(size) if factor is None else factor
                                          for factor, size in zip(factors, n_xyz)))
        assert_allclose(product, np.broadcast_to(dense_profile, n_xyz), atol=6e-15)

        fields = [reference, tilted]
        expected = evolve_grid2(states, fields, 0, times,
                                external=dict(ext, dt_ns=.125, n_xyz=n_xyz, M=1, external_view=False))
        errors = []
        with patch('src.core.tn.tte.cross_profile', side_effect=AssertionError('fitted a plane wave')):
            for step in (1., .5, .25):
                observed = engine.evolve_tn(states, fields, 0, times, external=ext,
                                             n_xyz=n_xyz, dt_ns=step, per_freq_M=1)
                diag = observed['error_report']
                assert diag['paired_axis'] == axis and diag['spatial_step'] == 'magnus1'
                errors.append(np.max(np.abs(observed['pops'] - expected['pops'])))
        assert errors[2] < 4e-5 and errors[2] < errors[1] < errors[0], errors


def check_gaussian_propagation(gpu=False):
    from src.core.grid2.engine import evolve_grid2

    uniform = pulse(840., 25., 0., 4.)
    axial = pulse(840., 17., 0., 4.)
    axial.update(space=dict(kind='gaussian', w0_um=.76, direction=[0, 0, 1]),
                 waveform=SquareEnv(0., 1., fall_start_ns=4.), edges_ns=(0., 1., 4.))
    tilted = pulse(840., 13., 0., 4.)
    tilted.update(space=dict(kind='gaussian', w0_um=.86, direction=[1., -.8, .6],
                             origin_um=[.12, -.18, .08], phase_rad=.45),
                  waveform=SquareEnv(0., .5, fall_start_ns=4.), edges_ns=(0., .5, 4.))
    carrier = uniform['omega_L_mhz']
    states = [dict(label=label, E_mhz=energy) for label, energy in
              zip('abcd', (0., carrier + 8., 20., carrier + 28.))]
    ext = dict(gpu=gpu, box_um=[-1., 1.], sigma_um=.21)
    shape = (24, 20, 16)
    grid = grid_from_spec(dict(ext, n_xyz=shape), dense_kinetic=False)
    reference = np.array([0., 0., wave_k(uniform)])
    for field in (axial, tilted):
        profile = field_profile(field, grid, reference, structured=True)
        train, _, error, _ = cross_profile(profile.sample, shape, 1e-11)
        train = [core if phase is None else core * phase[None, :, None]
                 for core, phase in zip(train, profile.phase_factors)]
        reconstructed = np.einsum('xi,iyj,jz->xyz', train[0][0], train[1], train[2][..., 0])
        assert error <= 1e-11
        assert_allclose(reconstructed, field_profile(field, grid, reference), rtol=0., atol=error + 2e-14)
        if field is axial:
            assert train[0].shape[-1] < shape[0]

    fields, n_xyz, time = [uniform, axial, tilted], [12, 10, 8], [0., 1.75, 4.]
    expected = evolve_grid2(states, fields, 0, time, external=dict(ext, dt_ns=.0625, n_xyz=n_xyz,
                                                                M=1, external_view=False))
    actual = engine.evolve_tn(states, fields, 0, time, external=ext, n_xyz=n_xyz, dt_ns=.25, per_freq_M=1)
    assert_allclose(actual['pops'], expected['pops'], rtol=0., atol=5e-6)
    report = actual['error_report']
    assert report['profile_bank_actions'] > 0 and report['max_profile_rank'] > 1
    assert report['max_profile_step_error'] <= 1e-10 and report['norm_drift_max'] <= 1e-10


def check_absorbing_dark(gpu=False):
    drive = pulse(840., 9.5, 0., 26.)
    carrier = drive['omega_L_mhz']
    states = [dict(label=label, E_mhz=energy) for label, energy in
              zip(('g', 'e', 'other g', 'other e'), (0., carrier, 20., carrier + 20.))]
    fields = [drive, pulse(299792458. * 1e3 / (carrier + 8.5), 4.2, 0., 14.),
              pulse(840., 38., 206., 230.)]
    for field in fields:
        field['space']['direction'] = [1., 0., 0.]
    # Exercise a retained recoil and a loss in the packed layout, a
    # non-lattice measurement, then a second driven interval.
    decays = [{'from': 1, 'to': 2, 'gamma_mhz': 10.},
              {'from': 1, 'gamma_mhz': 8.}, {'from': 3, 'to': 2, 'gamma_mhz': 3.}]
    ext = dict(n_traj=24, traj_batch=4, seed=7, gpu=gpu, box_um=[-1., 1.],
               gravity_m_s2=(0., -4e5, 1e5), absorber=dict(fraction=.35, speed_mm_s=1200.),
               center_um=[.7, .3, .4], sigma_um=.23)
    settings = dict(n_xyz=[12, 12, 16], dt_ns=4., per_freq_M=1, external=ext, decays=decays)
    times = [0., 26., 35.5, 103.1, 206., 217.5, 278.]
    applied = Jumps._apply
    packed_targets = []

    def track(jumps, cores, selected, lab, time_ns, candidates, rngs, live, events, pre_jump,
              layout, free_recoil, columns, support):
        if layout is not jumps.model.columns:
            for _, group in events:
                first = jumps.operators.groups[group][0]
                packed_targets.append(jumps.operators.channels[first][1])
        return applied(jumps, cores, selected, lab, time_ns, candidates, rngs, live, events,
                       pre_jump, layout, free_recoil, columns, support)

    with patch.object(Jumps, '_apply', track):
        packed = engine.evolve_tn(states, fields, 0, times, **settings)
    with patch.object(engine.TTEngine, 'squeeze', return_value=(None, None)), \
            patch.object(engine.Support, 'sparse_indices', return_value=None), \
            patch.object(Jumps, '_possible_proposals',
                         lambda *args: np.ones(len(args[2]), dtype=bool)):
        full = engine.evolve_tn(states, fields, 0, times, **settings)
    terminal = engine.evolve_tn(states, fields, 0, [times[0], times[-1]], **settings)
    for key in ('pops', 'loss', 'radiative_loss'):
        assert_allclose(packed[key], full[key], atol=2e-11)
        assert_allclose(packed[key][-1], terminal[key][-1], atol=2e-11)
    assert_allclose(packed['absorbed_fraction'],
                    [full['absorbed_fraction'], terminal['absorbed_fraction']], atol=2e-11)
    report = packed['error_report']
    assert report['paired_axis'] == 'x'
    assert 2 in packed_targets and None in packed_targets, packed_targets
    assert report['min_dark_columns'] < report['K_reduced']
    assert report['n_jumps'] == full['error_report']['n_jumps']
    assert report['n_radiative_lab_rows'] < full['error_report']['n_radiative_lab_rows']
    assert report['n_radiative_steps_skipped'] == 0
    assert_allclose(packed['loss'][-1], packed['absorbed_fraction'] + packed['radiative_loss'][-1],
                    atol=2e-11)

    def every_step(_jumps, _cores, _dt, steps, rngs, _layout):
        return np.full(len(rngs), 1 if steps else steps + 1, dtype=int), np.zeros(len(rngs))

    # Hold the stochastic history fixed and compare the conditioning and
    # absorption when all lattice boundaries are materialized.
    short = dict(settings, external=dict(ext, n_traj=2, traj_batch=2))
    with patch.object(JumpSampler, 'draw', return_value=([], None)):
        fused = engine.evolve_tn(states, fields, 0, times, **short)
        with patch.object(Jumps, 'proposal_steps', every_step):
            separate = engine.evolve_tn(states, fields, 0, times, **short)
    assert fused['error_report']['n_fused_kinetic_kicks'] > 0
    assert separate['error_report']['n_fused_kinetic_kicks'] == 0
    assert_allclose(fused['pops'], separate['pops'], atol=2e-11)
    assert_allclose(fused['loss'], separate['loss'], atol=2e-11)


def check_jump_bound():
    # Both levels contain coherent pairs, with unequal recoil phases.
    # The dominant ground column guarantees a positive denominator bound.
    rng = np.random.default_rng(7)
    levels = np.array([0, 0, 1, 1])
    rates = np.array([0., .11])
    start = rng.normal(size=(15, 4)) + 1j * rng.normal(size=(15, 4))
    start *= np.array([5., .25, .3, .1])
    velocity = rng.normal(size=start.shape)
    phase = np.exp(1j * rng.normal(size=start.shape))
    horizon = 31
    pop = (np.abs(start)**2).sum(0)
    bound = Jumps._coherent_bound(pop, levels, rates, horizon)
    assert 0. < bound < -np.expm1(-rates.max())
    probabilities = []
    hazard = 0.
    for step in range(1, horizon + 1):
        wave = start * phase * np.exp(1j * step * velocity - .5 * (step - 1) * rates[levels])
        weights = np.abs(wave.reshape(-1, 2, 2).sum(2))**2
        probability = weights[:, 1].sum() / weights.sum() * -np.expm1(-rates[1])
        assert probability <= bound
        proposal, cap = Jumps._coherent_proposal(pop, levels, rates, horizon, hazard + 1e-12)
        assert proposal == step and probability <= cap <= bound + 1e-15
        hazard += -np.log1p(-cap)
        probabilities.append(probability)
    assert cap < bound / 4.
    assert Jumps._coherent_proposal(pop, levels, rates, 100_000, 20.)[0] == 100_001
    size = 100000
    proposals = rng.random((size, horizon)) < bound
    accepted = (proposals & (bound * rng.random((size, horizon)) < probabilities)).any(1)
    assert_allclose(accepted.mean(), 1. - np.prod(1. - np.asarray(probabilities)), atol=.002)


def check_dark_event_schedule(gpu=False):
    states = [dict(label='g', E_mhz=0.), dict(label='e', E_mhz=250.)]
    initial = np.sqrt([.32, .68]).astype(complex)
    initial[1] *= 1j
    times = [0., 17.5, 1200.]
    external = dict(gpu=gpu, box_um=[-3., 3.], sigma_um=.24, gravity_m_s2=[-3., 4., -8.])
    free = engine.evolve_tn(states, [], initial, times, external=external, n_xyz=12, dt_ns=4.)
    assert_allclose(free['pops'], np.broadcast_to([.32, .68], free['pops'].shape), atol=1e-13)
    report = free['error_report']
    assert report['n_dark_steps_skipped'] == 299 and report['n_propagation_steps'] == 1

    # A spatially independent constant coupling commutes with common recoil.
    resonant = [dict(state, E_mhz=0.) for state in states]
    drive = dict(kind='direct', A_plus=[[0., 0.], [20., 0.]])
    result = engine.evolve_tn(resonant, [drive], 0, [0., 3.2, 40.],
                              external=external, n_xyz=8, dt_ns=.25)
    assert_allclose(result['pops'][:, 1], np.sin(CONV * 10. * result['t'])**2, atol=1e-13)
    assert result['error_report']['n_propagation_steps'] == 1

    loss = [{'from': 1, 'gamma_mhz': 4.}]
    times = [0., 53.4, 200., 317., 400.]
    options = dict(external=dict(external, n_traj=1024, traj_batch=64, seed=19),
                   decays=loss, n_xyz=8, dt_ns=20.)
    tail = engine.evolve_tn(states, [], initial, times, **options)
    terminal = engine.evolve_tn(states, [], initial, [times[0], times[-1]], **options)
    expected = .68 * np.exp(-.004 * (np.floor(np.asarray(times) / 20.) * 20.))
    assert_allclose(tail['pops'][-1], terminal['pops'][-1], rtol=0., atol=1e-13)
    assert_allclose(tail['pops'][:, 1], expected, rtol=0., atol=.035)
    assert_allclose(tail['radiative_loss'], .68 - expected, rtol=0., atol=.035)
    report = tail['error_report']
    assert report['n_dark_jump_proposals'] == report['n_jumps'] > 0
    assert report['n_radiative_steps_skipped'] > 0

    stable = engine.evolve_tn(states, [], 0, times, **dict(options, external=external))
    assert stable['error_report']['n_dark_jump_proposals'] == 0
    assert stable['error_report']['n_propagation_steps'] == 1

    # Degenerate sources can be an exactly dark coherent superposition even
    # though each source has a positive diagonal decay rate.
    degenerate = [*states, dict(states[1], label='e2')]
    decays = [{'from': i, 'to': 0, 'gamma_mhz': 4., 'phase': 1.} for i in (1, 2)]
    dark = engine.evolve_tn(degenerate, [], [0., 1., -1.], times, decays=decays,
                            external=dict(external, n_traj=4, seed=21), n_xyz=8, dt_ns=10.)
    assert_allclose(dark['pops'], np.broadcast_to([0., .5, .5], dark['pops'].shape), atol=1e-12)
    assert dark['error_report']['n_dark_jump_proposals'] > 0 and dark['error_report']['n_jumps'] == 0


def check_kinetic():
    shape = (4, 5, 5)
    torch.manual_seed(8)
    cores = [torch.randn(2, left, dim, right, dtype=tn.COMPLEX)
             for (left, right), dim in zip([(1, 2), (2, 3), (3, 4), (4, 1)], (*shape, 9))]
    phase = torch.exp(1j * torch.randn((shape[-1], 9), dtype=tn.REAL))

    def dense(mps):
        x, y, z, internal = mps
        return torch.einsum('bxi,biyj,bjzk,bkc->bxyzc', x[:, 0], y, z, internal[..., 0])

    compression = tn.Compression(None, 0., 'cpu')
    assert_allclose(dense(compression.adjacent_kick(cores, phase)),
                    dense(cores) * phase, rtol=2e-12, atol=1e-12)

    k = torch.linspace(-1., 1., 32, dtype=tn.REAL)
    recoil = torch.linspace(-1., 1., 18, dtype=tn.REAL)
    table = torch.exp(1e-6j * (k[:, None] + recoil).square())
    slots = torch.arange(len(recoil))
    factors, residual, _ = tn.axis_column_factors(table, slots, 2, (4, 5, len(k)), 1e-10)
    assert 0. < residual <= 1e-10 and factors[2].shape[-1] < len(recoil)
    assert_allclose(factors[2][0] @ factors[3][..., 0], table, rtol=0., atol=1e-10)


def check_gravity(device='cpu', acceleration=(1.4e6, -1.e6, 0.7e6)):
    device = torch.device(device)
    acceleration = np.asarray(acceleration)
    ext = dict(box_um=[-4., 4.], sigma_um=.24,
               gravity_m_s2=acceleration, gpu=False, subspace='off')
    grid, temperature, _ = prepare.grid_and_temperature(ext, 64)
    source = prepare.resolve(ext, None, grid, temperature)
    states = [dict(label='ground', E_mhz=0.)]
    model = engine.TTEngine(states, [], 1200., grid, ext, [1.], DecayOperators([], states, 0.),
                             device, tn.Compression(None, 1e-10, device))
    initial = source.cores(slice(None), model.coordinates, model.columns.initial(np.ones(1)))
    duration = 1200.
    stepped, _, _ = model.step(initial, duration, duration / 2.)
    recoil = model.columns.free_recoil(initial)
    free = model.free_step(initial, duration, recoil, midpoint=duration / 2.)

    def dense_single(cores):
        axes = [core[0, 0, :, 0] for core in cores[:3]]
        return torch.einsum('x,y,z->xyz', *axes) * cores[3][0, 0, 0, 0]

    torch.testing.assert_close(dense_single(stepped), dense_single(free), atol=2e-12, rtol=2e-12)
    position = tn.fft(stepped, inverse=True)
    computed = np.array([float((tn.marginal(position, axis) * coord).sum())
                         for axis, coord in enumerate(model.coordinates)])
    assert_allclose(computed, .5 * acceleration * duration**2 * 1e-12, atol=2e-9)

    # Axial fusion must retain the gravity cross term for each recoil column.
    field = pulse(840., 38., 0., 26.)
    carrier = field['omega_L_mhz']
    states = [dict(label=str(i), E_mhz=energy) for i, energy in
              enumerate((0., carrier, 20., carrier + 20.))]
    model = engine.TTEngine(states, [field], 26., grid, ext, np.ones(4),
                             DecayOperators([], states, 0.), device,
                             tn.Compression(None, 1e-10, device), per_freq_M=1)
    fused = tn.pair(source.cores(slice(None), model.coordinates,
                                np.ones(len(model.columns.ids))), 2)
    elapsed = 12.

    def assert_axial(actual, source, midpoint, slots=None, *, free=False):
        expected = [*source]
        for axis, k in enumerate(model.k):
            rate = float(model.k_acceleration[axis])
            shifts = model.columns.recoil[:, axis]
            if slots is not None:
                shifts = shifts.index_select(0, slots)
            energy = model.coeff * ((k[:, None] + shifts[None] + rate * midpoint).square()
                                    + (rate * elapsed)**2 / 12.)
            phase = torch.exp(-1j * CONV * elapsed * energy)
            if axis < 2:
                expected[axis] = source[axis] * phase[:, 0][None, None, :, None]
            else:
                if free:
                    diagonal = model.diag if slots is None else model.diag.index_select(0, slots)
                    phase = phase * torch.exp(-1j * CONV * elapsed * diagonal)[None]
                expected[3] = source[3] * phase[None, :, :, None]
        for x, y in ((0, 0), (1, 2)):
            left = actual[0][0, 0, x, 0] * actual[1][0, 0, y, 0] * actual[3]
            right = expected[0][0, 0, x, 0] * expected[1][0, 0, y, 0] * expected[3]
            torch.testing.assert_close(left, right, atol=1e-12, rtol=1e-12)

    slots = torch.tensor([0, 2], device=device)
    packed = [*fused[:3], fused[3].index_select(2, slots)]
    support = engine.Support(np.eye(1, len(model.columns.ids), k=1).ravel())
    masked = [*fused[:3], torch.zeros_like(fused[3])]
    masked[3][:, :, 1] = fused[3][:, :, 1]
    original = fused[3].clone()
    with patch.object(model, '_kinetic_factors', wraps=model._kinetic_factors) as kinetic:
        for midpoint in (70., 130.):
            actual = model._kick(fused, elapsed, midpoint, None)
            assert_axial(actual, fused, midpoint)
            sparse = model._kick(masked, elapsed, midpoint, support)
            assert_axial(sparse, masked, midpoint)
            actual = model.free_step(fused, elapsed, None, midpoint=midpoint)
            assert_axial(actual, fused, midpoint, free=True)
        for midpoint in (70., 130.):
            actual = model.free_step(packed, elapsed, None, slots, midpoint=midpoint)
            assert_axial(actual, packed, midpoint, slots, free=True)
        # The kick, full free step and packed free step each use one table,
        # even though their exact force phases change with absolute time.
        assert kinetic.call_count == 3
    torch.testing.assert_close(fused[3], original, atol=0., rtol=0.)


def check_mode_count():
    diagonal = np.array([0., 7.])
    coupling = np.array([[0., 3.], [3., 0.]])
    profile = np.ones((9, 10, 11))
    kinetic = np.linspace(.05, .2, profile.size).reshape(profile.shape)
    floor = _mode_count_floor(diagonal, coupling, profile, kinetic, -2., lambda: None)
    # Every site has one certified negative eigenvalue for these kinetic bounds.
    assert floor == profile.size


def check_bound_basis(device='cpu'):
    device = torch.device(device)
    shape = (8, 10, 12)
    grid = grid_from_spec(dict(n_xyz=shape, box_um=[-1., 1.]), dense_kinetic=False)
    rng = np.random.default_rng(18)
    entries = rng.normal(size=(2, *shape)) + 1j * rng.normal(size=(2, *shape))
    spatial, _ = np.linalg.qr(entries.reshape(2, -1).T)
    wave, other = spatial.T.reshape(2, *shape) / np.sqrt(grid['dv'])
    first = PackedModes(np.array([2, 4]), np.stack((wave, 2e-4j * wave), axis=-1)[None])
    second = PackedModes(np.array([0, 3]), np.stack((3e-4 * wave, other), axis=-1)[None])
    groups = [first, second]
    geometry = dict(nphase=np.array([-.53, 0., .53]), p_center=1)
    shifts = np.zeros((6, 3))
    shifts[0] = [-.4, .2, .5]
    shifts[4] = [.4, -.2, -.5]
    basis = BoundBasis.build(groups, geometry, shifts, grid, 0., 2, device=device,
                             check_cancel=lambda: None)
    energies, basis, _ = BoundBasis.restore(basis.serialize(np.array([-.03, -.01]), []), device)
    dense = np.stack((wave, other * (.9 + .2j)), axis=-1)
    factors, _ = tn.tensor_train(torch.as_tensor(np.sqrt(grid['dv']) * dense, device=device))
    laboratory = [core[None] for core in factors]
    values = []
    for time_ns in (0., 3.1):
        ref = TrapBasis(groups, geometry, shifts, grid, time_ns, 2)
        expected = np.linalg.norm(ref.overlaps(dense, [0, 1]))**2
        value = basis.expectation(laboratory, *basis.at_time(time_ns, device))
        assert_allclose(value.cpu().numpy(), expected, atol=2e-12)
        values.append(float(value[0]))
    assert abs(values[0] - values[1]) > 1e-9 and len(energies) == 2


def check_bound_mode_cache(device='cpu'):
    device = torch.device(device)
    carrier = 357e6
    states = [dict(label='g', E_mhz=0.), dict(label='e', E_mhz=carrier + 1e6)]
    trap = dict(kind='exact', label='trap', omega_L_mhz=carrier,
                A_plus=np.array([[0., 0.], [np.sqrt(.006e6), 0.]]),
                space=dict(kind='gaussian', direction=[0., 0., 1.], w0_um=.55))
    grid = grid_from_spec(dict(n_xyz=18, box_um=[-1.6, 1.6]), dense_kinetic=False)
    initial = np.array([1., 0.])
    model = engine.TTEngine(states, [], 15000., grid, {}, initial,
                            DecayOperators([], states, 0.), device,
                            tn.Compression(None, 1e-10, device))
    bound = dict(max_modes=16, edge_tolerance=.2, fft_workers=1)
    spec = dict(_compiled_trap=trap, photon_order=1, bound_modes=bound)
    x, y, z = (torch.exp(-(axis / width).square() / 4.).to(tn.COMPLEX)
               for axis, width in zip(model.coordinates, (.2, .2, .44)))
    axes = [v / torch.linalg.vector_norm(v) for v in (x, y, z)]
    laboratory = [*(v[None, None, :, None] for v in axes),
                  torch.as_tensor(initial, device=device, dtype=tn.COMPLEX)[None, None, :, None]]
    pop = tn.marginal(laboratory, 3)
    norm = pop.sum(1)
    with TemporaryDirectory(dir=Path(__file__).resolve().parent) as folder, \
            patch('src.core.tn.bound_cache._ROOT', Path(folder)):
        cold = BoundMPO(states, [], model, spec, 0., initial, lambda: None)
        assert cold.report['mode_cache_saved'] == 1
        with patch.object(BoundBasis, 'build', side_effect=AssertionError('rebuilt cached modes')):
            warm = BoundMPO(states, [], model, spec, 15.3, initial, lambda: None)
        assert warm.report['mode_cache_hits'] == 1
    assert cold.mode_reports[0]['mode_solver'] == 'scalar_ritz'
    assert cold.mode_reports[0]['mode_trial_basis'] == 'low_kinetic_sine'
    ref_energies, ref = _trap_modes(dict(bound, field='trap'), states, [trap],
                                    dict(M=1, subspace='exact', fft_workers=1),
                                    grid, 15.3, initial, lambda: None, {}, stage='recapture')
    dense = torch.einsum('x,y,z,s->xyzs', *axes, laboratory[3][0, 0, :, 0]).cpu().numpy()
    expected = np.linalg.norm(ref.overlaps(dense / np.sqrt(grid['dv']), [0, 1]))**2
    value, _ = warm.estimate(laboratory, pop, norm, norm > 0.)
    assert_allclose(warm.energies, ref_energies, atol=1e-10)
    assert_allclose(value.cpu().numpy(), expected, atol=5e-6)

    direct_spec = dict(spec, bound_modes=dict(probability_tolerance=.005, fft_workers=1))
    direct = build_recapture(states, [], model, direct_spec, 0., 15.3, initial, lambda: None)
    for state in (laboratory, *(tn.pair(laboratory, axis) for axis in range(3))):
        result, _ = direct.estimate(state, pop, norm, norm > 0.)
        lo, hi = direct.last_bounds[0].cpu().tolist()
        assert lo <= expected <= hi
        assert abs(float(result[0]) - expected) <= .005
    assert direct.report['kinetic_applications'] == 2 * direct.report['operator_applications']


def check_adaptive_spectrum():
    levels = torch.tensor([-.9, -.21, 0., .14, .8], dtype=tn.REAL)
    probes = torch.tensor([[1., 0., 0., 0., 0.], [.3, .8, 0., .7, .4],
                           [0., 0., 1., 0., 0.], [0., 0., 0., 0., .4]], dtype=tn.COMPLEX)
    norms = probes.abs().square().sum(1)
    expected = probes[:, levels < 0.].abs().square().sum(1).numpy()
    lo, hi, calls, longest = _spectral_weights(
        lambda v: v * levels[None, None, :, None, None],
        probes[:, None, :, None, None], norms, np.array([0., 0.]), False,
        .005 * norms, lambda: None)
    assert np.all(lo <= expected + 1e-12) and np.all(hi >= expected - 1e-12)
    assert hi[0] - lo[0] < 1e-9 and hi[3] - lo[3] < 1e-9
    assert hi[1] - lo[1] < .01 and hi[2] - lo[2] > .9
    assert calls < longest * len(probes)

    # A probe can be inside the wide cutoff margin and entirely below the
    # narrow margin. Both intervals come from the same operator action.
    close = torch.tensor([-.03, 0.], dtype=tn.REAL)
    near = torch.eye(2, dtype=tn.COMPLEX).reshape(2, 1, 2, 1, 1)
    mass = torch.ones(2, dtype=tn.REAL)
    lo, hi, calls, longest = _spectral_weights(
        lambda v: v * close[None, None, :, None, None],
        near, mass, np.array([[-.1, .1], [-.01, .01]]), False, .005 * mass,
        lambda: None, enclosure=(np.tile([.0002, .001], (2, 1)), np.ones(2)))
    assert .997 < lo[0] <= hi[0] == 1.
    assert lo[1] == 0. and hi[1] == 1. and calls == 2 and longest == 1


def check_shifted_spectrum(device='cpu'):
    device = torch.device(device)
    diagonal = np.array([-15., 0., 40.])
    raising = np.array([[0., 0., 0.], [.3 + .8j, 0., 0.], [0., .65, 0.]])
    optical = np.array([.3j, .9 - .2j, .1 + .4j]).reshape(3, 1, 1)
    matrix = np.array([[.07, -.02, 0.], [-.02, .05, -.01], [0., -.01, .06]])
    motion = torch.as_tensor(matrix, dtype=tn.COMPLEX, device=device)

    def kinetic(value):
        wave = torch.einsum('ij,bcj->bci', motion, value[..., 0, 0])
        return wave[..., None, None]

    transforms = shifted_projector(
        raising, diagonal, optical, np.arange(3), np.linalg.norm(matrix, 2),
        dict(depth_mhz=1., below_mhz=-14.), device, .005, kinetic, 1., lambda: None)
    field = np.kron(np.diag(diagonal), np.eye(3)) + np.kron(raising, np.diag(optical.ravel()))
    hamiltonian = np.kron(np.eye(3), matrix) + field + np.kron(raising.conj().T,
                                                             np.diag(optical.ravel().conj()))
    basis = torch.eye(9, dtype=tn.COMPLEX, device=device).reshape(9, 3, 3, 1, 1)
    for operator, _, _, report in transforms:
        shift = report['sigma_mhz']
        expected = shift * np.linalg.inv(hamiltonian - shift * np.eye(9))
        actual = operator(basis).reshape(9, 9).T.cpu().numpy()
        assert_allclose(actual, actual.conj().T, rtol=0., atol=2e-13)
        assert np.linalg.norm(actual - expected, 2) <= report['operator_error'] + 1e-13


def check_compact_spectrum(device='cpu'):
    device = torch.device(device)
    rng = np.random.default_rng(10)
    orders = np.array([0, 1, -1, 1, 2, 0])
    levels = np.array([0, 1, 0, 2, 3, 4])
    diagonal = np.array([0., .13, -100_000., 150_000., 200_000., 300_000.])
    raising = np.zeros((6, 6), complex)
    raising[1, 0], raising[0, 2] = .075 + .05j, .7 + .1j
    raising[3, 0] = np.sqrt(.55 * diagonal[3]) * np.exp(.3j)
    raising[4, 1] = np.sqrt(.36 * diagonal[4]) * np.exp(-.4j)
    raising[3, 5], raising[5, 2] = 55., 20j
    grid = {axis: np.arange(-2., 2.) for axis in 'xyz'}
    directions = np.array([-.01, .02, .04])
    xyz = np.ix_(*(grid[axis][1:] for axis in 'xyz'))
    recoil = sum(axis * k for axis, k in zip(xyz, directions))
    strength = np.linspace(.35, 1., 27).reshape(3, 3, 3)
    optical = strength * np.exp(1j * (xyz[0] - .3 * xyz[1] + .7 * xyz[2]))
    kinetic = .002 * sum(axis**2 for axis in np.ix_(*([np.arange(1, 4)] * 3)))
    report = dict(partition=dict(depth_mhz=.9, below_mhz=-99_000., above_mhz=149_000.))
    sigma = -1.
    block = _Block((orders + 1) * 5 + levels, orders[:, None] * directions,
                   raising, diagonal, optical * np.exp(-1j * recoil), kinetic, 2,
                   sigma, .01, report, photon_orders=orders,
                   model=SimpleNamespace(g=grid, device=device), tolerance=.005, fft_workers=1,
                   check_cancel=lambda: None)
    assert report['spectral_operator'] == 'compact_schur' and report['probe_channels'] == 2
    block.levels = torch.as_tensor(levels, device=device)
    block.phase = torch.as_tensor(np.exp(.6j * orders), device=device)
    identity = np.eye(27)
    sine = fft.dstn(identity.reshape(27, 3, 3, 3), type=1, norm='ortho', axes=(1, 2, 3))
    motion = (sine.reshape(27, 27) * kinetic.ravel()) @ sine.reshape(27, 27).T
    coupling = np.kron(raising, np.diag(optical.ravel()))
    h = np.kron(np.eye(6), motion) + np.kron(np.diag(diagonal), identity) + coupling + coupling.conj().T
    energies, vectors = np.linalg.eigh(h)
    selected = vectors[:, (sigma < energies) & (energies < 0.)]
    assert 0 < selected.shape[1] < 2 * len(motion)
    rows = torch.arange(3, device=device)

    def samples(bond):
        shapes = [(1, 4, bond), (bond, 4, bond), (bond, 4, bond), (bond, 5, 1)]
        cores = [torch.as_tensor(rng.normal(size=(3, *shape))
                                 + 1j * rng.normal(size=(3, *shape)), device=device) for shape in shapes]
        cores[3][2, :, :2] = 0.  # Only far populations in the last row.
        return tn.scale(cores, tn.norm2(cores).rsqrt())

    def compare(lab, expected, width):
        pop = tn.marginal(lab, 3)
        low, high = block.weights(lab, rows, pop, width * pop.sum(1), lambda: None)
        assert np.all(low <= expected + 2e-11) and np.all(high >= expected - 2e-11)
        return high - low

    for bond in (1, 2):
        cores = samples(bond)
        dense = torch.einsum('bxu,buyv,bvzw,bws->bxyzs',
                             cores[0][:, 0, 1:], cores[1][:, :, 1:],
                             cores[2][:, :, 1:], cores[3][..., 0])
        full = (dense.index_select(-1, block.levels) * block.phase).movedim(-1, 1).flatten(1)
        expected = (np.abs(full.cpu().numpy() @ selected.conj())**2).sum(axis=1)
        with patch.object(block, '_workspace_budget', return_value=block.full_workspace_bytes - 1):
            width = compare(cores, expected, .0075)
            if bond == 1:
                for axis in range(3):
                    paired = tn.pair(cores, axis)
                    probe = _interior_probe(paired, rows, block.levels[:2], block.phase[:2])
                    assert_allclose(probe.flatten(1).cpu(), full[:, :2 * len(motion)].cpu(), atol=2e-13)
                    assert max(compare(paired, expected, .0075)) < .06
            assert width[2] < .0001 and max(width) < .06
            compare(cores, expected, 1e-8)
        assert block.refinement['workspace_limited_rows'] > 0
        with patch('src.core.tn.bound_spectrum._FFT_TILE_BYTES', 1600):
            compare(cores, expected, 1e-8)
        assert block.refinement['full_probe_rows'] > 0


def check_phase_space_population():
    carrier = 300_000_000.
    states = [dict(label=label, E_mhz=energy) for label, energy in
              zip(('trapped', 'repelled', 'uncoupled'), (0., carrier + 1., 2 * carrier))]
    trap = dict(label='readout trap', kind='exact', omega_L_mhz=carrier,
                A_plus=np.array([[0., 0., 0.], [8., 0., 0.], [0., 0., 0.]]),
                space=dict(kind='gaussian', w0_um=.8, direction=[0., 0., 1.]))
    spec = dict(_compiled_trap=trap, photon_order=1, phase_space=dict(potential_samples=8))
    device = torch.device('cpu')
    options = dict(box_um=[-1., 1.], gpu=False)
    dimensions = [8, 10, 12]
    grid = grid_from_spec(dict(options, n_xyz=dimensions), dense_kinetic=False)
    model = engine.TTEngine(states, [], 1., grid, options, np.ones(3), DecayOperators([], states, 0.),
                             device, tn.Compression(None, 1e-10, device))
    populations = torch.tensor([[.0005, .9995, 0.], [.9995, .0003, .0002], [.2, .8, 0.]],
                               dtype=tn.REAL)
    spatial = [torch.full((3, 1, n, 1), n**-.5, dtype=tn.COMPLEX) for n in dimensions]
    lab = [*spatial, populations.sqrt().to(tn.COMPLEX)[:, None, :, None]]
    live = torch.tensor([True, True, False])
    for axis in (None, 0, 1, 2):
        model.paired_axis = axis
        cores = tn.pair(lab, axis)
        pop = tn.marginal(cores, 3)
        norm = pop.sum(1)
        for criterion in ('sharp', 'acceptance'):
            auto = dict(spec, phase_space=dict(spec['phase_space'], criterion=criterion))
            truncated = PhaseSpaceMPO(states, [], model, auto, 0., lambda: None)
            assert truncated.report['n_states_evaluated'] == 0
            values, omitted = truncated.estimate(cores, pop, norm, live)
            assert truncated.report['n_states_evaluated'] == 2
            exact_spec = dict(auto, phase_space=dict(auto['phase_space'], population_coverage=1.))
            exact = PhaseSpaceMPO(states, [], model, exact_spec, 0., lambda: None)
            all_values, all_omitted = exact.estimate(cores, pop, norm, live)
            assert_allclose(values, [0., .9995, 0.], atol=1e-12)
            assert_allclose(all_values, [.0005, .9995, 0.], atol=1e-12)
            assert_allclose(omitted, [.0005, .0005, 0.], atol=1e-12)
            assert_allclose(all_omitted, 0., atol=1e-12)
            assert np.all((all_values - values).numpy() <= omitted.numpy() + 1e-12)
            if criterion == 'sharp':
                boosted, _ = truncated.estimate(cores, pop, norm, live, momentum_offset=[1e4, 0., 0.])
                assert_allclose(boosted, 0., atol=1e-12)

    result = engine.evolve_tn(states, [], np.sqrt([.0005, .9995, 0.]), [0., 1.],
                              external=dict(options, recapture=spec), n_xyz=8, per_freq_M=2)
    assert result['error_report']['n_blocks'] == 1
    assert result['error_report']['bound_readout'][1]['photon_order'] == 1
    assert_allclose(result['recapture_series']['omitted_population'], [.0005, .0005], atol=1e-12)
    assert result['recapture_probability'] == 0.
    assert_allclose(result['recapture_omitted_population'], .0005, atol=1e-12)


if __name__ == '__main__':
    torch.set_num_threads(1)
    check_jump_bound()
    check_dark_event_schedule()
    check_propagation()
    check_spatial_propagation()
    check_gaussian_propagation()
    check_absorbing_dark()
    check_kinetic()
    check_gravity()
    check_gravity(acceleration=(0., -1.e6, 0.))
    check_mode_count()
    check_bound_basis()
    check_bound_mode_cache()
    check_adaptive_spectrum()
    check_shifted_spectrum()
    check_compact_spectrum()
    check_phase_space_population()
    print('[tn_fast_paths_selfcheck] PASS=16 FAIL=0 SKIP=0')
