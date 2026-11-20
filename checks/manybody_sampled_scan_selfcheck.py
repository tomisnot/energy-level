"""Independent checks for frozen scans, particle-sector observables and receipts."""
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.core.manybody.equilibrium_observables import (
    adjacent_sector_energies, density_observables, density_structure_factor,
)
from src.sweep.sampled import (
    FAILED, INCONCLUSIVE, PASSED, UNEXECUTED, UNSUPPORTED, load_sampled_point,
    run_frozen_scan,
)


def solve_point(model, theta, *, cancel):
    from src.core.manybody.eq_route import solve_equilibrium

    amplitude = model['position'][0] * np.exp(1j * theta)
    model['calib']['pairs'][0]['J'] = amplitude
    energy = solve_equilibrium({'calib': model['calib']}, 'gs', sector=1, k=1)['E0']
    model['position'][0] = 1000  # Mutating one input cannot affect its other points.
    return {'amplitude': amplitude, 'E0': energy, 'pid': os.getpid()}


def fail_one_point(model, theta, *, cancel):
    if theta == 0.5:
        raise RuntimeError('injected numerical failure')
    return solve_point(model, theta, cancel=cancel)


def check_scan(root):
    archived = []

    def sample_fn(rng):
        disp = rng.normal(size=3)
        model = {
            'position': disp, 'tensor': np.array([0.3 + 0.5j]),
            'calib': {'atoms': [{'id': 0, 'pos': [0, 0, 0]},
                                {'id': 1, 'pos': (disp + [3, 0, 0]).tolist()}],
                      'pairs': [{'i': 0, 'j': 1, 'J': disp[0]}]},
        }
        archived.append(model)
        return model

    def diagnose(rows):
        a, b = (load_sampled_point(row)['amplitude'] for row in rows)
        assert np.isclose(b, a * np.exp(0.5j))
        return PASSED if a.real > 1.2 else INCONCLUSIVE if a.real > 0.5 else UNSUPPORTED

    def scan(folder, **updates):
        args = dict(scan_id='frozen-array/basis-v1', points=[0.0, 0.5],
                    n_samples=5, seed=8, sample_fn=sample_fn,
                    solve_point=solve_point, classify=diagnose)
        return run_frozen_scan(root / folder, **(args | updates))

    stop = Event()

    def cancel_after_one(status):
        if status['n_done'] == 1:
            stop.set()

    partial = scan('resume', cancel=stop, progress=cancel_after_one)
    assert partial['counts'][UNEXECUTED] == 5
    assert partial['pass_ratio_range'] == (0, 1)
    assert len(archived) == 5
    completed = partial['samples'][0]['points'][0]
    assert completed['status'] == 'done'

    def no_redraw(_):
        raise AssertionError('sample was already frozen on disk')

    resumed = scan('resume', workers=2, sample_fn=no_redraw)
    assert resumed['counts'][UNEXECUTED] == resumed['counts'][FAILED] == 0
    assert load_sampled_point(resumed['samples'][0]['points'][0])['pid'] == os.getpid()
    assert load_sampled_point(resumed['samples'][0]['points'][1])['pid'] != os.getpid()
    clean = scan('serial')
    for sample, expected, model in zip(resumed['samples'], clean['samples'], archived):
        assert sample['fingerprint'] == expected['fingerprint']
        assert sample['status'] == expected['status']
        for row, ref in zip(sample['points'], expected['points']):
            data = load_sampled_point(row)
            assert data['amplitude'] == load_sampled_point(ref)['amplitude']
            assert data['amplitude'] == model['position'][0] * np.exp(1j * row['point'])
            assert np.isclose(data['E0'], -abs(data['amplitude']))

    assert resumed['counts'][PASSED] == resumed['counts'][UNSUPPORTED] == 1
    assert resumed['counts'][INCONCLUSIVE] == 3 and resumed['pass_ratio_range'] == (0.2, 0.8)
    assert resumed['counts'][PASSED] + resumed['counts'][UNSUPPORTED] == resumed['n_resolved']
    assert resumed['resolved_pass_ci']['n'] == resumed['n_resolved']
    assert resumed['pass_ratio_range'][1] >= resumed['pass_ratio_range'][0]
    try:
        scan('resume', points=[0.0, 0.6])
    except ValueError as exc:
        assert 'manifest' in str(exc)
    else:
        raise AssertionError('A changed physical point silently reused old results')

    failed = scan('retry', solve_point=fail_one_point)
    assert failed['counts'][FAILED] == 5 and failed['resolved_pass_ci'] is None
    assert all(sample['points'][1]['error']['message'] == 'injected numerical failure'
               for sample in failed['samples'])
    assert scan('retry', sample_fn=no_redraw)['counts'][FAILED] == 5
    assert scan('retry', sample_fn=no_redraw, retry_failed=True)['counts'] == clean['counts']


def check_observables():
    # |01> and |10>, in MSB order. Inserting b0† b1 into this state must give +i/2.
    basis = [1, 2]
    r = density_observables(basis, np.array([1j, 1]) / np.sqrt(2), 2, chunk_states=1)
    np.testing.assert_allclose(r['one_body_density'], [[0.5, 0.5j], [-0.5j, 0.5]])
    np.testing.assert_allclose(r['natural_occupations'], [1, 0], atol=1e-14)
    mixed = density_observables(basis, np.eye(2), 2, weights=[1, 3])
    np.testing.assert_allclose(mixed['n_atom'], [0.75, 0.25])
    np.testing.assert_allclose(mixed['density_connected'],
                               np.array([[1, -1], [-1, 1]]) * 3 / 16)
    s = density_structure_factor(mixed['density_connected'], [[0], [1]], [[0], [np.pi]])
    np.testing.assert_allclose(s['structure_factor'], [0, 3 / 8], atol=1e-14)
    p = density_observables([0b010], [1], 3)
    np.testing.assert_allclose(p['density_connected'], np.zeros((3, 3)))
    group = density_observables([0b001, 0b100], [2**-0.5, 2**-0.5], 3)
    s = density_structure_factor(group['density_connected'], [[0], [1]], [[np.pi]],
                                 groups=[0, 0, 1], normalization='per_group')
    np.testing.assert_allclose(s['structure_factor'], [0.5])
    assert s['denominator'] == 2
    same = density_observables(basis, [[1, 1], [1, -1]] / np.sqrt(2), 2)
    np.testing.assert_allclose(same['one_body_density'], np.eye(2) / 2, atol=1e-14)

    system = {'calib': {'atoms': [{'id': i, 'pos': [i, 0, 0]} for i in range(3)],
                       'pairs': [{'i': 0, 'j': 1, 'V': 0.25}]},
              'delta': [-1, 2, 3]}
    energies = adjacent_sector_energies(system, 1, geometry_id='3-positions',
                                        twist=(0.2, 0.3), sample_id=8)
    np.testing.assert_allclose([row['E0'] for row in energies['sectors']], [0, -1, 1.25])
    assert abs(energies['particle_gap'] - 3.25) < 1e-12
    assert all(row['sample_id'] == 8 and row['twist'] == (0.2, 0.3)
               and row['geometry_id'] == '3-positions' for row in energies['sectors'])


if __name__ == '__main__':
    check_observables()
    with TemporaryDirectory() as folder:
        check_scan(Path(folder))
    print('Frozen samples, cross-worker resume and accounting, density and sector energies: PASS')
