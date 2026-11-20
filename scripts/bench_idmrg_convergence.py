"""Compare TeNPy iDMRG stopping and warm starts, independently of CPU tuning.

Without arguments this uses two analytic Rice–Mele chains and a nonlocal
dimer. Passing the 06 research root runs the actual BBA–Lieb cylinder with
an identical initial MPS for both convergence cadences at the next point.
The script prints JSON lines and writes no experiment data.
"""
from __future__ import annotations

import argparse
import importlib
import json
import logging
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.core.manybody.idmrg import from_rydberg_cell, infinite_model, schmidt_cut
from src.core.manybody.pump import charge_pump_toy_spec, fluxed_spec
from tenpy import __version__ as tenpy_version
from tenpy.algorithms.dmrg import TwoSiteDMRGEngine
from tenpy.networks.mps import MPS
from tenpy.tools.misc import TenpyInconsistencyError
from tenpy.tools.optimization import temporary_level


class BudgetedEngine(TwoSiteDMRGEngine):
    """Keep the options in this probe independent of EL's public entry."""
    def stopping_criterion(self, iteration_start_time):
        return (self.sweeps >= self.options['max_sweeps']
                or super().stopping_criterion(iteration_start_time))

    def run_iteration(self):
        interval = self.N_sweeps_check
        self.N_sweeps_check = min(interval, self.options['max_sweeps'] - self.sweeps)
        start = len(self.update_stats['ov_change'])
        try:
            result = super().run_iteration()
            self.local_overlap_change = float(max(0., *self.update_stats['ov_change'][start:]))
            return result
        finally:
            self.N_sweeps_check = interval


def toy_energy(phi, *, t=0.6, delta=0.35, staggering=0.5):
    k = np.linspace(0, 2 * np.pi, 16384, endpoint=False)
    dj, mass = delta * np.cos(phi), staggering * np.sin(phi)
    offdiag = (t + dj) + (t - dj) * np.exp(1j * k)
    return float(-np.sqrt(mass**2 + abs(offdiag)**2).mean() / 2)


def _last(engine, key):
    value = float(engine.sweep_stats[key][-1])
    return value if np.isfinite(value) else None


def solve(spec, *, chi, sweeps, charge, warm=None, resume_data=None, mixer=False,
          mixer_window=None, interval=1, max_E_err=1e-8, max_S_err=1e-5):
    model = infinite_model(spec, charge_sector=charge)
    sites = model.lat.mps_sites()
    if warm is None:
        g, r = map(int, np.argsort(np.diag(sites[0].get_op('Nhat').to_ndarray()).real))
        psi = MPS.from_product_state(sites, [r] * charge + [g] * (len(sites) - charge),
                                     bc='infinite', unit_cell_width=len(sites), dtype=complex,
                                     permute=False)
    else:
        psi = warm.copy()
    opts = dict(combine=True, mixer=mixer, N_sweeps_check=interval, update_env=0,
                min_sweeps=2, max_sweeps=sweeps, max_E_err=max_E_err, max_S_err=max_S_err,
                trunc_params=dict(chi_max=chi, trunc_cut=1e-10))
    if mixer_window is not None:
        opts['mixer_params'] = dict(disable_after=mixer_window)
    start = perf_counter()
    engine = BudgetedEngine(psi, model, opts, resume_data=resume_data)
    init_sec = perf_counter() - start
    try:
        E, state = engine.run()
    except TenpyInconsistencyError as exc:
        print(json.dumps(dict(rejected=str(exc), sweeps=engine.sweeps, chi=int(max(psi.chi)),
                              delta_E_per_sweep=_last(engine, 'Delta_E'),
                              delta_S_per_sweep=_last(engine, 'Delta_S'),
                              max_trunc_err=_last(engine, 'max_trunc_err'),
                              seconds=perf_counter()-start)), flush=True)
        raise
    seconds = perf_counter() - start
    native = engine.get_resume_data()
    state = state.copy()
    state.canonical_form(renormalize=False)
    state.norm = 1.
    # Independent energy expectation evaluated on the returned canonical MPS.
    e_bulk = float(np.real(model.H_MPO.expectation_value(state)))
    bond = schmidt_cut(state, 0)
    rho = state.expectation_value('Nhat')
    estimator_delta = abs(float(E) - e_bulk)
    info = dict(
        energy=float(E), bulk_energy=e_bulk, energy_estimator_disagreement=estimator_delta,
        seconds=seconds, initialization_seconds=init_sec, sweeps=engine.sweeps,
        interval=interval, chi=int(max(state.chi)), mpo_chi=int(max(model.H_MPO.chi)),
        converged=bool(engine.is_converged()), mixer_active=engine.mixer is not None,
        max_E_err=max_E_err, max_S_err=max_S_err,
        delta_E_per_sweep=_last(engine, 'Delta_E'), delta_S_per_sweep=_last(engine, 'Delta_S'),
        max_local_overlap_change=engine.local_overlap_change,
        max_trunc_err=_last(engine, 'max_trunc_err'),
        n_atom=np.asarray(rho).tolist(), q_mean=bond['q_mean'],
        entropy=np.asarray(state.entanglement_entropy()).tolist())
    return state, native, info


def report(label, info, reference=None, **metadata):
    if reference is not None:
        info = dict(info, reference_energy=reference,
                    bulk_error=abs(info['bulk_energy'] - reference))
    print(json.dumps(dict(label=label, tenpy=tenpy_version, blas_threads=1,
                          **metadata, **info), allow_nan=False), flush=True)


def toys(args):
    common = dict(chi=args.chi, sweeps=args.sweeps, charge=1)
    phi = 0.45
    first = charge_pump_toy_spec(phi)
    warm, native, baseline = solve(first, mixer=True, **common)
    report('gapped mixer default', baseline, toy_energy(phi))
    for mixer in (False, 'DensityMatrixMixer', 'SubspaceExpansion'):
        _, _, row = solve(first, mixer=mixer, mixer_window=3 if mixer else None, **common)
        report(f'gapped mixer {mixer}', row, toy_energy(phi))

    for phi in (phi, 2.4):
        # Paired cache replay is allowed only at unchanged H in production.
        # Reusing it for changed H below is a deliberately invalid control.
        spec = charge_pump_toy_spec(phi)
        for caption, psi, data in (
                ('fresh LP/RP', warm, None),
                ('replayed LP/RP', native['psi'], {'init_env_data': native['init_env_data']})):
            for n in (1, args.sweeps):
                _, _, row = solve(spec, **dict(common, warm=psi, resume_data=data, sweeps=n))
                report(caption, row, toy_energy(phi), phi=phi, budget=n)

    weak = dict(delta=.035, staggering=.06)
    weak_spec = charge_pump_toy_spec(.45, **weak)
    for label, entropy_tolerance in (('energy + entropy', 1.e-5), ('energy only', 1.e9)):
        _, _, row = solve(weak_spec, max_E_err=1.e-6, max_S_err=entropy_tolerance, **common)
        report('weak gap ' + label, row, toy_energy(.45, **weak))
    dimer = from_rydberg_cell(
        [dict(id=i, delta_mhz=10. if i % 2 else 0.) for i in range(4)],
        [dict(i=0, j=2, J=1.)])
    for mixer in (False, True, 'SubspaceExpansion'):
        _, _, row = solve(dimer, mixer=mixer, **common)
        report(f'nonlocal dimer mixer {mixer}', row, -.25)
    if args.stress_cache:
        cache_controls(common)


def cache_controls(common):
    # A diagonal virtual-bond rotation preserves the MPS and its conserved
    # legs but changes the gauge of an old LP/RP pair. This is not a valid
    # operation to apply to a restart payload.
    model = charge_pump_toy_spec(1.5)
    _, native, _ = solve(model, **common)
    original = native['psi']
    regauged = original.copy()
    phase = np.exp(1j * np.linspace(0., 7., regauged.get_B(0).get_leg('vL').ind_len))
    regauged.set_B(-1, regauged.get_B(-1, form='B').scale_axis(phase, 'vR'))
    regauged.set_B(0, regauged.get_B(0, form='B').scale_axis(phase.conj(), 'vL'))
    h = infinite_model(model, charge_sector=1).H_MPO
    delta = float(abs(h.expectation_value(original) - h.expectation_value(regauged)))
    replay = {'init_env_data': native['init_env_data']}
    for label, psi, data in (('matching raw MPS', original, replay),
                             ('invalid gauge replay', regauged, replay),
                             ('fresh after regauge', regauged, None)):
        _, _, row = solve(model, **dict(common, sweeps=1, warm=psi, resume_data=data))
        report(label, row, toy_energy(1.5), initial_energy_difference_after_gauge=delta)

    def long_range(v):
        return from_rydberg_cell(
            [dict(id=0, delta_mhz=.1), dict(id=1, delta_mhz=-.1)],
            [dict(i=0, j=1, J=1.), dict(i=0, j=0, dx=4, V=v),
             dict(i=1, j=1, dx=4, V=.1), dict(i=1, j=0, dx=1, J=.2)])

    warm, native, _ = solve(long_range(1.5), **common)
    replay = {'init_env_data': native['init_env_data']}
    for label, psi, data in (('fresh after V sign flip', warm, None),
                             ('invalid replay after V sign flip', native['psi'], replay)):
        _, _, row = solve(long_range(-1.5), **dict(common, sweeps=1, warm=psi, resume_data=data))
        report(label, row)


def cylinder(args):
    sys.path.append(str(args.research_root.resolve() / 'src'))
    project = importlib.import_module('fci_cylinder_pump')
    geom = project.make_cylinder(project.load_geometry(), args.nc, cutoff=args.cutoff)
    metadata = dict(nc=args.nc, n_sites=geom['n_cross'], cutoff=args.cutoff)
    print(json.dumps(dict(stage='building cylinder solver', sweep_cap=args.sweeps,
                          chi_max=args.chi, **metadata)), flush=True)
    options = dict(chi=args.chi, charge=args.nc // 2, sweeps=args.sweeps)
    phi0 = args.phi_pi * np.pi
    state, _, row = solve(fluxed_spec(geom['spec'], phi0), **options)
    report('cylinder cold', row, phi=phi0, **metadata)
    converged = row['converged']
    for offset in args.offset_pi:
        angle = phi0 + offset * np.pi
        spec = fluxed_spec(geom['spec'], angle)
        initial, initial_converged = state, converged
        reference = None
        for interval in args.intervals:
            result, _, row = solve(spec, warm=initial, interval=interval, **options)
            if reference is None:
                reference = row
                state, converged = result, row['converged']
            else:
                row['reference_comparison'] = dict(
                    interval=reference['interval'], converged=reference['converged'],
                    bulk_energy_difference=abs(row['bulk_energy'] - reference['bulk_energy']),
                    max_local_difference=float(max(abs(np.asarray(row['n_atom']) -
                                                      np.asarray(reference['n_atom'])))),
                    max_entropy_difference=float(max(abs(np.asarray(row['entropy']) -
                                                        np.asarray(reference['entropy'])))),
                    cut_population_mod_integer_difference=float(
                        abs((.5 * (row['q_mean'] - reference['q_mean']) + .5) % 1 - .5)))
            report('cylinder warm same criterion', row, phi=angle,
                   warm_from_converged=initial_converged, **metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--research-root', type=Path)
    parser.add_argument('--nc', type=int, default=6)
    parser.add_argument('--chi', type=int, default=16)
    parser.add_argument('--sweeps', type=int, default=24)
    parser.add_argument('--cutoff', type=float, default=64.)
    parser.add_argument('--phi-pi', type=float, default=0.)
    parser.add_argument('--offset-pi', type=float, nargs='+', default=[.05, .10])
    parser.add_argument('--intervals', type=int, nargs='+', default=[1, 5])
    parser.add_argument('--stress-cache', action='store_true',
                        help='run additional invalid environment replay controls on small models')
    args = parser.parse_args()
    if args.research_root and (args.nc < 2 or args.nc % 2):
        parser.error('use an even circumference for the one-cell charge sector')
    if min(args.chi, args.sweeps, *args.intervals) < 1:
        parser.error('chi, sweeps and cadence must be positive')
    logging.getLogger('tenpy.algorithms.dmrg').setLevel(logging.ERROR)
    with temporary_level(2), threadpool_limits(limits=1, user_api='blas'):
        (cylinder if args.research_root else toys)(args)


if __name__ == '__main__':
    main()
