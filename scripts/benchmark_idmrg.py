"""Benchmark the actual BBA–Lieb cylinder without writing to the research project."""
import argparse
import importlib
import json
import math
import os
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.manybody.idmrg import idmrg_ground_state
from src.core.manybody.pump import fluxed_spec, pump_sweep


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('research_root', type=Path)
    parser.add_argument('--nc', type=int, default=2)
    parser.add_argument('--cutoff', type=float, default=64.)
    parser.add_argument('--chi', type=int, default=16)
    parser.add_argument('--sweeps', type=int, default=10)
    parser.add_argument('--phi-pi', type=float, default=.73)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--diag', choices=('default', 'lanczos', 'ED_block', 'lowest_block',
                                           'cuda_lanczos', 'cuda_lanczos_mixed'),
                        default='default')
    parser.add_argument('--mpo', choices=('tenpy', 'exact_sparse'), default='tenpy')
    parser.add_argument('--check-every', type=int)
    parser.add_argument('--env-sweeps', type=int)
    parser.add_argument('--init-env', choices=('iterative', 'transfer', 'finite'), default='iterative')
    parser.add_argument('--verify-energy', action='store_true')
    parser.add_argument('--energy-tol', type=float)
    parser.add_argument('--entropy-tol', type=float)
    parser.add_argument('--trajectory', action='store_true')
    parser.add_argument('--checkpoint-prefix')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--cold-mixer', choices=('DensityMatrixMixer', 'SubspaceExpansion'))
    parser.add_argument('--mixer-sweeps', type=int)
    parser.add_argument('--seed', help='ordered g/r product seed of the repeated cell')
    parser.add_argument('--one-site', action='store_true',
                        help='measure warm one-site polishing after a separate two-site run')
    args = parser.parse_args()
    os.environ['EL_DMRG_BLAS_THREADS'] = str(args.threads)
    sys.path.append(str(args.research_root.resolve() / 'src'))
    project = importlib.import_module('fci_cylinder_pump')
    mixer_params = (dict(disable_after=args.mixer_sweeps)
                    if args.mixer_sweeps is not None else None)
    options = dict(charge_sector=args.nc//2, chi_max=args.chi, min_sweeps=2,
                   max_sweeps=args.sweeps, mixer=args.cold_mixer or False, cut=0, return_state=True,
                   diag_method=args.diag, mpo_method=args.mpo, check_every=args.check_every,
                   environment_sweeps=args.env_sweeps, initial_environment=args.init_env,
                   verify_energy=args.verify_energy, mixer_params=mixer_params, psi0=args.seed)
    with threadpool_limits(limits=args.threads):
        cyl = project.make_cylinder(project.load_geometry(), args.nc, cutoff=args.cutoff)
        if args.trajectory:
            from time import perf_counter
            started = perf_counter()
            out = pump_sweep(lambda phi: cyl['spec'], np.linspace(0., 4*np.pi, 9),
                charge_sector=args.nc//2, chi_max=args.chi, min_sweeps=2,
                max_sweeps=args.sweeps, mixer=False, cut=0, reverse=False, adaptive=False,
                cold_mixer=args.cold_mixer, psi0=args.seed,
                retain_states=False, checkpoint_prefix=args.checkpoint_prefix, resume=args.resume,
                solver_options=dict(diag_method=args.diag, mpo_method=args.mpo,
                    check_every=args.check_every, environment_sweeps=args.env_sweeps,
                    initial_environment=args.init_env, verify_energy=args.verify_energy,
                    energy_tol=args.energy_tol, entropy_tol=args.entropy_tol,
                    **({'mixer_params': mixer_params} if mixer_params is not None else {})),
                on_step=lambda direction, record: report(args, record, direction))
            print(json.dumps(dict(elapsed_seconds=perf_counter()-started,
                delta_Q=out['delta_Q'], branch_status=out['branch_status'],
                max_point_seconds=max(r['performance']['total_seconds'] for r in out['forward']),
                point_sweeps=[r['sweeps'] for r in out['forward']],
                convergence=[r['solver_converged'] for r in out['forward']])), flush=True)
            return
        spec = fluxed_spec(cyl['spec'], args.phi_pi*math.pi)
        result = idmrg_ground_state(spec, **options, energy_tol=args.energy_tol,
                                   entropy_tol=args.entropy_tol)
        report(args, result)
        if args.one_site:
            from tenpy.algorithms import dmrg
            # Diagnostic only: do not choose a solver solely by raw timing.
            spec = fluxed_spec(cyl['spec'], (args.phi_pi+.05)*math.pi)
            options['psi0'] = result['state']
            report(args, idmrg_ground_state(spec, **options), 'two-site warm')
            with patch.object(dmrg, 'TwoSiteDMRGEngine', dmrg.SingleSiteDMRGEngine):
                report(args, idmrg_ground_state(spec, **options), 'one-site warm')


def report(args, result, label='two-site cold'):
    print(json.dumps(dict(nc=args.nc, length=result['unit_cell_size'], max_chi=args.chi,
                          actual_chi=result['chi'], step=label, cutoff=args.cutoff,
                          phi=result.get('phi'), Q=result.get('Q'),
                          branch_reasons=result.get('reasons'),
                          sweeps=result['sweeps'], converged=result['solver_converged'],
                          energy=result['E_per_site'], schmidt_q=result['schmidt']['q_mean'],
                          occupations=np.asarray(result['n_atom']).tolist(),
                          sweeps_last_energy_change=result['error_report']['last_energy_change_per_site'],
                          sweeps_last_entropy_change=result['error_report']['last_entropy_change_per_sweep'],
                          growth_energy=result['error_report']['growth_energy_per_site'],
                          performance=result['performance'])), flush=True)


if __name__ == '__main__':
    main()
