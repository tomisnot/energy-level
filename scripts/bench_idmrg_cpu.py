"""Measure CPU sweep cost on the external 06 BBA-Lieb cylinder, without writing its data.

Run e.g. `python scripts/bench_idmrg_cpu.py --research-root <06-directory>`.
The measured runs all start from the same warmed MPS. Short sweep counts are
for timing only; this benchmark does not measure ground-state convergence.
"""
from __future__ import annotations

import argparse
import cProfile
import logging
from pathlib import Path
import pstats
from statistics import median
import sys
from time import perf_counter
import warnings

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits


def bench(args):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.path.insert(0, str(args.research_root.resolve() / 'src'))
    from fci_cylinder_pump import load_geometry, make_cylinder
    from src.core.manybody.idmrg import infinite_model
    from src.core.manybody.idmrg_measure import finalize_infinite_mps
    from src.core.manybody.pump import fluxed_spec
    from tenpy import __version__
    from tenpy.algorithms.dmrg import TwoSiteDMRGEngine
    from tenpy.networks.mps import MPS
    from tenpy.tools.optimization import have_cython_functions, temporary_level

    logging.getLogger('tenpy.algorithms.dmrg').setLevel(logging.ERROR)
    warnings.filterwarnings('ignore', message='The method `correlation_length` is deprecated')
    warnings.filterwarnings('ignore', message='Maximum truncation error')
    print('TeNPy', __version__, 'Cython', have_cython_functions,
          'BLAS', [(item['internal_api'], item['version'], item['num_threads'])
                   for item in threadpool_info()], flush=True)
    geo = load_geometry()
    for nc in args.nc:
        cyl = make_cylinder(geo, nc, cutoff=args.cutoff)
        n, charge = cyl['n_cross'], nc // 2
        spec = fluxed_spec(cyl['spec'], 0.37)
        models, build_times = {}, {}
        for method in dict.fromkeys(['tenpy', *args.mpo_method]):
            tick = perf_counter()
            models[method] = infinite_model(spec, charge_sector=charge, mpo_method=method)
            build_times[method] = perf_counter() - tick
            diag = getattr(models[method], 'el_mpo_diagnostics', {})
            print(f'MPO {method}: max bond {max(models[method].H_MPO.chi)}, '
                  f'build={build_times[method]:.3f}s, {diag}', flush=True)
        model = models['tenpy']
        sites = model.lat.mps_sites()
        g, r = np.argsort(np.diag(sites[0].get_op('Nhat').to_ndarray()).real)
        psi = MPS.from_product_state(sites, [int(r)] * charge + [int(g)] * (n - charge),
                                     bc='infinite', unit_cell_width=n, dtype=complex)
        for chi in args.chi:
            base = dict(combine=True, mixer=False, N_sweeps_check=1,
                        max_sweeps=args.sweeps, min_sweeps=args.sweeps,
                        trunc_params=dict(chi_max=chi, trunc_cut=1e-10),
                        max_trunc_err=None)  # This is not a converged reference run.
            with temporary_level(2), threadpool_limits(limits=1, user_api='blas'):
                warm = TwoSiteDMRGEngine(psi.copy(), model, {
                    **base, 'max_sweeps': args.warmup, 'min_sweeps': args.warmup})
                _, ready = warm.run()
            print('cylinder nc', nc, 'sites', n, 'charge', charge,
                  'chi start/limit', max(ready.chi), chi, 'MPO maximum', max(model.H_MPO.chi),
                  flush=True)
            ref = None
            cases = [(method, t, True, 2) for method in args.mpo_method for t in args.threads]
            if args.compare_combine:
                cases.append(('tenpy', 1, False, 2))
            if args.compare_unsafe:
                cases.append(('tenpy', 1, True, 3))
            for method, threads, combine, level in cases:
                times, post, fast_post, deviations, energies, iterations = [], [], [], [], [], []
                with temporary_level(level), threadpool_limits(limits=threads, user_api='blas'):
                    for _ in range(args.repeat):
                        run = TwoSiteDMRGEngine(ready.copy(), models[method], {**base, 'combine': combine})
                        tick = perf_counter()
                        energy, state = run.run()
                        times.append(perf_counter() - tick)
                        tick = perf_counter()
                        legacy = state.copy()
                        legacy.canonical_form(renormalize=False)
                        legacy.norm = 1.
                        xi = legacy.correlation_length()
                        err = max(np.max(legacy.norm_test()),
                                  abs(legacy.overlap(legacy, understood_infinite=True, charge_sector=0) - 1))
                        sample = np.r_[float(energy), legacy.expectation_value('Nhat'),
                                       legacy.entanglement_entropy(), xi]
                        post.append(perf_counter() - tick)
                        tick = perf_counter()
                        canonical, canon_error, transfer_error, fast_xi = finalize_infinite_mps(state)
                        fast_sample = np.r_[float(energy), canonical.expectation_value('Nhat'),
                                            canonical.entanglement_entropy(), fast_xi]
                        fast_post.append(perf_counter() - tick)
                        np.testing.assert_allclose(fast_sample, sample, atol=1e-8, rtol=1e-7)
                        if ref is None:
                            ref = sample.copy()
                        deviations.append(float(np.max(abs(sample - ref))))
                        energies.append(float(energy))
                        iterations.append(int(np.sum(run.update_stats['N_lanczos'])))
                    print(f'mpo={method} threads={threads:2d} combine={combine} opt={level} '
                          f'sweeps={run.sweeps} actual_chi={max(state.chi)} '
                          f'run={median(times):.3f}s post={median(post):.3f}s → {median(fast_post):.3f}s '
                          f'lanczos_steps={iterations} E={energies[-1]:+.12g} '
                          f'max_delta={max(deviations):.3g} norm_err={err:.3g}/{max(canon_error, transfer_error):.3g}',
                          flush=True)
            if args.profile:
                with temporary_level(2), threadpool_limits(limits=1, user_api='blas'):
                    run = TwoSiteDMRGEngine(ready.copy(), model, base)
                    with cProfile.Profile() as profiler:
                        run.run()
                    stats = pstats.Stats(profiler)
                    stats.sort_stats('cumulative').print_stats(20)
                    stats.sort_stats('tottime').print_stats(20)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--research-root', type=Path, required=True)
    parser.add_argument('--nc', type=int, nargs='+', default=[2])
    parser.add_argument('--chi', type=int, nargs='+', default=[24])
    parser.add_argument('--cutoff', type=float, default=64.)
    parser.add_argument('--sweeps', type=int, default=2)
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--threads', type=int, nargs='+', default=[1, 2, 4, 8, 16])
    parser.add_argument('--mpo-method', nargs='+', choices=('tenpy', 'exact_sparse'),
                        default=['tenpy'])
    parser.add_argument('--repeat', type=int, default=2)
    parser.add_argument('--profile', action='store_true')
    parser.add_argument('--compare-combine', action='store_true')
    parser.add_argument('--compare-unsafe', action='store_true')
    bench(parser.parse_args())
