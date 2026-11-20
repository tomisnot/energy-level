"""Fixed-charge rebind accuracy, storage modes and optional 24/4 profiling."""
import argparse
from copy import deepcopy
from itertools import combinations
from pathlib import Path
from statistics import median
from time import perf_counter
import sys

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.core.manybody.assemble import build_H_sparse
from src.core.manybody.fixed_charge import compile_fixed_charge
from src.core.manybody.matrix_free import check_number_conserving, number_sector_basis


def brute_h(calib, number):
    n = len(calib['atoms'])
    basis = sorted(sum(1 << (n - 1 - i) for i in sites)
                   for sites in combinations(range(n), number))
    index = {s: i for i, s in enumerate(basis)}
    H = np.zeros((len(basis), len(basis)), complex)
    for c, s in enumerate(basis):
        for i, atom in enumerate(calib['atoms']):
            if s & (1 << (n - 1 - i)):
                H[c, c] += atom.get('delta_mhz', 0.)
        for pair in calib['pairs']:
            mi, mj = [1 << (n - 1 - pair[label]) for label in ('i', 'j')]
            hop = pair.get('J', 0.)
            if (s & mi) and (s & mj):
                H[c, c] += pair.get('V', 0.)
            elif bool(s & mi) != bool(s & mj):
                H[index[s ^ mi ^ mj], c] += hop if s & mj else np.conj(hop)
    return basis, H


def expect_error(fn, kind, message):
    try:
        fn()
    except kind as exc:
        assert message in str(exc), exc
    else:
        raise AssertionError(f'expected {kind.__name__}: {message}')


def small():
    calib = {
        'atoms': [dict(id=i, pos=[i, 0., 0.], delta_mhz=0.017*i**2) for i in range(5)],
        'pairs': [dict(i=0, j=1, J=0.), dict(i=4, j=0, J=0.43-0.17j),
                  dict(i=1, j=2, J=0.42+0.13j, V=0.135), dict(i=4, j=2, V=-0.27)],
    }
    rebinding = deepcopy(calib)
    rebinding['pairs'][0]['J'] = 0.2-0.3j
    rebinding['pairs'][2]['J'] = 0.
    rebinding['atoms'][2]['pos'] = [2, 0.4, 0.]
    rebinding['atoms'][2]['delta_mhz'] = 0.1701
    rebinding['pairs'].reverse()
    bases, first = brute_h(calib, 2)
    _, next_h = brute_h(rebinding, 2)
    for storage in ('csr', 'indexed', 'matrix_free'):
        plan = compile_fixed_charge(calib, 2, storage=storage)
        np.testing.assert_array_equal(plan.basis, bases)
        h = plan.hamiltonian(calib)
        h2 = plan.hamiltonian(rebinding)
        np.testing.assert_allclose(h2 @ np.eye(len(bases)), next_h, atol=1e-14)
        np.testing.assert_allclose(h @ np.eye(len(bases)), first, atol=1e-14)
        np.testing.assert_allclose(h2 @ np.arange(len(bases)),
                                   h2.H @ np.arange(len(bases)) if storage != 'csr'
                                   else h2.conj().T @ np.arange(len(bases)), atol=1e-14)
        a, b = plan.fingerprints(calib), plan.fingerprints(rebinding)
        assert a['structure'] == b['structure']
        assert a['geometry'] != b['geometry'] and a['coefficients'] != b['coefficients']
        changed = {**calib, 'pairs': calib['pairs'][1:]}
        expect_error(lambda: plan.hamiltonian(changed), ValueError, '重新编译')
        for number in (0, 5):
            _, exact = brute_h(calib, number)
            spin = compile_fixed_charge(calib, number, storage=storage)
            np.testing.assert_allclose(spin.hamiltonian(calib) @ np.ones(1), exact[:, 0])
    assert np.array_equal(number_sector_basis(63, 62),
                          [((1 << 63) - 1) ^ (1 << p) for p in reversed(range(63))])
    bad = {**calib, 'pairs': [{**calib['pairs'][0], 'A': 0.1}, *calib['pairs'][1:]]}
    expect_error(lambda: check_number_conserving(bad), ValueError, 'I3')
    expect_error(lambda: plan.hamiltonian(bad), ValueError, 'A=0')
    expect_error(lambda: compile_fixed_charge(calib, 2, memory_budget_mb=1e-4),
                 MemoryError, '并发副本')
    limit = plan.storage_estimates['matrix_free'] / 2**20
    assert compile_fixed_charge(calib, 2, memory_budget_mb=limit).storage == 'matrix_free'
    print('PASS fixed-charge CSR, indexed and on-demand coefficients against independent H')


def ring(n, angle):
    return dict(
        atoms=[dict(id=i, delta_mhz=0.37*np.cos(2*np.pi*i/n) + 0.2*np.sin(i)) for i in range(n)],
        pairs=[dict(i=i, j=(i+1) % n, J=complex(-np.exp(1j*angle/n)),
                    V=0.29) for i in range(n)],
    )


def eig_profile(h, seed, tol, k=2):
    count = 0

    def mv(v):
        nonlocal count
        count += 1
        return h @ v

    lo = LinearOperator(h.shape, matvec=mv, dtype=h.dtype)
    rng = np.random.default_rng(seed)
    v0 = rng.normal(size=h.shape[0]) + 1j*rng.normal(size=h.shape[0])
    tick = perf_counter()
    vals, vecs = eigsh(lo, k=k, which='SA', ncv=32, v0=v0, tol=tol)
    order = vals.argsort()
    vals, vecs = vals[order], vecs[:, order]
    residual = np.linalg.norm(h @ vecs - vecs*vals, axis=0).max()
    return vals, vecs, count, float(residual), perf_counter() - tick


def profile():
    from threadpoolctl import threadpool_limits
    import tracemalloc

    models = [ring(24, angle) for angle in (0.29, 0.74, 1.29, 2.17)]
    with threadpool_limits(limits=1):
        for mode in ('rebuild', 'csr', 'indexed'):
            tick = perf_counter()
            tracemalloc.start()
            if mode == 'rebuild':
                basis = number_sector_basis(24, 4)
                build = lambda c: build_H_sparse(c, delta=[a['delta_mhz'] for a in c['atoms']],
                                                 basis_indices=basis)
            else:
                plan = compile_fixed_charge(models[0], 4, storage=mode, krylov_vectors=32)
                build = plan.hamiltonian
            compile_time = perf_counter() - tick
            builds, solves, iters, residuals, eigens = [], [], [], [], []
            for model in models:
                tick = perf_counter()
                h = build(model)
                builds.append(perf_counter() - tick)
                vals, vecs, calls, residual, elapsed = eig_profile(h, 239, 1e-9)
                solves.append(elapsed)
                iters.append(calls)
                residuals.append(residual)
                eigens.append((vals, vecs))
            mib = tracemalloc.get_traced_memory()[1] / 2**20
            tracemalloc.stop()
            if mode == 'rebuild':
                reference = eigens
            else:
                for (ev, U), (ev_ref, V) in zip(eigens, reference):
                    np.testing.assert_allclose(ev, ev_ref, atol=1e-8, rtol=0.)
                    np.testing.assert_allclose(np.linalg.svd(V.conj().T @ U, compute_uv=False),
                                               1., atol=1e-8, rtol=0.)
            print(f'24/4 {mode}: compile={compile_time:.3f}s, '
                  f'median build={median(builds):.4f}s, eig={median(solves):.3f}s, '
                  f'peak tracked={mib:.1f} MiB, matvecs={iters}, residual={max(residuals):.2g}')
        big = ring(30, .42)
        expect_error(lambda: compile_fixed_charge(big, 6, memory_budget_mb=256),
                     MemoryError, '593775')
        # Compilation-only comparison: use the dimensions and sparsity bound
        # without running an expensive 30/6 multipoint sweep.
        plan = compile_fixed_charge(big, 6, storage='matrix_free')
        print('30/6 estimated peaks (MiB):', {k: round(v/2**20, 1)
                                               for k, v in plan.storage_estimates.items()})


def profile_large():
    """One symmetric 30/6 point; do not infer the speed of disordered scans."""
    from threadpoolctl import threadpool_limits
    import tracemalloc

    from src.core.manybody.translation_symmetry import (TranslationSymmetry,
                                                       SpectrumOptions)

    n, ncv = 30, 16
    model = dict(atoms=[{} for _ in range(n)], pairs=[
        dict(i=i, j=(i+1) % n, V=0.29, J=-1.) for i in range(n)
    ])
    with threadpool_limits(limits=1):
        tracemalloc.start()
        tick = perf_counter()
        plan = compile_fixed_charge(model, 6, storage='csr', krylov_vectors=ncv,
                                    memory_budget_mb=768)
        H = plan.hamiltonian(model)
        sym = TranslationSymmetry.from_site_permutation(
            plan.basis, (np.arange(n) + 3) % n)
        solve_at = perf_counter()
        # The Hamiltonian is irreducible with real nonpositive off-diagonals,
        # hence the unique positive ground state is invariant under translation.
        grouped = sym.block_spectrum(H, 0, SpectrumOptions(
            k=1, symmetry_tol=1e-13, memory_budget_mb=512, ncv=ncv))[0]
        print(f'30/6 CSR + m=0: prepare={solve_at - tick:.2f}s, '
              f'solve={perf_counter() - solve_at:.2f}s, E0={grouped:.12f}, '
              f'peak tracked={tracemalloc.get_traced_memory()[1]/2**20:.1f} MiB',
              flush=True)
        del H, plan, sym
        tracemalloc.stop()
        tracemalloc.start()
        tick = perf_counter()
        plan = compile_fixed_charge(model, 6, storage='matrix_free', krylov_vectors=ncv,
                                    memory_budget_mb=512)
        op = plan.hamiltonian(model)
        v0 = np.ones(plan.dim)
        solve_at = perf_counter()
        vals, vecs = eigsh(op, k=1, ncv=ncv, which='SA', v0=v0, tol=1e-7)
        residual = np.linalg.norm(op @ vecs[:, 0] - vals[0]*vecs[:, 0])
        print(f'30/6 matrix-free: prepare={solve_at - tick:.2f}s, '
              f'solve={perf_counter() - solve_at:.2f}s, E0={vals[0]:.12f}, '
              f'residual={residual:.2g}, '
              f'peak tracked={tracemalloc.get_traced_memory()[1]/2**20:.1f} MiB')
        tracemalloc.stop()
        assert abs(grouped - vals[0]) < 1e-7 and residual < 2e-6


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--benchmark', action='store_true')
    cli.add_argument('--large', action='store_true', help='also solve a 30/6 ring (about one minute)')
    args = cli.parse_args()
    small()
    if args.benchmark:
        profile()
    if args.large:
        profile_large()
