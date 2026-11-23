# -*- coding: utf-8 -*-
"""Bound modes of an isolated channel of the spatial Floquet Hamiltonian."""
import numpy as np
import scipy.sparse as sp
from scipy import fft
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import LinearOperator, cg, eigsh, gmres

from .grid_bound_modes import PackedModes, orthogonalizer
from .grid_subspace import ReachableBlocks
from .evolve_util import CONV

def _solve(operator, rhs, preconditioner, solver, tolerance):
    if not np.any(rhs):
        return np.zeros_like(rhs)
    value, status = solver(operator, rhs, M=preconditioner, rtol=tolerance,
                           atol=0.0, maxiter=160)
    if status != 0:
        raise RuntimeError('grid 束缚态线性求解未收敛（%s: %s）'
                           % (solver.__name__, status))
    return value


def _bound_partition(diagonal, coupling, primary, kinetic):
    """Choose the channels solved together and enclose the two sides of Q."""
    kmin, kmax = kinetic.min(), kinetic.max()
    magnitude = np.abs(coupling)
    primary = np.asarray(primary, dtype=int)
    active = np.zeros(len(diagonal), dtype=bool)
    active[primary] = True
    seeds = active.copy()
    # Equal asymptotic thresholds belong to the same spectral problem.
    active |= diagonal == 0.
    while True:
        p = np.r_[primary, np.flatnonzero(active & ~seeds)]
        lower = np.flatnonzero((diagonal < 0.) & ~active)
        upper = np.flatnonzero((diagonal >= 0.) & ~active)
        below = (diagonal[lower] + kmax + magnitude[np.ix_(lower, lower)].sum(axis=1)
                 ).max(initial=-np.inf)
        upper_edges = diagonal[upper] + kmin - magnitude[np.ix_(upper, upper)].sum(axis=1)
        above = upper_edges.min(initial=np.inf)
        if above <= 0.:
            active[upper[upper_edges <= 0.]] = True
            continue

        # At energies in (below, above), the lower block is negative and the
        # upper block is positive. Eliminating the lower block can only reduce
        # the complement's contribution to attraction in the main block.
        to_upper = coupling[np.ix_(upper, p)]
        feedback = to_upper.conj().T @ (to_upper / upper_edges[:, None])
        local = np.diag(diagonal[p]) + coupling[np.ix_(p, p)] - feedback
        # The minimum eigenvalue is concave in field amplitude between zero
        # and peak. The local optical phase is a unitary photon-sector gauge.
        lowering = max(0., -np.linalg.eigvalsh(local)[0])
        depth = max(0., lowering - kmin)
        near = upper_edges <= depth
        if np.any(near):
            active[upper[near]] = True
            continue
        if below >= -depth:
            raise ValueError('grid 连通补空间的低阈值谱可能进入目标能窗'
                             '（谱上界 %.6g MHz，能窗下界 %.6g MHz）。'
                             '请使用共同的束缚阈值或有限时间读出' % (below, -depth))
        sigma = -max(1.05 * depth, 1e-10)
        if sigma <= below:
            sigma = (below - depth) / 2.

        # Bounds on V projected onto the positive and negative spectra of Q.
        # The mixing of Q's two sides is bounded by their Sylvester gap.
        norm_high = np.linalg.norm(to_upper, 'fro')
        norm_low = np.linalg.norm(coupling[np.ix_(lower, p)], 'fro')
        cross = np.linalg.norm(coupling[np.ix_(lower, upper)], 'fro')
        mixing = min(1., cross / (above - below))
        high = (norm_high + mixing * norm_low) / above
        low = (norm_low + mixing * norm_high) / (sigma - below)
        amplitude = min(1., np.hypot(high, low))
        return np.r_[p, lower, upper], len(p), sigma, amplitude, below, above, depth


def _scalar_shift(diagonal, coupling, kinetic):
    """Retain the established shift for an already isolated scalar solve."""
    row_bound = np.abs(coupling[1:, 1:]).sum(axis=1)
    distance = np.maximum(kinetic.min() + diagonal[1:], -kinetic.max() - diagonal[1:])
    gap = (distance - row_bound).min()
    if gap <= 0.:
        return None
    scale = 4. * np.linalg.norm(coupling[1:, 0])**2
    legacy_gap = distance.min() - row_bound.max()
    depth = scale / gap
    if legacy_gap > 0. and scale / legacy_gap < gap / 2.:
        depth = scale / legacy_gap
    return -max(depth, 1e-8) if depth < gap / 2. else None


def bound_modes(g, geometry, shifts, ops, channel, amplitude, *,
                max_modes=64, edge_tolerance=0.01, check_cancel=lambda: None,
                fft_workers=None, compact=False, graph=None, reduction=None, report=None,
                projector=False):
    """Return the bound spectrum for targets in one connected component.

    Kinetic energy and all connected photon/internal components remain in H.
    The Schur complement applies the shifted inverse. With projector enabled,
    return that operator and its channel map for direct spectral quadrature.
    """
    if len(ops) != 1 or not np.isfinite(amplitude) or amplitude <= 0.0:
        raise ValueError('grid 束缚态需要一束固定非零振幅的高斯阱光')
    _, raising, profile = ops[0]
    if profile is None:
        raise ValueError('grid 束缚态需要空间局域的高斯阱光')
    full_shape = tuple(g['n' + axis] for axis in 'xyz')
    shape = tuple(length - 1 for length in full_shape)
    interior = (slice(1, None),) * 3
    size = int(np.prod(shape))
    profile = amplitude * np.broadcast_to(profile, full_shape)[interior]
    channels = np.atleast_1d(channel)
    reference_channel = channels[np.argmin(geometry['diag'][channels])]
    compact = compact or reduction is not None or projector
    if compact or graph is not None:
        graph = graph if graph is not None else ReachableBlocks(
            [(ops[0][0], sp.csr_matrix(raising), profile)], geometry['dim'])
        connected, _ = graph.close(np.array([reference_channel]), (0,))
    else:
        dense = raising.toarray() if sp.issparse(raising) else raising
        _, labels = connected_components(sp.csr_matrix(np.abs(dense) + np.abs(dense.T)))
        connected = np.flatnonzero(labels == labels[reference_channel])
    if not np.all(np.isin(channels, connected)):
        raise ValueError('grid 束缚模的目标须属于同一 Floquet 连通块')
    channels = np.r_[reference_channel, channels[channels != reference_channel]]
    other = connected[~np.isin(connected, channels)]
    selected = np.r_[channels, other]
    if report is not None:
        report.update(global_channels=geometry['dim'], connected_channels=len(selected),
                      accepted_dimension=len(selected), expansions=0, method='exact',
                      connected_unknowns=size * len(selected), accepted_unknowns=size * len(selected),
                      primary_channels=channels.tolist(), primary_dimension=len(channels),
                      threshold_channel=int(reference_channel), edge_weights=[])
    if len(selected) == 1:
        if projector:
            if report is not None:
                report['method'] = 'lanczos_projector'
            return None, None
        if compact:
            return np.empty(0), PackedModes(selected, np.empty((0, *full_shape, 1), complex))
        return np.empty(0), np.empty((0, *full_shape, geometry['dim']), complex)
    if sp.issparse(raising):
        raising = raising[selected][:, selected].toarray()
    else:
        raising = raising[np.ix_(selected, selected)]
    reference = geometry['diag'][reference_channel]
    diagonal = (geometry['diag'][selected] - reference)
    # The spectral box uses zero Dirichlet boundaries. A free periodic box
    # contains a constant mode that any weak attractive field shifts below zero.
    k_axes = np.ix_(*(np.pi * np.arange(1, count) / (count * g['d' + axis])
                      for count, axis in zip(full_shape, 'xyz')))
    kinetic = g['kinetic_coefficient'] * sum(axis ** 2 for axis in k_axes)
    peak = np.abs(profile).max()
    coupling = peak * (raising + raising.conj().T)
    weight = np.abs(coupling[1:, 0])
    threshold = diagonal[1:]
    direct = weight != 0.0
    if report is not None:
        report['indirect_lower_thresholds'] = int(np.count_nonzero(~direct & (threshold <= 0)))
    if np.any(threshold[direct] < 0.0):
        raise ValueError('grid 阱的目标 Floquet 通道直接耦合到开放通道；需有限时间的重捕获读出')
    if not np.any(direct):
        raise ValueError('grid 阱光在空间网格上没有非零目标耦合')
    if not projector:
        max_modes = int(max_modes)
        if max_modes < 1 or max_modes >= size - 1:
            raise ValueError('grid 束缚态 max_modes 须在 1 和格点数-2 之间')
    if reduction is not None:
        from .grid_bound_reduction import reduction_budget, try_local_schur

        budget = reduction_budget(reduction)
        fallback_exact = reduction.get('fallback_exact', True)
        if len(channels) == 1 and not np.any(threshold == 0.):
            result = try_local_schur(g, geometry, shifts, selected, raising, profile, diagonal,
                                     kinetic, budget, fallback_exact, max_modes, edge_tolerance,
                                     check_cancel, fft_workers, report)
            if result is not None:
                return result
        else:
            if not fallback_exact:
                raise ValueError('grid 局域 Schur 约化需要单一非简并目标通道')
            if report is not None:
                report['reduction_rejection'] = '目标束缚阈值涉及多个通道'
        if report is not None:
            report['expansions'] = 1

    order, p_dim, sigma, complement_weight, below, above, depth = _bound_partition(
        diagonal, coupling, np.arange(len(channels)), kinetic)
    scalar_shift = _scalar_shift(diagonal, coupling, kinetic) if p_dim == 1 and not projector else None
    if scalar_shift is not None:
        sigma = scalar_shift
    selected = selected[order]
    raising = raising[np.ix_(order, order)]
    diagonal = diagonal[order]
    if report is not None:
        report.update(primary_channels=selected[:p_dim].tolist(), primary_dimension=p_dim,
                      threshold_channel=int(reference_channel),
                      complement_lower_top_mhz=None if not np.isfinite(below) else float(below),
                      complement_upper_bottom_mhz=None if not np.isfinite(above) else float(above))
    if projector and depth == 0.:
        if report is not None:
            report['method'] = 'lanczos_projector'
        return None, None
    free = kinetic[..., None] + diagonal
    free -= sigma
    coords = np.ix_(*(g[a][1:] for a in 'xyz'))
    gauge = np.exp(1j * sum(coordinate[..., None] * shifts[selected, ai]
                            for ai, coordinate in enumerate(coords)))
    dim = len(selected)
    q_dim = dim - p_dim
    plus = raising[p_dim:, p_dim:]
    sparse_q = compact and dim >= 32 and np.count_nonzero(plus) < plus.size / 3
    negative = plus.conj().T
    sparse_plus = sp.csr_matrix(plus) if sparse_q else None
    sparse_negative = sp.csr_matrix(negative) if sparse_q else None
    profile = profile[..., None]
    reverse_profile = profile.conj()
    has_q_coupling = np.any(plus)
    primary_gauge = gauge[..., :p_dim] if np.any(shifts[selected[:p_dim]]) else None
    complement_gauge = gauge[..., p_dim:]
    primary_field = raising[:p_dim, :p_dim]
    qp = raising[p_dim:, :p_dim]
    pq = raising[:p_dim, p_dim:]
    if p_dim == 1:
        # The scalar Schur solve reuses the position-dependent off-diagonal.
        v = profile * qp[:, 0] + reverse_profile * pq[0].conj()
        vc = v.conj()
    spatial_axes = (0, 1, 2)
    use_sine = not has_q_coupling

    def to_sine(value):
        return fft.dstn(value, type=1, norm='ortho', axes=spatial_axes,
                        workers=fft_workers)

    def from_sine(value):
        return fft.idstn(value, type=1, norm='ortho', axes=spatial_axes,
                         workers=fft_workers)

    def spectral_apply(spatial, multiplier, phase=None):
        lab = spatial if phase is None else phase * spatial
        transformed = to_sine(lab)
        value = from_sine(multiplier * transformed)
        return value if phase is None else phase.conj() * value

    def q_matvec(flat):
        value = flat.reshape((*shape, q_dim))
        if sparse_q:
            columns = value.reshape(size, q_dim).T
            forward = (sparse_plus @ columns).T.reshape(value.shape)
            reverse = (sparse_negative @ columns).T.reshape(value.shape)
        else:
            forward, reverse = value @ plus.T, value @ negative.T
        coupled = profile * forward + reverse_profile * reverse
        return (spectral_apply(value, free[..., p_dim:], complement_gauge) + coupled).ravel()

    nq = q_dim * size
    q_op = LinearOperator((nq, nq), matvec=q_matvec, dtype=complex)
    q_inv_free = 1.0 / free[..., p_dim:]
    q_pre = LinearOperator(
        (nq, nq), dtype=complex,
        matvec=lambda flat: spectral_apply(flat.reshape((*shape, q_dim)),
                                            q_inv_free, complement_gauge).ravel())

    def q_solve(value):
        if not q_dim:
            return value
        if not has_q_coupling:
            # The excluded block has no field coupling of its own. Its
            # Fourier-sine preconditioner is the exact inverse.
            return spectral_apply(value, q_inv_free, complement_gauge)
        return _solve(q_op, value.ravel(), q_pre, gmres, 1e-11).reshape((*shape, q_dim))

    def a_to_q(a):
        if p_dim == 1:
            return v * a
        return profile * (a @ qp.T) + reverse_profile * (a @ pq.conj())

    def q_to_a(q):
        if p_dim == 1:
            return (vc * q).sum(axis=-1, keepdims=True)
        return profile * (q @ pq.T) + reverse_profile * (q @ qp.conj())

    def a_coupling(a):
        if p_dim == 1:
            return 0.
        return profile * (a @ primary_field.T) + reverse_profile * (a @ primary_field.conj())

    def a_to_sine(value):
        return to_sine(value if primary_gauge is None else primary_gauge * value)

    def a_from_sine(value):
        spatial = from_sine(value)
        return spatial if primary_gauge is None else primary_gauge.conj() * spatial

    # Solve the Schur system in the orthonormal sine basis. The free term
    # and its preconditioner are diagonal there, avoiding extra transforms
    # on every CG iteration.
    a_free = free[..., :p_dim]
    a_free_flat = np.ascontiguousarray(a_free).ravel()
    primary_shape = (*shape, p_dim)

    def a_matvec(flat):
        a = flat.reshape(primary_shape)
        if not use_sine:
            return (spectral_apply(a, a_free, primary_gauge) + a_coupling(a)
                    - q_to_a(q_solve(a_to_q(a)))).ravel()
        a = a_from_sine(a)
        local = a_coupling(a) - q_to_a(q_solve(a_to_q(a)))
        return a_free_flat * flat + a_to_sine(local).ravel()

    n_primary = size * p_dim
    a_op = LinearOperator((n_primary, n_primary), matvec=a_matvec, dtype=complex)
    a_inv_free = 1.0 / a_free

    def precondition(flat):
        if use_sine:
            return a_inv_free.ravel() * flat
        return spectral_apply(flat.reshape(primary_shape), a_inv_free, primary_gauge).ravel()

    a_pre = LinearOperator((n_primary, n_primary), matvec=precondition, dtype=complex)

    def inverse(flat):
        check_cancel()
        value = flat.reshape((*shape, dim))
        q0 = q_solve(value[..., p_dim:])
        rhs = value[..., :p_dim] - q_to_a(q0)
        if use_sine:
            rhs = a_to_sine(rhs)
        a = _solve(a_op, rhs.ravel(), a_pre, cg, 1e-9).reshape(primary_shape)
        if use_sine:
            a = a_from_sine(a)
        out = np.empty_like(value)
        out[..., :p_dim] = a
        out[..., p_dim:] = q0 - q_solve(a_to_q(a))
        return out.ravel()

    def matvec(flat):
        value = flat.reshape((*shape, dim))
        out = np.empty_like(value)
        a = value[..., :p_dim]
        q = value[..., p_dim:]
        out[..., :p_dim] = spectral_apply(a, a_free, primary_gauge) + a_coupling(a) + q_to_a(q)
        if q_dim:
            out[..., p_dim:] = q_matvec(q.ravel()).reshape(q.shape) + a_to_q(a)
        return out.ravel() + sigma * flat

    total = size * dim
    if projector:
        from .grid_bound_projection import BoundSpectrum

        # The negative inverse maps sigma < E < 0 to eigenvalues below 1/sigma.
        op = LinearOperator((total, total), matvec=lambda v: -inverse(v), dtype=complex)
        if report is not None:
            report.update(method='lanczos_projector', shift_mhz=float(sigma),
                          complement_amplitude_bound=float(complement_weight))
        return None, BoundSpectrum(selected, gauge, op, 1. / sigma, complement_weight, p_dim)

    operator = LinearOperator((total, total), matvec=matvec, dtype=complex)
    inv = LinearOperator((total, total), matvec=inverse, dtype=complex)
    def solve_modes():
        # Increase the Ritz sample until it crosses the continuum threshold.
        count = min(8, max_modes + 1)
        while True:
            v0 = np.random.default_rng(0).normal(size=total)
            energies, vectors = eigsh(operator, k=count, sigma=sigma, OPinv=inv,
                                       which='LM' if scalar_shift is not None else 'LA',
                                       tol=1e-9, v0=v0)
            order = np.argsort(energies)
            energies, vectors = energies[order], vectors[:, order]
            if energies[-1] >= 0.0:
                break
            if count == max_modes + 1:
                raise ValueError('grid 束缚态超过 max_modes；请增加求解模态数')
            count = min(2 * count, max_modes + 1)
        negative_energy = energies < 0.0
        energies, vectors = energies[negative_energy], vectors[:, negative_energy]
        # Rotate the whole subspace to handle degenerate ARPACK vectors.
        if len(energies) > 1:
            orthogonal, _ = np.linalg.qr(vectors)
            projected = orthogonal.conj().T @ np.column_stack(
                [matvec(v) for v in orthogonal.T])
            energies, rotations = np.linalg.eigh(0.5 * (projected + projected.conj().T))
            vectors = orthogonal @ rotations
        return energies, vectors

    while True:
        energies, vectors = solve_modes()
        residuals = []
        for energy, vector in zip(energies, vectors.T):
            residual = np.linalg.norm(matvec(vector) - energy * vector)
            residuals.append(float(residual))
            if residual > max(1e-8, -1e-3 * energy):
                break
        else:
            break
        if use_sine or sparse_q:
            use_sine = False
            sparse_q = False
        else:
            raise RuntimeError('grid 束缚态本征对残差过大：%.3g MHz' % residual)

    if reduction is not None:
        tolerance, window = budget
        integral = CONV * window * max(residuals, default=0.0)
        if integral > tolerance:
            raise ValueError('grid 全连通求解的残差积分 %.6g 仍超过预算 %.6g'
                             % (integral, tolerance))
        if report is not None:
            report['residual_integral'] = integral
    modes = np.zeros((len(energies), *full_shape, dim if compact else geometry['dim']), complex)
    edges = []
    for i, (energy, vector) in enumerate(zip(energies, vectors.T)):
        mode = vector.reshape((*shape, dim)) / np.sqrt(g['dv'])
        rho = (np.abs(mode) ** 2).sum(axis=-1)
        edge = sum(np.take(rho, [0, -1], axis=i).sum() for i in range(3))
        if edge * g['dv'] > edge_tolerance:
            raise ValueError('grid 候选束缚模 %.5g MHz 的盒边界权重 %.3g 超限；'
                             '请同时加大盒和网格点数' % (energy, edge * g['dv']))
        edges.append(float(edge * g['dv']))
        if compact:
            modes[i][interior] = mode
        else:
            modes[i][interior][..., selected] = mode
    if report is not None:
        report.update(edge_weights=edges, mode_residual_mhz=residuals)
    if compact:
        return energies, PackedModes(selected, modes)
    return energies, modes


def laboratory_modes(modes, geometry, shift, g, tv, n):
    """Reconstruct equal-time normalized orthogonal laboratory bound states."""
    if not len(modes):
        return np.empty((0, *(g['n' + a] for a in 'xyz'), n), complex)
    for ai, axis in enumerate('xyz'):
        phase = np.exp(1j * g[axis][:, None] * shift[:, ai])
        dims = [1, 1, 1, 1, geometry['dim']]
        dims[ai + 1] = g['n' + axis]
        modes *= phase.reshape(dims)
    relative_phase = geometry['nphase'] - geometry['nphase'][geometry['p_center']]
    blocks = modes.reshape((*modes.shape[:-1], geometry['P'], n))
    lab = np.einsum('p,bxyzpi->bxyzi', np.exp(-1j * relative_phase * tv), blocks)
    rows = lab.reshape(len(lab), -1)
    gram = (rows @ rows.conj().T) * g['dv']
    return (orthogonalizer(gram) @ rows).reshape(lab.shape)
