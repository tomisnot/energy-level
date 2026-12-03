# -*- coding: utf-8 -*-
"""Bound modes of an isolated channel of the spatial Floquet Hamiltonian."""
import numpy as np
import scipy.sparse as sp
from scipy import fft
from scipy.linalg import eigvalsh
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import (ArpackNoConvergence, LinearOperator, bicgstab, cg,
                                 eigsh, gmres)

from .grid_bound_modes import PackedModes, orthogonalizer
from .grid_subspace import ReachableBlocks
from .evolve_util import CONV

# Shifted-inverse policy. `schur` is the historical nested solve; `krylov`
# solves (H - sigma) in one preconditioned BiCGSTAB level with the block-diagonal
# inverse as M, which removes the inner GMRES entirely.
INVERSE_RTOL = 1e-9
INVERSE_MAXITER = 400
INVERSE_MODE = 'schur'

def _solve(operator, rhs, preconditioner, solver, tolerance):
    if not np.any(rhs):
        return np.zeros_like(rhs)
    value, status = solver(operator, rhs, M=preconditioner, rtol=tolerance,
                           atol=0.0, maxiter=160)
    if status != 0:
        raise RuntimeError('grid 束缚态线性求解未收敛（%s: %s）'
                           % (solver.__name__, status))
    return value


def _bound_partition(diagonal, coupling, primary, kinetic, info=None):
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
        if info is not None:
            info.update(primary_channels=len(p), lower_channels=len(lower),
                        upper_channels=len(upper), below_mhz=float(below),
                        above_mhz=float(above), depth_mhz=float(depth))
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


def _mode_count_floor(diagonal, coupling, profile, kinetic, sigma, check_cancel):
    """Lower bound on eigenvalues in (sigma, 0) by bounding the kinetic operator."""
    # V + k_min <= H <= V + k_max. Local eigenvalues in this
    # interval add to N_H(E < 0) - N_H(E <= sigma).
    coupling_norm = np.linalg.norm(coupling, ord=np.inf)
    scale = np.abs(diagonal).max() + coupling_norm
    slack = 16. * np.finfo(float).eps * len(diagonal) * scale
    low, high = sigma - kinetic.min() + slack, -kinetic.max() - slack
    if low >= high:
        return 0
    strength = np.abs(profile).ravel()
    peak = strength.max()
    if peak:
        strength /= peak
    strength.sort()
    # Cover the entire grid independently of the requested Ritz budget.
    # Group nearby amplitudes to avoid diagonalizing at every grid point.
    bands = {}
    # Test the center of the well without the Lipschitz padding used for
    # the broad bands. Far-detuned matrix elements can make that padding
    # exceed the entire bound window even for a deeply attractive trap.
    core = min(1024, len(strength))
    for value, count in zip(*np.unique(strength[-core:], return_counts=True)):
        bands[(value, value)] = count
    for band in np.array_split(strength[:-core], 128):
        if not len(band):
            continue
        endpoints = (band[0], band[-1])
        bands[endpoints] = bands.get(endpoints, 0) + len(band)
    onsite = np.diag(diagonal)
    floor = 0
    for (start, end), count in bands.items():
        check_cancel()
        # A single carrier phase is a unitary change of photon gauge.
        # Weyl's inequality bounds the change of every local eigenvalue
        # throughout this band by the largest change in the field operator.
        center = (start + end) / 2.
        radius = coupling_norm * (end - start) / 2.
        if low + radius >= high - radius:
            continue
        window = eigvalsh(onsite + center * coupling,
                          subset_by_value=(low + radius, high - radius),
                          check_finite=False)
        floor += int(count) * len(window)
    return floor


def bound_modes(g, geometry, shifts, ops, channel, amplitude, *,
                max_modes=64, edge_tolerance=0.01, check_cancel=lambda: None,
                fft_workers=None, compact=False, graph=None, reduction=None, report=None,
                projector=False, inverse_mode=None, inverse_rtol=None, anchor=None,
                backend=None, far_split=None, inverse_basis=None, inverse_backend=None,
                scalar_ritz=False, spectrum_factory=None):
    """Return the bound spectrum for targets in one connected component.

    Kinetic energy and all connected photon/internal components remain in H.
    The Schur complement applies the shifted inverse. With projector enabled,
    return that operator and its channel map for direct spectral quadrature.
    """
    if len(ops) != 1 or not np.isfinite(amplitude) or amplitude <= 0.0:
        raise ValueError('grid 束缚态需要一束固定非零振幅的高斯阱光')
    inverse_mode = str(inverse_mode or INVERSE_MODE)
    inverse_rtol = float(INVERSE_RTOL if inverse_rtol is None else inverse_rtol)
    if far_split is None:
        from .grid_bound_reduced import FAR_SPLIT

        far_ratio = FAR_SPLIT
    else:
        far_ratio = float(far_split)
    if not np.isfinite(far_ratio) or far_ratio <= 0.:
        raise ValueError('grid 远通道判据 far_split 须为有限正数（耦合尺度的倍数）')
    _, raising, profile = ops[0]
    if profile is None:
        raise ValueError('grid 束缚态需要空间局域的高斯阱光')
    full_shape = tuple(g['n' + axis] for axis in 'xyz')
    shape = tuple(length - 1 for length in full_shape)
    interior = (slice(1, None),) * 3
    size = int(np.prod(shape))
    profile = amplitude * np.broadcast_to(profile, full_shape)[interior]
    channels = np.atleast_1d(channel)
    # The bound window is anchored at the reference channel, so a target sitting
    # above it lands outside the window and projects to zero. Anchoring at the
    # lowest target can push the Zeeman partners of the same manifold (tens of
    # megahertz up) above zero; ``anchor="highest"`` selects the topmost target
    # instead. The default keeps the established behaviour.
    if str(anchor or '').lower() == 'highest':
        reference_channel = channels[np.argmax(geometry['diag'][channels])]
    else:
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
                      threshold_channel=int(reference_channel), edge_weights=[],
                      reference_mhz=float(geometry['diag'][reference_channel]),
                      primary_energies_mhz=[float(geometry['diag'][c] - geometry['diag'][reference_channel]) for c in channels])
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
    # 每个物理内态自身的无场自由底（相对能窗锚点）。跨通道把锚点取在最高
    # 目标时，低通道的这个值会是负的：probe 若主要住在那里，就不能再用
    # “低于最高锚点”的阈值（会把盒内自由态算成束缚）。中心光子块的
    # diagonal 就是物理能量；光子阶的副本不另立阈值。
    n_phys = int(geometry['dim'] // geometry['P'])
    state_thresholds = (np.asarray(geometry['diag'], float)[
        geometry['p_center'] * n_phys + np.arange(n_phys)] - reference)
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
        if max_modes < 1:
            raise ValueError('grid 束缚态 max_modes 须为正整数')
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

    partition = {}
    order, p_dim, sigma, complement_weight, below, above, depth = _bound_partition(
        diagonal, coupling, np.arange(len(channels)), kinetic, partition)
    if report is not None:
        report['partition'] = partition
    scalar_shift = _scalar_shift(diagonal, coupling, kinetic) if p_dim == 1 and not projector else None
    if scalar_shift is not None:
        sigma = scalar_shift
    minimum = 0
    if not projector:
        minimum = _mode_count_floor(diagonal, coupling, profile, kinetic, sigma, check_cancel)
        if report is not None:
            report['certified_mode_floor'] = minimum
        if minimum > max_modes:
            raise ValueError('grid 束缚能窗至少有 %d 个模，超过 max_modes=%d'
                             % (minimum, max_modes))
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
    if spectrum_factory is not None:
        if report is not None:
            report['method'] = 'direct_spectral_projector'
        return None, spectrum_factory(selected, shifts[selected], raising, diagonal,
                                      profile, kinetic, p_dim, sigma, complement_weight, report,
                                      photon_orders=selected // n_phys)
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

    # 束缚谱读出的重活（三次 3D 正弦变换）可以落到 torch 上：scipy 的
    # Krylov/ARPACK 外壳保持不变，只把 spectral_apply 的实现按后端切换。
    # 缺省（backend 未设置）时与历史逐位一致。
    spectral = None
    if str(backend or '').strip().lower() == 'torch':
        from .grid_torch import SineOps
        spectral = SineOps(shape, device='cpu', dtype=complex)
        if report is not None:
            report['spectral_backend'] = 'torch:%s' % spectral.dtype

    def to_sine(value):
        if spectral is not None:
            return spectral.dstn(value)
        return fft.dstn(value, type=1, norm='ortho', axes=spatial_axes,
                        workers=fft_workers)

    def from_sine(value):
        if spectral is not None:
            return spectral.idstn(value)
        return fft.idstn(value, type=1, norm='ortho', axes=spatial_axes,
                         workers=fft_workers)

    if spectral is not None:
        def spectral_apply(spatial, multiplier, phase=None):
            return spectral.apply(spatial, multiplier, phase)
    else:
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
    operator = LinearOperator((total, total), matvec=matvec, dtype=complex)
    inv = LinearOperator((total, total), matvec=inverse, dtype=complex)

    # ---- alternative shifted inverse: one Krylov level, not two ------------
    # The Schur `inverse` above is a nested iteration: a CG solve whose every
    # matvec runs a GMRES for the complement, so one application costs roughly
    # 30 x 6.3 two-transform pairs.  ARPACK only needs an honest inverse, not a
    # specific block formula, so the same system can be solved in a single
    # preconditioned Krylov level with the block-diagonal inverse as M.  That
    # keeps ARPACK's sigma transformation valid (the operator really is (H-sigma)^-1)
    # while removing the inner level.  Selected with
    # ``dynamic.external.inverse_mode = "krylov"``; the default stays "schur".
    def block_inverse(flat):
        value = flat.reshape((*shape, dim))
        q = value[..., p_dim:]
        q0 = q_pre(q.ravel()).reshape(q.shape) if q_dim else q
        primary = value[..., :p_dim] - q_to_a(q0)
        if use_sine:
            a = a_from_sine(a_inv_free * a_to_sine(primary))
        else:
            a = spectral_apply(primary, a_inv_free, primary_gauge)
        out = np.empty_like(value)
        out[..., :p_dim] = a
        out[..., p_dim:] = q0
        return out.ravel()

    inv_block = LinearOperator((total, total), matvec=block_inverse, dtype=complex)

    def shifted_matvec(flat):
        return matvec(flat) - sigma * flat

    shifted = LinearOperator((total, total), matvec=shifted_matvec, dtype=complex)
    krylov = {'applications': 0, 'iterations': 0}

    def inverse_krylov(flat):
        check_cancel()
        counter = {'n': 0}

        def watch(_):
            counter['n'] += 1

        solution, status = bicgstab(shifted, flat, M=inv_block, rtol=inverse_rtol,
                                    atol=0.0, maxiter=INVERSE_MAXITER, callback=watch)
        krylov['applications'] += 1
        krylov['iterations'] += counter['n']
        if report is not None:
            report['krylov_applications'] = krylov['applications']
            report['krylov_iterations'] = krylov['iterations']
            report['krylov_per_application'] = round(
                krylov['iterations'] / krylov['applications'], 2)
        if status != 0:
            raise RuntimeError('grid 束缚态 Krylov 逆未收敛（bicgstab 状态 %s，'
                               '已迭代 %d）' % (status, counter['n']))
        return solution

    inv_krylov = LinearOperator((total, total), matvec=inverse_krylov, dtype=complex)
    inverse_used = inv_krylov if inverse_mode == 'krylov' else inv
    if report is not None:
        report['inverse'] = 'krylov' if inverse_mode == 'krylov' else 'schur'
        # 嵌套可变字典：Lanczos 在 bound_modes 返回之后才真正调用逆算符，
        # 标量快照抓不到最终计数，这里留活引用。
        report['krylov_counter'] = krylov

    # ---- 结构性约化：消去远失谐通道 --------------------------------
    # 真实光镊里绝大多数通道离能窗 20–357 THz，而耦合只有 GHz 量级。远块的
    # ``D_f`` 与位置无关，丢掉 ``T_f``/``V_ff``（相对 1e-4）后 Schur 补可以
    # **逐格点解析**地作用，于是 Krylov 系统只剩 near 通道，且没有嵌套 GMRES。
    # 开启方式：``dynamic.external.inverse_mode = "schur_far"``；缺省 "schur"
    # 路径逐位不变。
    if projector and inverse_mode == 'schur_far':
        from .grid_bound_projection import BoundSpectrum
        from .grid_bound_reduced import negated, reduced_inverse, split_channels

        scale = np.abs(raising + raising.conj().T).max() if raising.size else 0.
        near, far, threshold, neglected = split_channels(
            diagonal, scale, sigma, p_dim, far_ratio, float(kinetic.max()))
        reduced = None
        if len(far):
            reduced = reduced_inverse(shape, kinetic, diagonal, raising, profile,
                                      gauge[..., near], near, far, sigma, inverse_rtol,
                                      check_cancel, fft_workers,
                                      basis=str(inverse_basis or 'sine'),
                                      backend=str(inverse_backend or 'numpy'))
        if reduced is not None:
            reduced_op, counters, info = reduced
            # ---- 远通道截断的保守残差 ------------------------------------
            # 被消去的远块用 D_f^-1 代替 (D_f + T_f + V_ff)^-1。近块有效算符
            # 因此差一个自能修正，其 2-范数上界为
            #   ||V_nf||² (||T_f|| + ||V_ff||) / (d_min (d_min - ||T_f|| - ||V_ff||)).
            # 同时远通道整个不在 probe 列里（columns = selected[near]），它们
            # 的 probe 权重也可能落在束缚谱里——两项都要进误差区间，否则
            # 完整 Schur（与稠密对角化一致）可以被落在 [0, 1e-9] 的区间外面。
            far_shift = 0.
            dropped_columns = np.empty(0, dtype=int)
            dropped_gauge = None
            if len(far):
                peak = float(np.abs(profile).max())
                distance = np.abs(np.asarray(diagonal, float)[far] - float(sigma))
                d_min = float(distance.min())
                up = np.asarray(raising, complex)[np.ix_(near, far)]
                down = np.asarray(raising, complex)[np.ix_(far, near)]
                vnf2 = float(np.linalg.norm(up, 'fro') ** 2
                             + np.linalg.norm(down, 'fro') ** 2) * peak ** 2
                block = np.asarray(raising, complex)[np.ix_(far, far)]
                vff = float(np.linalg.norm(peak * (block + block.conj().T), 'fro'))
                t_max = float(kinetic.max())
                slack = max(d_min - t_max - vff, 1e-12 * max(d_min, 1.0))
                far_shift = vnf2 * (t_max + vff) / (d_min * slack)
                dropped_columns = np.asarray(selected, dtype=int)[far]
                dropped_gauge = gauge[..., far]
            if report is not None:
                report.update(method='lanczos_projector', shift_mhz=float(sigma),
                              complement_amplitude_bound=float(complement_weight),
                              inverse='schur_far', far_split=float(far_ratio),
                              far_threshold_mhz=float(threshold),
                              far_neglected_ratio=neglected,
                              near_channels=info['near_channels'],
                              far_channels=info['far_channels'],
                              inverse_backend=info['backend'],
                              inverse_solver=info['solver'],
                              inverse_basis=info['basis'],
                              far_residual_mhz=float(far_shift),
                              projected_far_channels=int(len(dropped_columns)),
                              primary_dimension=p_dim)
                report['schur_far'] = info
            columns = selected[near]
            near_total = len(near) * size
            if getattr(reduced_op, 'is_cupy', False):
                return None, BoundSpectrum(columns, gauge[..., near],
                                           negated(reduced_op),
                                           1. / sigma, complement_weight, p_dim,
                                           state_thresholds=state_thresholds,
                                           extra_columns=dropped_columns,
                                           extra_gauge=dropped_gauge,
                                           threshold_shift=far_shift)
            return None, BoundSpectrum(columns, gauge[..., near],
                                       LinearOperator((near_total, near_total),
                                                      dtype=complex,
                                                      matvec=lambda v: -reduced_op(v)),
                                       1. / sigma, complement_weight, p_dim,
                                       state_thresholds=state_thresholds,
                                       extra_columns=dropped_columns,
                                       extra_gauge=dropped_gauge,
                                       threshold_shift=far_shift)
        if report is not None:
            report.update(inverse='schur_far->schur',
                          far_split=float(far_ratio), far_threshold_mhz=float(threshold),
                          near_channels=len(near), far_channels=0)
        inverse_mode = 'schur'
        inverse_used = inv

    if projector:
        from .grid_bound_projection import BoundSpectrum

        # The negative inverse maps sigma < E < 0 to eigenvalues below 1/sigma.
        op = LinearOperator((total, total), matvec=lambda v: -inverse_used(v),
                            dtype=complex)
        if report is not None:
            report.update(method='lanczos_projector', shift_mhz=float(sigma),
                          complement_amplitude_bound=float(complement_weight))
        return None, BoundSpectrum(selected, gauge, op, 1. / sigma, complement_weight, p_dim,
                                   state_thresholds=state_thresholds)

    def ritz_modes(vectors):
        orthogonal, _ = np.linalg.qr(vectors)
        projected = orthogonal.conj().T @ np.column_stack([matvec(v) for v in orthogonal.T])
        energies, rotations = np.linalg.eigh(0.5 * (projected + projected.conj().T))
        return energies, orthogonal @ rotations

    def scalar_candidates():
        from .grid_bound_reduction import _envelopes, sine_ritz_modes

        # For a positive, uncoupled Q, (Dq + Tq)^-1 <= Dq^-1.
        # The scalar operator below bounds the Schur complement at E=0
        # from below, so its negative count bounds the full count from above.
        potential = -np.sum((v.real**2 + v.imag**2) / diagonal[1:], axis=-1)
        slack = 64. * np.finfo(float).eps * max(1., kinetic.max(), -potential.min())
        to_real_sine = lambda value: to_sine(value).real
        from_real_sine = lambda value: from_sine(value).real
        try:
            trial = sine_ritz_modes(kinetic, slack - potential, max_modes, check_cancel,
                                    to_real_sine, from_real_sine, fft_workers)
            if trial is None:
                trial = _envelopes(kinetic, potential - slack, max_modes, check_cancel,
                                   to_real_sine, from_real_sine)
            elif report is not None:
                report['mode_trial_basis'] = 'low_kinetic_sine'
            levels, envelopes = trial
        except (ValueError, ArpackNoConvergence, np.linalg.LinAlgError):
            return None
        if not len(levels):
            if report is not None:
                report['mode_solver'] = 'scalar_ritz'
            return levels, np.empty((total, 0), complex)

        candidates = np.empty((total, len(levels)), complex)
        for i, (energy, envelope) in enumerate(zip(levels, envelopes)):
            check_cancel()
            primary = envelope[..., None]
            if primary_gauge is not None:
                primary = primary_gauge.conj() * primary
            wave = candidates[:, i].reshape((*shape, dim))
            wave[..., :1] = primary
            wave[..., 1:] = spectral_apply(-a_to_q(primary),
                                           1. / (free[..., 1:] + (sigma - energy)),
                                           complement_gauge)
        # Recompute energies and residuals with the original Hamiltonian.
        # With the upper count above, small leakage across both cutoffs
        # bounds the distance of the two equal-rank subspace projectors.
        for attempt in range(2):
            levels, candidates = ritz_modes(candidates)
            margin = np.minimum(levels - sigma, -levels)
            if np.any(margin <= 0.):
                return None
            errors = np.array([np.linalg.norm(matvec(vector) - energy * vector)
                               for energy, vector in zip(levels, candidates.T)])
            projector_error = np.linalg.norm(errors / margin)
            if report is not None:
                report['trial_projector_error'] = float(projector_error)
            if projector_error <= 5e-6 and np.all(errors <= np.maximum(1e-8, -1e-3 * levels)):
                if report is not None:
                    report.update(mode_solver='scalar_ritz',
                                  mode_projector_error=float(projector_error))
                return levels, candidates
            if attempt == 0:
                candidates = np.column_stack([inverse_used(vector) for vector in candidates.T])
        return None

    def solve_modes():
        # Increase the Ritz sample until it crosses the continuum threshold.
        limit = min(max_modes + 1, total - 2)
        count = min(max(8, minimum + 1), limit)
        while True:
            v0 = np.random.default_rng(0).normal(size=total)
            energies, vectors = eigsh(operator, k=count, sigma=sigma, OPinv=inverse_used,
                                       which='LA', tol=1e-9, v0=v0)
            window = (energies > sigma) & (energies < 0.)
            if np.count_nonzero(window) < count:
                break
            if count == limit:
                if count == max_modes + 1:
                    raise ValueError('grid 已在束缚能窗找到至少 %d 个模，超过 max_modes=%d'
                                     % (count, max_modes))
                raise ValueError('grid 束缚模搜索已到离散空间维数极限，仍未跨过连续谱阈值')
            count = min(2 * count, limit)
        order = np.flatnonzero(window)
        order = order[np.argsort(energies[order])]
        energies, vectors = energies[order], vectors[:, order]
        # Rotate the whole subspace to handle degenerate ARPACK vectors.
        if len(energies) > 1:
            energies, vectors = ritz_modes(vectors)
            window = (energies > sigma) & (energies < 0.)
            energies, vectors = energies[window], vectors[:, window]
        if report is not None:
            report['mode_search_ritz_count'] = count
        return energies, vectors

    trial = None
    if scalar_ritz and p_dim == 1 and not has_q_coupling and np.all(diagonal[1:] > 0.):
        trial = scalar_candidates()
    energies, vectors = solve_modes() if trial is None else trial
    refined = False
    while True:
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
            energies, vectors = solve_modes()
        elif not refined:
            # A Ritz vector of the inverse can have a tiny far-detuned
            # component that dominates its residual against H. One inverse
            # iteration removes that contamination before the same H check.
            energies, vectors = ritz_modes(np.column_stack([inverse_used(v) for v in vectors.T]))
            bound = (energies > sigma) & (energies < 0.)
            energies, vectors = energies[bound], vectors[:, bound]
            refined = True
            if report is not None:
                report['mode_refined'] = True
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
