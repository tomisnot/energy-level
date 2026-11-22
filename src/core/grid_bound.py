# -*- coding: utf-8 -*-
"""Bound modes of an isolated channel of the spatial Floquet Hamiltonian."""
import numpy as np
import scipy.sparse as sp
from scipy import fft
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import LinearOperator, cg, eigsh, gmres

def _solve(operator, rhs, preconditioner, solver, tolerance):
    if not np.any(rhs):
        return np.zeros_like(rhs)
    value, status = solver(operator, rhs, M=preconditioner, rtol=tolerance,
                           atol=0.0, maxiter=160)
    if status != 0:
        raise RuntimeError('grid 束缚态线性求解未收敛（%s: %s）'
                           % (solver.__name__, status))
    return value


def bound_modes(g, geometry, shifts, ops, channel, amplitude, *,
                max_modes=64, edge_tolerance=0.01, check_cancel=lambda: None,
                fft_workers=None):
    """Return all negative-energy modes of one gapped asymptotic channel.

    Kinetic energy and all connected photon/internal components remain in H.
    The Schur complement is used only to apply the inverse for shift-invert.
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
    _, labels = connected_components(sp.csr_matrix(np.abs(raising) +
                                                   np.abs(raising.T)))
    connected = np.flatnonzero(labels == labels[channel])
    other = connected[connected != channel]
    if not len(other):
        return np.empty(0), np.empty((0, *full_shape, geometry['dim']), complex)
    selected = np.r_[channel, other]
    raising = raising[np.ix_(selected, selected)]
    reference = geometry['diag'][channel]
    diagonal = (geometry['diag'][selected] - reference)
    # The spectral box uses zero Dirichlet boundaries. A free periodic box
    # contains a constant mode that any weak attractive field shifts below zero.
    k_axes = np.ix_(*(np.pi * np.arange(1, count) / (count * g['d' + axis])
                      for count, axis in zip(full_shape, 'xyz')))
    kinetic = g['kinetic_coefficient'] * sum(axis ** 2 for axis in k_axes)
    free = kinetic[..., None] + diagonal
    coords = np.ix_(*(g[a][1:] for a in 'xyz'))
    gauge = np.exp(1j * sum(coordinate[..., None] * shifts[selected, ai]
                            for ai, coordinate in enumerate(coords)))
    min_q = free[..., 1:].min(axis=(0, 1, 2))
    max_q = free[..., 1:].max(axis=(0, 1, 2))
    peak = np.abs(profile).max()
    magnitude = np.abs(raising) + np.abs(raising.T)
    coupling_bound = peak * np.linalg.norm(magnitude[1:, 0])
    q_bound = peak * magnitude[1:, 1:].sum(axis=1).max()
    gap = np.maximum(min_q, -max_q).min() - q_bound
    depth = 4.0 * coupling_bound ** 2 / gap if gap > 0.0 else np.inf
    if gap <= 0.0 or depth >= gap / 2:
        raise ValueError('grid 阱的目标 Floquet 通道未能与其他通道分离；'
                         '存在近共振或开放通道，需有限时间的重捕获读出')
    sigma = -max(depth, 1e-8)
    free -= sigma
    dim = len(selected)
    nq = (dim - 1) * size
    plus = raising[1:, 1:]
    negative = plus.conj().T
    v = (profile[..., None] * raising[1:, 0]
         + profile.conj()[..., None] * raising[0, 1:].conj())
    vc = v.conj()
    spatial_axes = (0, 1, 2)

    def spectral_apply(spatial, multiplier, phase=None):
        lab = spatial if phase is None else phase * spatial
        transformed = fft.dstn(lab, type=1, norm='ortho', axes=spatial_axes,
                               workers=fft_workers)
        value = fft.idstn(multiplier * transformed, type=1, norm='ortho',
                          axes=spatial_axes, workers=fft_workers)
        return value if phase is None else phase.conj() * value

    def q_matvec(flat):
        value = flat.reshape((*shape, dim - 1))
        coupled = (profile[..., None] * (value @ plus.T)
                   + profile.conj()[..., None] * (value @ negative.T))
        return (spectral_apply(value, free[..., 1:], gauge[..., 1:]) + coupled).ravel()

    q_op = LinearOperator((nq, nq), matvec=q_matvec, dtype=complex)
    q_inv_free = 1.0 / free[..., 1:]
    q_pre = LinearOperator(
        (nq, nq), dtype=complex,
        matvec=lambda flat: spectral_apply(flat.reshape((*shape, dim - 1)),
                                           q_inv_free, gauge[..., 1:]).ravel())

    def q_solve(value):
        if q_bound == 0.0:
            # The excluded block has no field coupling of its own. Its
            # Fourier-sine preconditioner is the exact inverse.
            return spectral_apply(value, q_inv_free, gauge[..., 1:])
        return _solve(q_op, value.ravel(), q_pre, gmres, 1e-11).reshape((*shape, dim - 1))

    def a_to_q(a):
        return v * a[..., None]

    def q_to_a(q):
        return (vc * q).sum(axis=-1)

    def a_matvec(flat):
        a = flat.reshape(shape)
        return (spectral_apply(a, free[..., 0]) - q_to_a(q_solve(a_to_q(a)))).ravel()

    a_op = LinearOperator((size, size), matvec=a_matvec, dtype=complex)
    a_inv_free = 1.0 / free[..., 0]
    a_pre = LinearOperator((size, size), dtype=complex,
                           matvec=lambda flat: spectral_apply(flat.reshape(shape),
                                                               a_inv_free).ravel())

    def inverse(flat):
        check_cancel()
        value = flat.reshape((*shape, dim))
        q0 = q_solve(value[..., 1:])
        rhs = value[..., 0] - q_to_a(q0)
        a = _solve(a_op, rhs.ravel(), a_pre, cg, 1e-9).reshape(shape)
        out = np.empty_like(value)
        out[..., 0] = a
        out[..., 1:] = q0 - q_solve(a_to_q(a))
        return out.ravel()

    def matvec(flat):
        value = flat.reshape((*shape, dim))
        out = np.empty_like(value)
        out[..., 0] = spectral_apply(value[..., 0], free[..., 0]) + q_to_a(value[..., 1:])
        out[..., 1:] = q_matvec(value[..., 1:].ravel()).reshape((*shape, dim - 1))
        out[..., 1:] += a_to_q(value[..., 0])
        return out.ravel() + sigma * flat

    total = size * dim
    operator = LinearOperator((total, total), matvec=matvec, dtype=complex)
    inv = LinearOperator((total, total), matvec=inverse, dtype=complex)
    max_modes = int(max_modes)
    if max_modes < 1 or max_modes >= size - 1:
        raise ValueError('grid 束缚态 max_modes 须在 1 和格点数-2 之间')
    # The shallowest requested Ritz value must cross the continuum threshold.
    # Increase the sample adaptively to avoid solving 65 modes for a small trap.
    count = min(8, max_modes + 1)
    while True:
        v0 = np.random.default_rng(0).normal(size=total)
        energies, vectors = eigsh(operator, k=count, sigma=sigma, OPinv=inv,
                                   which='LM', tol=1e-9, v0=v0)
        order = np.argsort(energies)
        energies, vectors = energies[order], vectors[:, order]
        if energies[-1] >= 0.0:
            break
        if count == max_modes + 1:
            raise ValueError('grid 束缚态超过 max_modes；请增加求解模态数')
        count = min(2 * count, max_modes + 1)
    negative_energy = energies < 0.0
    energies = energies[negative_energy]
    vectors = vectors[:, negative_energy]
    # ARPACK's complex solver may return nonorthogonal vectors in a degenerate
    # eigenspace. Rotate the whole computed subspace by Rayleigh–Ritz.
    if len(energies) > 1:
        orthogonal, _ = np.linalg.qr(vectors)
        projected = orthogonal.conj().T @ np.column_stack(
            [matvec(v) for v in orthogonal.T])
        energies, rotations = np.linalg.eigh(0.5 * (projected + projected.conj().T))
        vectors = orthogonal @ rotations
    modes = np.zeros((len(energies), *full_shape, geometry['dim']), complex)
    for i, (energy, vector) in enumerate(zip(energies, vectors.T)):
        residual = np.linalg.norm(matvec(vector) - energy * vector)
        if residual > max(1e-8, -1e-3 * energy):
            raise RuntimeError('grid 束缚态本征对残差过大：%.3g MHz' % residual)
        mode = vector.reshape((*shape, dim)) / np.sqrt(g['dv'])
        rho = (np.abs(mode) ** 2).sum(axis=-1)
        edge = sum(np.take(rho, [0, -1], axis=i).sum() for i in range(3))
        if edge * g['dv'] > edge_tolerance:
            raise ValueError('grid 候选束缚模 %.5g MHz 的盒边界权重 %.3g 超限；'
                             '请同时加大盒和网格点数' % (energy, edge * g['dv']))
        modes[i][interior][..., selected] = mode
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
    norm_error = np.max(np.abs(gram - np.eye(len(lab))))
    if norm_error > 1e-3:
        raise ValueError('grid 同时刻束缚模正交误差 %.3g；请检查光子阶数与网格收敛'
                         % norm_error)
    values, vectors = np.linalg.eigh(gram)
    inverse_sqrt = (vectors / np.sqrt(values)) @ vectors.conj().T
    return (inverse_sqrt @ rows).reshape(lab.shape)
