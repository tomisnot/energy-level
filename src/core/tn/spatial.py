"""Fixed spatial tensor factors for the local propagation operator."""
import numpy as np
import torch
from scipy.linalg import qr, solve

from . import tn


def _extend(basis, slab, tolerance):
    if basis.shape[1] == len(basis):
        return basis
    residual = slab - basis @ (basis.conj().T @ slab)
    residual -= basis @ (basis.conj().T @ residual)
    vectors, triangular, _ = qr(residual, mode='economic', pivoting=True, check_finite=False)
    added = min(len(basis) - basis.shape[1], np.count_nonzero(abs(triangular.diagonal()) > tolerance))
    if not added:
        return basis
    if basis.shape[1] + added == len(basis):
        return np.eye(len(basis), dtype=basis.dtype)
    return np.linalg.qr(np.column_stack((basis, vectors[:, :added])))[0]


def _interpolate(basis):
    rank = basis.shape[1]
    if rank == len(basis):
        return np.arange(rank), basis
    if rank == 0:
        return np.empty(0, dtype=int), basis
    _, _, pivots = qr(basis.T, mode='economic', pivoting=True, check_finite=False)
    nodes = pivots[:rank]
    weights = solve(basis[nodes].T, basis.T, check_finite=False).T.copy()
    weights[nodes] = np.eye(rank)
    return nodes, weights


def _residual(sample, axes, left, middle, right, block):
    error = squared_error = norm = peak = 0.
    worst_slice = 0
    x, y, z = axes
    for start in range(0, len(y), block):
        slab = y[start:start + block]
        exact = sample(*np.ix_(x, slab, z))
        estimate = left @ middle[:, slab].reshape(left.shape[1], len(slab) * right.shape[0])
        estimate = estimate.reshape(len(x), len(slab), right.shape[0]) @ right
        diff = np.abs(estimate - exact)
        i, j, k = np.unravel_index(diff.argmax(), diff.shape)
        if diff[i, j, k] > error:
            error = float(diff[i, j, k])
            worst_slice = start + j
        squared_error += float(np.vdot(diff, diff).real)
        norm += float(np.vdot(exact, exact).real)
        peak = max(peak, float(np.abs(exact).max()))
    if not np.isfinite(squared_error + norm):
        raise ValueError('TN 空间场轮廓含有非有限值')
    return error, squared_error / norm if norm else 0., peak, worst_slice


def cross_profile(sample, shape, tolerance):
    """Interpolate two TT cuts from sampled fibers and verify in grid slabs."""
    axes = tuple(np.arange(size) for size in shape)
    x, y, z = axes
    block = max(1, 262_144 // (len(x) * len(z)))
    tolerance = max(tolerance, 16. * np.finfo(float).eps)
    pivot_tolerance = tolerance / (4. * np.sqrt(max(shape)))
    left = np.empty((len(x), 0), dtype=complex)
    right = np.empty((len(z), 0), dtype=complex)
    slices = (0, len(y) // 2, len(y) - 1)
    while True:
        ranks = left.shape[1], right.shape[1]
        for j in slices:
            slab = sample(x[:, None], j, z[None, :])
            left = _extend(left, slab, pivot_tolerance)
            right = _extend(right, slab.T, pivot_tolerance)
        if ranks == (left.shape[1], right.shape[1]) and len(slices) == 1:
            # Full cross rank represents even a profile whose fibers are
            # too ill-conditioned to meet the requested error by interpolation.
            left = np.eye(len(x), dtype=complex)
            right = np.eye(len(z), dtype=complex)
        i, lx = _interpolate(left)
        k, rz = _interpolate(right)
        middle = np.empty((len(i), len(y), len(k)), dtype=complex)
        for start in range(0, len(y), block):
            slab = y[start:start + block]
            middle[:, slab] = sample(*np.ix_(i, slab, k))
        error, loss, peak, worst = _residual(sample, axes, lx, middle, rz.T, block)
        if error <= tolerance:
            if not len(i) or not len(k):
                factors = (np.ones((1, len(x), 1)), np.zeros((1, len(y), 1)),
                           np.ones((1, len(z), 1)))
            else:
                factors = lx[None], middle, rz.T[..., None]
            return factors, loss, error, peak
        slices = (worst,)


class ProfileBank:
    """One spatial train with a final index over the sparse internal terms."""

    def __init__(self, profiles, shape, reference):
        identities = tuple(reference.new_ones((1, size, 1)) for size in shape)
        parts = [list(identities if p is None else
                      (identity if f is None else f for identity, f in zip(identities, p)))
                 for p in profiles]
        self.product_widths = tuple(max(f.shape[0] * f.shape[-1] for f in site) for site in zip(*parts))
        self._internal = None
        if len(parts) == 1:
            self.factors = parts[0]
            self.tail = reference.new_ones((1, 1))
            self.errors = np.zeros(1)
            return
        self.factors = []
        errors = reference.real.new_zeros(len(profiles))
        for site, size in enumerate(shape):
            matrices = [p[site].reshape(-1, p[site].shape[-1]) for p in parts]
            widths = [matrix.shape[1] for matrix in matrices]
            matrix = torch.cat(matrices, dim=1)
            basis, s, vh, _ = tn._svd(matrix, None, torch.finfo(matrix.real.dtype).eps)
            divided = (s[:, None] * vh).split(widths, dim=1)
            self.factors.append(basis.reshape(-1, size, len(s)))
            if len(s) < min(matrix.shape):
                # Earlier factors are isometries. The remaining Frobenius
                # norms bound how much the discarded space can affect a cell.
                for i, (original, transfer) in enumerate(zip(matrices, divided)):
                    error = torch.linalg.vector_norm(original - basis @ transfer)
                    for factor in parts[i][site + 1:]:
                        error = error * torch.linalg.vector_norm(factor)
                    errors[i] += error
            if site + 1 < len(shape):
                for part, transfer in zip(parts, divided):
                    core = part[site + 1]
                    part[site + 1] = (transfer @ core.flatten(1)).reshape(len(s), *core.shape[1:])
        self.tail = torch.cat(divided, dim=1)
        self.errors = errors.cpu().numpy()

    def fits(self, cores):
        """Prefer the joint contraction when its intermediate fits or saves memory."""
        batch, left, size, _ = cores[3].shape
        peak = left * size * max(self.tail.shape)
        left *= self.tail.shape[0]
        width = min(left, size)
        for core, factor in zip(reversed(cores[:3]), reversed(self.factors)):
            left, size = core.shape[1:3]
            peak = max(peak, left * size * max(factor.shape[0], factor.shape[-1]) * width)
            width = min(left * factor.shape[0], size * width)
        scale = batch * cores[3].element_size()
        unmerged = max(core.shape[1] * core.shape[2] * core.shape[3] * factor_width
                       for core, factor_width in zip(cores[:3], self.product_widths))
        return scale * peak <= max(64 * 1024**2, scale * unmerged)

    def stack(self, matrices, dt):
        if self._internal is None or self._internal[0] != dt:
            size = matrices[0].shape[0]
            edges = [torch.stack((m.indices()[0] + i * size, m.indices()[1]))
                     for i, m in enumerate(matrices)]
            stacked = torch.sparse_coo_tensor(torch.cat(edges, dim=1), torch.cat([m.values() for m in matrices]),
                                              (len(matrices) * size, size), is_coalesced=True)
            self._internal = dt, stacked
        return self._internal[1]

    def apply(self, cores, internal, weights, scale, compress):
        core = cores[3]
        batch, left, size, _ = core.shape
        columns = core[..., 0].permute(2, 0, 1).reshape(size, batch * left)
        actions = torch.sparse.mm(internal, columns).reshape(len(self.errors), -1)
        value = torch.addmm(weights[:, :1], weights, actions, beta=0., alpha=scale)
        value = value.reshape(self.tail.shape[0], size, batch, left)
        right = value.permute(2, 3, 0, 1).reshape(batch, -1, size, 1)
        return compress([*cores[:3], right], spatial=self.factors)
