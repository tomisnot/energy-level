"""Local Schur reduction with an a posteriori full Floquet residual."""
from itertools import product
import warnings

import numpy as np
from scipy import fft
from scipy.interpolate import CubicSpline
from scipy.linalg import LinAlgWarning, eigh, eigvalsh, solve
from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigsh, lobpcg

from .evolve_util import CONV


def _dressing(diagonal, coupling, nodes, check_cancel):
    """Solve E = V_PQ (E - H_QQ)^-1 V_QP for the branch starting at P."""
    coeff = np.zeros((len(nodes), len(diagonal)), complex)
    coeff[0, 0] = 1
    energies = np.zeros(len(nodes))
    for i, strength in enumerate(nodes[1:], 1):
        check_cancel()
        q_matrix = -strength * coupling[1:, 1:]
        q_matrix[np.diag_indices_from(q_matrix)] -= diagonal[1:]
        driving = strength * coupling[1:, 0]
        energy = energies[i - 1]
        for _ in range(12):
            inverse = q_matrix.copy()
            inverse[np.diag_indices_from(inverse)] += energy
            with warnings.catch_warnings():
                warnings.simplefilter('error', LinAlgWarning)
                tail = solve(inverse, driving, assume_a='her', check_finite=False)
            mass = 1.0 + np.vdot(tail, tail).real
            defect = energy - np.vdot(driving, tail).real
            if abs(defect) <= 64 * np.finfo(float).eps * (1.0 + abs(energy)):
                break
            energy -= defect / mass
        else:
            raise ValueError('局域 Schur 能量迭代未收敛')
        energies[i] = energy
        coeff[i, 0] = 1.0 / np.sqrt(mass)
        coeff[i, 1:] = tail * coeff[i, 0]
    return energies, coeff


class DressedModes:
    """One spatial envelope per mode with a shared local dressing map."""
    def __init__(self, columns, vectors, coefficients, intervals, delta, angle, photons):
        self.columns = columns
        self.vectors = vectors
        self.coefficients = coefficients
        self.intervals = intervals
        self.delta = delta
        self.angle = angle
        self.photons = photons

    def __len__(self):
        return len(self.vectors)

    def _values(self, coefficients, column):
        a, b, c, d = coefficients[:, self.intervals, column]
        return ((a * self.delta + b) * self.delta + c) * self.delta + d

    def phase(self, column):
        return np.exp(1j * self.photons[column] * self.angle)

    def dressing(self, column):
        return self._values(self.coefficients, column) * self.phase(column)

    def component(self, column, weights=None):
        envelope = self.vectors if weights is None else np.einsum(
            'm,mxyz->xyz', weights, self.vectors)
        product = envelope * self.dressing(column)
        padding = [(0, 0)] * (product.ndim - 3) + [(1, 0)] * 3
        return np.pad(product, padding)


def _envelopes(kinetic, potential, max_modes, check_cancel, to_sine, from_sine):
    shape = kinetic.shape
    size = kinetic.size
    # T <= max(T) I. All these position basis vectors span a strictly
    # negative subspace, independent of the eigensolver.
    minimum_count = np.count_nonzero(potential < -kinetic.max())
    if minimum_count > max_modes:
        raise ValueError('grid 约化束缚谱至少有 %d 个负能量模，超过 max_modes=%d'
                         % (minimum_count, max_modes))

    def apply(flat):
        check_cancel()
        wave = flat.reshape(shape)
        return (from_sine(kinetic * to_sine(wave)) + potential * wave).ravel()

    operator = LinearOperator((size, size), matvec=apply, dtype=float)
    count = min(8, max_modes + 1)
    start = np.random.default_rng(0).normal(size=size)
    while True:
        values, vectors = eigsh(operator, k=count, which='SA', tol=1e-10, v0=start)
        order = np.argsort(values)
        if values[order[-1]] >= 0:
            keep = order[values[order] < 0]
            return values[keep], vectors[:, keep].T.reshape((-1, *shape))
        if count == max_modes + 1:
            raise ValueError('grid 束缚态超过 max_modes；请增加求解模态数')
        count = min(2 * count, max_modes + 1)


def sine_ritz_modes(kinetic, well, max_modes, check_cancel, to_sine, from_sine, workers):
    """Seed a few scalar modes in a low-kinetic sine basis and bound their count."""
    shape = kinetic.shape
    diagonal = kinetic.ravel()
    width = min(384, len(diagonal) - 1)
    indices = np.argpartition(diagonal, width)
    kept = indices[:width]
    rho = float(well.max() / diagonal[indices[width]])
    if rho >= 1.:
        return None
    check_cancel()
    # Sine products are differences of cosines. One DCT supplies every
    # potential matrix element, on exactly the original Dirichlet grid.
    periods = np.asarray(shape) + 1
    orders = np.asarray(np.unravel_index(kept, shape)) + 1
    plus = orders[:, :, None] + orders[:, None, :]
    plus = np.minimum(plus, 2 * periods[:, None, None] - plus)
    minus = np.abs(orders[:, :, None] - orders[:, None, :])
    cosine = fft.dctn(np.pad(well, 1), type=1, workers=workers) / (8 * periods.prod())
    potential = np.zeros((width, width))
    for signs in product((False, True), repeat=3):
        nodes = tuple(plus[i] if sign else minus[i] for i, sign in enumerate(signs))
        potential += (-1)**sum(signs) * cosine[nodes]
    energies = diagonal[kept]
    roots = np.sqrt(energies)
    bs = potential / roots[:, None] / roots
    # A negative mode of T-W is an eigenvalue of B=T^-1/2 W T^-1/2 above 1.
    # Bqq <= rho I implies the Schur complement of I-B is bounded below
    # by I - Bpp/(1-rho), using positivity of the whole B.
    slack = 64. * np.finfo(float).eps * width * max(1., np.linalg.norm(bs, np.inf))
    count = len(eigvalsh(bs, subset_by_value=(1. - rho - slack, np.inf), check_finite=False))
    if count == 0:
        return np.empty(0), np.empty((0, *shape))
    if count > min(max_modes, 8):
        return None
    levels, vectors = eigh(np.diag(energies) - potential, subset_by_index=(0, count - 1),
                          check_finite=False)
    if levels[-1] >= 0.:
        return None
    sine = np.zeros((len(diagonal), count))
    sine[kept] = vectors
    starting = from_sine(sine.reshape((*shape, count))).reshape(sine.shape)

    def apply(value):
        check_cancel()
        wave = value.reshape((*shape, -1))
        return (from_sine(kinetic[..., None] * to_sine(wave))
                - well[..., None] * wave).reshape(value.shape)

    inverse = 1. / (kinetic + kinetic.min())

    def precondition(value):
        wave = value.reshape((*shape, -1))
        return from_sine(inverse[..., None] * to_sine(wave)).reshape(value.shape)

    dims = (len(diagonal),) * 2
    operator = LinearOperator(dims, matvec=apply, matmat=apply, dtype=float)
    pre = LinearOperator(dims, matvec=precondition, matmat=precondition, dtype=float)
    # The caller checks all lifted residuals against the original H.
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Exited .* accuracies', category=UserWarning)
        levels, vectors = lobpcg(operator, starting, M=pre, largest=False, tol=2e-12, maxiter=32)
    return levels, vectors.T.reshape((-1, *shape))


def _measure(modes, energies, diagonal, coupling, strength, shifts, grid,
             kinetic, check_cancel, to_sine, from_sine):
    """Apply the full Hamiltonian to each lifted mode, channel by channel."""
    norm = np.zeros(len(energies))
    error = np.zeros(len(energies))
    edge = np.zeros(len(energies))
    axes = np.ix_(*(grid[axis][1:] for axis in 'xyz'))
    driven = modes.coefficients @ coupling.T
    for j, shift in enumerate(shifts):
        check_cancel()
        phase = modes.phase(j)
        dressed = modes._values(modes.coefficients, j)
        gauge = phase * np.exp(1j * sum(axis * k for axis, k in zip(axes, shift)))
        # Local multiplication in the photon gauge. Interpolating the atomic
        # coefficients first keeps this an action of H, not of a fitted H.
        local = diagonal[j] * dressed + strength * modes._values(driven, j)
        for i, (energy, envelope) in enumerate(zip(energies, modes.vectors)):
            check_cancel()
            wave = envelope * dressed * gauge
            residual = from_sine(kinetic * to_sine(wave))
            residual += envelope * (local - energy * dressed) * gauge
            density = np.abs(wave) ** 2
            norm[i] += density.sum()
            error[i] += np.vdot(residual, residual).real
            edge[i] += sum(np.take(density, [0, -1], axis=k).sum() for k in range(3))
    return norm, np.sqrt(error / norm), edge / norm


def reduction_budget(spec):
    if not isinstance(spec, dict):
        raise ValueError('grid reduction 须为字典')
    tolerance = float(spec.get('tolerance', 0))
    window = float(spec.get('window_ns', 0))
    if not np.all(np.isfinite([tolerance, window])) or min(tolerance, window) <= 0:
        raise ValueError('grid reduction 需要正的 tolerance 和 window_ns')
    return tolerance, window


def try_local_schur(grid, geometry, shifts, selected, raising, profile, diagonal,
                    kinetic, budget, fallback_exact, max_modes, edge_tolerance,
                    check_cancel, workers, report):
    tolerance, window = budget

    def reject(reason):
        if report is not None:
            report['reduction_rejection'] = reason
        if not fallback_exact:
            raise ValueError('grid 局域 Schur 约化未通过验收：' + reason)
        return None

    if np.any(diagonal[1:] == 0):
        return reject('渐近目标通道简并')
    n_states = geometry['dim'] // geometry['P']
    photons = selected // n_states - selected[0] // n_states
    rows, cols = np.nonzero(raising)
    if np.any(photons[rows] - photons[cols] != 1):
        return reject('场算符与单载频光子索引不一致')
    strength = np.abs(profile)
    nodes = np.linspace(0., strength.max(), 65)
    coupling = raising + raising.conj().T
    try:
        local_energies, table = _dressing(diagonal, coupling, nodes, check_cancel)
    except (ValueError, np.linalg.LinAlgError, LinAlgWarning) as exc:
        return reject(str(exc))

    transforms = dict(type=1, norm='ortho', axes=(0, 1, 2), workers=workers)
    def to_sine(value):
        return fft.dstn(value, **transforms)
    def from_sine(value):
        return fft.idstn(value, **transforms)

    potential = CubicSpline(nodes, local_energies)(strength)
    try:
        energies, vectors = _envelopes(kinetic, potential, max_modes, check_cancel,
                                       to_sine, from_sine)
    except (ValueError, ArpackNoConvergence) as exc:
        return reject(str(exc))
    if not len(energies):
        return reject('局域模型没有负能量候选模')
    table = CubicSpline(nodes, table).c
    intervals = np.searchsorted(nodes[1:-1], strength, side='right')
    modes = DressedModes(selected, vectors, table, intervals, strength - nodes[intervals],
                         np.angle(profile), photons)
    norms, residual, edge = _measure(modes, energies, diagonal, coupling, strength, shifts[selected],
                                     grid, kinetic, check_cancel, to_sine, from_sine)
    integral = CONV * window * residual
    worst = float(integral.max(initial=0.0))
    if report is not None:
        report.update(trial_residual_integral=worst, window_ns=window,
                      tolerance=tolerance, trial_mode_residual_mhz=residual.tolist())
    if not np.isfinite(worst) or worst > tolerance:
        return reject('残差积分 %.6g 超过预算 %.6g' % (worst, tolerance))
    if np.any(residual >= -energies):
        return reject('候选模残差跨过束缚能量阈值')
    if np.any(edge > edge_tolerance):
        return reject('候选束缚模盒边界权重超限')
    modes.vectors /= np.sqrt(norms * grid['dv'])[:, None, None, None]
    if report is not None:
        report.update(method='local_schur', accepted_dimension=1, edge_weights=edge.tolist(),
                      accepted_unknowns=kinetic.size,
                      residual_integral=worst, mode_residual_mhz=residual.tolist())
    return energies, modes
