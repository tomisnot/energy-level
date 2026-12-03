"""A small Schur Hamiltonian for an isolated band of the readout trap."""
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch


@dataclass(frozen=True)
class SchurProjector:
    apply: Callable
    cutoffs: np.ndarray
    near_error: np.ndarray
    far_error: float
    report: dict


def schur_projector(coupling, diagonal, amplitude, photon_orders, primary,
                    kinetic_max, sigma, partition, *, device, tolerance, kinetic,
                    kinetic_scale, gauged_profile, check_cancel):
    """Bound the near-band Hamiltonian and probe errors before allocating a probe."""
    far = diagonal[primary:]
    if not len(far) or np.any(far == 0.):
        return None
    weight = 1. / np.sqrt(np.abs(far))
    sign = np.sign(far)[:, None]
    whitened = weight[:, None] * coupling[primary:, primary:] * weight
    radius = np.linalg.norm(whitened, np.inf)
    if radius >= .9:
        return None
    width = 1. - radius
    local_gap = width * np.abs(far).min()
    if kinetic_max >= local_gap:
        return None
    driving = weight[:, None] * coupling[primary:, :primary]
    driving_norm = np.linalg.norm(driving, 2)
    direct = coupling[:primary, :primary]
    mixing = tolerance / 16.
    depth = partition['depth_mhz']
    if sigma >= -depth:
        return None
    target = max(.00005 * depth * mixing, np.finfo(float).eps * max(1., depth))

    # D_0(s) is the far block without kinetic energy. Expand its whitened
    # inverse for the normalized beam amplitude 0 <= s <= 1.
    response = sign * driving
    step = -sign * whitened
    coefficients = []
    local_rotation = 0.
    for _ in range(128):
        check_cancel()
        term = driving.conj().T @ response
        coefficients.append((term + term.conj().T) * .5)
        local_rotation += np.linalg.norm(weight[:, None] * response, 2)
        response = step @ response
        remainder = np.linalg.norm(response, 2) / width
        if driving_norm * remainder <= target:
            break
    local_rotation += weight.max() * remainder

    # Restoring T_Q in the Schur complement uses D_0^-1 B on both sides.
    # The trial graph [I; -D^-1 B] uses the full far block D.
    rotation = local_rotation / (1. - kinetic_max / local_gap)
    motion_error = kinetic_max * local_rotation * rotation
    norm = (kinetic_max + np.abs(diagonal[:primary]).max() + np.linalg.norm(direct, 2)
            + driving_norm**2 / width + motion_error)
    below, above = -partition['below_mhz'], partition['above_mhz']
    if min(below, above) <= max(norm, -sigma):
        return None

    # Inertia of the Schur complement places exactly dim(P) levels in
    # [-norm, norm], with the other levels beyond the two far edges.
    # The normalized graph has residual <= rotation * norm. Sylvester
    # separation bounds its angle to the true near band at each far edge.
    residual = rotation * norm
    angle = np.hypot(residual / (below - norm), residual / (above - norm))
    if angle >= 1.:
        return None
    cosine = np.sqrt(1. - angle**2)
    alignment = angle * np.sqrt(2. / (1. + cosine))
    length = np.hypot(1., rotation)
    normalization = rotation**2 / (length * (1. + length))
    graph_error = residual * angle / cosine

    # Linear interpolation of the small Schur matrix. The second
    # derivative of s^2 (J + s W)^-1 has norm <= 2 / (1 - ||W||)^3.
    curvature = driving_norm**2 / (4. * width**3)
    cells = max(1, min(8192, int(np.ceil(np.sqrt(curvature / target)))))
    table_error = driving_norm * remainder + curvature / cells**2
    table_error += 64. * np.finfo(float).eps * len(diagonal) * len(coefficients) * norm
    error = motion_error + graph_error + table_error
    # Use the same moments to test several trades between the energy
    # margin and the amplitude allowance at the projection threshold.
    mixings = mixing * np.array([1., 2., 4.])
    margins = length * error / mixings
    if margins[0] > .1 * depth:
        return None
    # Let A be the small Schur Hamiltonian, N the graph normalization,
    # and L the exact near-band Hamiltonian. A N - N L equals
    # (N^-1 - N)L plus a defect of norm at most ||N^-1|| * error.
    # Between the two separated spectral half-lines, the L factor in
    # the Sylvester integral costs at most 1 + (1 + log(||L||/margin))/e.
    # This treats the normalization as a relative perturbation near zero.
    log_range = np.log(np.maximum(1., norm / margins))
    relative_error = rotation**2 / length * (1. + (1. + log_range) / np.e)
    near_error = mixings + 2. * normalization + alignment + relative_error

    # The trap partition excludes the interval (below, -depth). Once
    # the far bands are separated, sigma lies below the entire near band.
    cutoffs = margins[:, None] * [-1., 1.]
    scale = max(norm + table_error, depth)
    nodes = np.linspace(0., 1., cells + 1)
    feedback = np.polynomial.polynomial.polyval(nodes, coefficients).transpose(2, 0, 1)
    onsite = np.diag(diagonal[:primary]) + nodes[:, None, None] * direct
    onsite -= nodes[:, None, None]**2 * feedback
    table = torch.as_tensor(onsite / scale, dtype=torch.complex128, device=device)
    position = torch.as_tensor(np.ravel(amplitude * (cells / amplitude.max())), device=device)
    orders = photon_orders[:primary] - photon_orders[0]
    angles = None
    if np.any(orders):
        angles = torch.as_tensor(np.angle(gauged_profile()).ravel(), device=device)
        orders = torch.as_tensor(orders, device=device)

    def apply(value):
        result = kinetic(value).contiguous().mul_(kinetic_scale / scale)
        rows = value.flatten(2).transpose(1, 2)
        out = result.flatten(2).transpose(1, 2)
        tile = max(1, 16 * 1024**2 // (primary * (primary + len(value)) * value.element_size()))
        for start in range(0, rows.shape[1], tile):
            check_cancel()
            region = slice(start, start + tile)
            point = position[region]
            left = point.long().clamp_max_(cells - 1)
            matrix = table.index_select(0, left)
            matrix.lerp_(table.index_select(0, left + 1), (point - left)[:, None, None].to(table.dtype))
            wave = rows[:, region].permute(1, 2, 0)
            if angles is not None:
                phase = torch.exp(1j * angles[region, None] * orders)
                wave = wave * phase.conj()[..., None]
            mapped = torch.bmm(matrix, wave)
            if angles is not None:
                mapped.mul_(phase[..., None])
            out[:, region].add_(mapped.permute(2, 0, 1))
        return result

    return SchurProjector(apply, cutoffs / scale, near_error,
                          rotation + alignment, dict(
                              spectral_operator='compact_schur', probe_channels=primary,
                              spectral_margin_mhz=float(margins[0]),
                              finest_spectral_margin_mhz=float(margins[-1]),
                              operator_error_mhz=float(error),
                              far_kinetic_error_mhz=float(motion_error),
                              near_probe_amplitude_bound=float(near_error[0]),
                              far_probe_amplitude_bound=float(rotation + alignment)))
