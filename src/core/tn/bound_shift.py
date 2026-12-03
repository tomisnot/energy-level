"""A shifted spectral map using the local optical inverse and a kinetic series."""
import numpy as np
import torch


def shifted_projector(raising, diagonal, optical, photon_orders, kinetic_max, partition,
                      device, tolerance, kinetic, kinetic_scale, check_cancel):
    """Return a Hermitian approximation to sigma (H - sigma)^-1 and its error.

    The shift lies between the lower channels and the selected well. For
    this map the wanted energy window is the spectrum below -1.
    """
    depth, below = partition['depth_mhz'], partition['below_mhz']
    shift = -depth - max(depth, 4. * kinetic_max)
    if shift <= below:
        shift = (below - depth) / 2.
    diagonal_shift = diagonal - shift
    gap = np.abs(diagonal_shift).min()
    if gap <= kinetic_max:
        return None
    norm = np.sqrt(1. / np.abs(diagonal_shift))
    sign = np.sign(diagonal_shift)
    peak = np.abs(optical).max()
    coupling = peak * (raising + raising.conj().T)
    whitened = norm[:, None] * coupling * norm
    radius = np.abs(np.linalg.eigvalsh(whitened)).max()
    if radius >= .9:
        return None
    bound = -shift / (gap * (1. - radius))
    if bound * kinetic_max / -shift >= .2:
        return None
    signed = sign[:, None] * whitened
    positive = bool(np.all(sign > 0.))
    if positive:
        values, basis = np.linalg.eigh(whitened)
        inverse = basis.conj().T
    else:
        try:
            values, basis = np.linalg.eig(signed)
            inverse = np.linalg.inv(basis)
        except np.linalg.LinAlgError:
            return None
    pole = np.abs(values).max()
    condition = np.linalg.norm(basis, 2) * np.linalg.norm(inverse, 2)
    if pole >= 1. or condition > 1e4:
        return None
    defect = np.linalg.norm(signed - (basis * values) @ inverse, 2)
    defect += 8. * np.finfo(float).eps * len(diagonal) * condition
    local_error = bound * defect / (1. - pole)
    if (bound + local_error) * kinetic_max / -shift >= .2:
        return None
    left = norm[:, None] * basis
    right = inverse * (sign * norm)
    # Separate the free diagonal. Each remaining pencil correction is
    # rank one, with an amplitude bounded uniformly over the trap beam.
    term_bound = (-shift * np.linalg.norm(left, axis=0) * np.linalg.norm(right, axis=1)
                  * np.abs(values) / (1. - np.abs(values)))
    ordered = np.argsort(term_bound)
    total_bound = np.r_[0., np.cumsum(term_bound[ordered])]
    strength = torch.as_tensor(np.abs(optical).ravel() / peak, device=device)
    unique, indices = np.unique(photon_orders, return_inverse=True)
    phases = torch.as_tensor(np.exp(1j * np.angle(optical.ravel())[:, None] * unique), device=device)
    indices = torch.as_tensor(indices, device=device)
    channels = len(diagonal)
    inverse_diagonal = -shift / diagonal_shift
    free = torch.as_tensor(inverse_diagonal, device=device)
    energy_order = np.argsort(np.abs(diagonal_shift))

    def build_map(target, mixing, max_margin):
        removed = np.searchsorted(total_bound, target / 8., side='right') - 1
        slots = ordered[removed:]
        local = local_error + total_bound[removed]
        rho = (bound + local) * kinetic_max / -shift
        if rho >= .2:
            return None
        kept_left, kept_right = left[:, slots], right[slots]
        magnitude = np.abs(values[slots])
        correction = -shift * magnitude / (1. - magnitude)
        tail_left = np.sqrt(np.cumsum(np.abs(kept_left[energy_order][::-1])**2, axis=0)[::-1])
        tail_right = np.sqrt(np.cumsum(np.abs(kept_right[:, energy_order][:, ::-1])**2, axis=1)[:, ::-1])
        forward = tail_right.T @ (correction * np.linalg.norm(kept_left, axis=0))
        reverse = tail_left @ (correction * np.linalg.norm(kept_right, axis=1))
        # The resolvent difference from omitting T_Q contains C Q on both
        # sides of T_Q. Far channels stay in the optical inverse.
        inverse_tail = np.abs(inverse_diagonal[energy_order]) + .5 * (forward + reverse)
        motion_error = np.r_[kinetic_max / -shift * (inverse_tail / (1. - rho))**2, 0.]
        moving = int(np.flatnonzero(motion_error <= target / 8.)[0])
        motion_slots = torch.as_tensor(energy_order[:moving], device=device)
        # Each term C(-TC)^j is Hermitian. The geometric tail and the
        # resolvent identity bound the truncation and local inverse errors.
        order = (max(0, int(np.ceil(np.log(.5 * target * (1. - rho) / (bound + local))
                                    / np.log(rho))) - 1) if moving else 0)
        tail = (bound + local) * rho**(order + 1) / (1. - rho) if moving else 0.
        error = local / (1. - rho)**2 + motion_error[moving] + tail
        separation = error / mixing
        if separation > max_margin:
            return None
        cutoffs = np.array([-1. - separation, -1. + separation])
        probability_error = 2. * mixing + mixing**2
        a, b, poles = (torch.as_tensor(np.ascontiguousarray(item), dtype=torch.complex128, device=device)
                       for item in (kept_left, kept_right, values[slots]))

        def local_inverse(value):
            rows = value.movedim(1, -1).reshape(len(value), -1, channels)
            result = torch.empty(rows.shape, dtype=rows.dtype, device=device)
            tile = max(1, (32 * 1024**2) // (len(rows) * channels * rows.element_size()))
            for start in range(0, rows.shape[1], tile):
                check_cancel()
                region = slice(start, start + tile)
                phase = phases[region].index_select(1, indices)
                strength_poles = strength[region, None] * poles
                scale = -strength_poles / (1. + strength_poles)
                vector = rows[:, region] * phase.conj()
                mapped = ((vector @ b.T) * scale) @ a.T
                if not positive:
                    mapped += ((vector @ a.conj()) * scale.conj()) @ b.conj()
                    mapped *= .5
                result[:, region] = rows[:, region] * free + (-shift * phase) * mapped
            return result.reshape(len(value), *value.shape[2:], channels).movedim(-1, 1)

        def apply(value):
            term = local_inverse(value)
            total = -term
            for _ in range(order):
                motion = kinetic(term) if moving == channels else torch.zeros_like(term).index_copy_(
                    1, motion_slots, kinetic(term.index_select(1, motion_slots)))
                term = local_inverse(motion).mul_(kinetic_scale / shift)
                total -= term
            return total

        return apply, cutoffs, probability_error, dict(
            sigma_mhz=float(shift), kinetic_series_order=order, optical_rank=len(slots),
            kinetic_channels=moving, operator_error=float(error))

    check_cancel()
    fine = build_map(max(tolerance**2 * 1e-5, np.finfo(float).eps), tolerance / 64., .05)
    if fine is None:
        return None
    coarse = build_map(.1 * tolerance / 8., tolerance / 8., .1)
    if coarse is not None:
        a, b = coarse[-1], fine[-1]
        if (a['kinetic_series_order'] * a['kinetic_channels'] <
                b['kinetic_series_order'] * b['kinetic_channels']
                or a['optical_rank'] < b['optical_rank']):
            return coarse, fine
    return (fine,)
