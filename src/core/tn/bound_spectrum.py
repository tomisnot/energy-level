"""Adaptive spectral weights of the readout trap, with no mode enumeration."""
from functools import partial

import numpy as np
import torch
from scipy import fft
from scipy.linalg import eigh_tridiagonal

from src.core.grid_modes import _trap_modes
from src.core.grid_torch import dstn1
from src.core.spectral_projector import _cdf_bracket

from . import tn
from .bound_schur import schur_projector
from .bound_shift import shifted_projector


_ORDERS = (1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128)
_ROUND = 2e-11
_ENERGY_ROUND = 64. * np.finfo(float).eps
_FFT_TILE_BYTES = 32 * 1024**2


def _squared_norm(value):
    return torch.linalg.vector_norm(value.flatten(1), dim=1).square()


def _moment_bracket(mean, variance, cutoffs):
    """The one-sided variance bound for each side of a spectral cutoff."""
    distance = cutoffs - mean
    denominator = variance + distance**2
    tail = np.divide(variance, denominator, out=np.ones_like(distance), where=denominator > 0.)
    return np.where(distance > 0., 1. - tail, 0.), np.where(distance < 0., tail, 1.)


def _spectral_weights(apply, probes, norms, cutoffs, window, width, check_cancel, *,
                      limit=_ORDERS[-1], enclosure=None):
    """Extend one Lanczos recurrence and retire rows whose bracket is narrow."""
    batch = len(probes)
    rows = torch.where(norms > 0.)[0]
    diag = norms.new_empty((limit, batch))
    links = torch.empty_like(diag)
    norm_host = norms.cpu().numpy()
    lower = np.zeros(batch)
    upper = norm_host.copy()
    if enclosure is not None:
        amplitude_error, full_mass = enclosure
        upper = full_mass.copy()
        zeros = norm_host == 0.
        upper[zeros] = np.minimum(upper[zeros], amplitude_error[zeros].min(1)**2)
    if not len(rows):
        return lower, upper, 0, 0
    current = probes if len(rows) == batch else probes.index_select(0, rows)
    current = current / norms[rows].sqrt()[:, None, None, None, None]
    previous = torch.zeros_like(current)
    beta = norms.new_zeros(len(rows))
    if window:
        cutoffs = (cutoffs[:, None] + [-_ENERGY_ROUND, _ENERGY_ROUND]).ravel()
    else:
        cutoffs = (cutoffs + [-_ENERGY_ROUND, _ENERGY_ROUND]).ravel()
    width_host = width.cpu().numpy()
    calls = longest = 0
    for j in range(limit):
        check_cancel()
        work = apply(current)
        calls += len(rows)
        longest = j + 1
        work.addcmul_(previous, beta[:, None, None, None, None], value=-1.)
        mean = torch.stack([torch.vdot(q, w).real for q, w in zip(current.flatten(1), work.flatten(1))])
        work.addcmul_(current, mean[:, None, None, None, None], value=-1.)
        beta = _squared_norm(work).sqrt()
        diag[j, rows] = mean
        links[j, rows] = beta
        if j + 1 in _ORDERS or j + 1 == limit:
            active = rows.cpu().numpy()
            alphas = diag[:j + 1, rows].cpu().numpy()
            off = links[:j + 1, rows].cpu().numpy()
            can_refine = np.ones(len(active), dtype=bool)
            for sample, (row, d, b) in enumerate(zip(active, alphas.T, off.T)):
                if j == 0:
                    lo, hi = _moment_bracket(d[0], b[0]**2, cutoffs)
                else:
                    nodes, vectors = eigh_tridiagonal(d, b[:-1])
                    masses = vectors[0]**2
                    if b[-1] == 0.:
                        lo = hi = (masses * (nodes < cutoffs[:, None])).sum(1)
                    else:
                        lo, hi = _cdf_bracket(d, b[:-1], nodes, masses, cutoffs, next_link=b[-1])
                mass = norm_host[row]
                if enclosure is not None:
                    # All cutoff margins use the same Lanczos moments.
                    # Intersect their probability intervals after allowing
                    # for the corresponding error in projected amplitude.
                    error = amplitude_error[row]
                    lower_amp = np.sqrt(np.maximum(0., lo) * mass)
                    upper_amp = np.sqrt(np.maximum(0., hi) * mass)
                    # Even exact CDF values would leave at least this
                    # much uncertainty if the margins enclose real mass.
                    tightest_lower = np.maximum(0., upper_amp[::2] - error).max()**2
                    tightest_upper = min(full_mass[row], (lower_amp[1::2] + error).min()**2)
                    floor = tightest_upper - tightest_lower
                    lo = np.maximum(0., lower_amp[::2] - error).max()**2
                    hi = min(full_mass[row], (upper_amp[1::2] + error).min()**2)
                    can_refine[sample] = (floor <= width_host[row]
                                          or hi - lo - floor > .25 * width_host[row])
                elif window:
                    lo, hi = (lo[2] - hi[1]) * mass, (hi[3] - lo[0]) * mass
                else:
                    lo, hi = lo[0] * mass, hi[1] * mass
                next_lo = max(lower[row], lo - _ROUND * mass)
                next_hi = min(upper[row], hi + _ROUND * mass)
                if next_lo <= next_hi:
                    lower[row], upper[row] = next_lo, next_hi
            keep = (upper[active] - lower[active] > width_host[active]) & can_refine
            # An exact breakdown has no next Krylov vector. The last
            # bracket remains usable, including uncertainty at a cutoff.
            keep &= off[-1] > 0.
            band = upper - lower
            scaled_width = np.divide(band, width_host, out=np.zeros_like(band), where=width_host > 0.)
            if scaled_width.sum() <= batch or not keep.any() or j + 1 == limit:
                break
            if not keep.all():
                index = torch.as_tensor(np.flatnonzero(keep), device=rows.device)
                rows = rows.index_select(0, index)
                beta = beta.index_select(0, index)
                current = current.index_select(0, index)
                work = work.index_select(0, index)
        previous, current = current, work.div_(torch.where(beta > 0., beta, 1.)[:, None, None, None, None])
    return lower, upper, calls, longest


def _interior_probe(laboratory, rows, states, phase):
    """Contract the MPS only for this trap component and a few live rows."""
    right = laboratory[3].index_select(0, rows).index_select(2, states)[..., 0]
    right = right * phase
    paired = tn.paired_axis(laboratory)
    if paired is not None:
        axes = [core.index_select(0, rows)[:, 0, 1:, 0] if core is not None else right[:, 1:]
                for core in laboratory[:3]]
        labels = ','.join('b' + label + ('s' if axis == paired else '')
                          for axis, label in enumerate('xyz'))
        probe = torch.einsum(labels + '->bsxyz', *axes)
    else:
        first, second, third = laboratory[:3]
        x = first.index_select(0, rows)[:, 0, 1:]
        y = second.index_select(0, rows)[:, :, 1:]
        z = third.index_select(0, rows)[:, :, 1:]
        probe = torch.einsum('bxi,biyj,bjzk,bks->bsxyz', x, y, z, right)
    return probe.contiguous()


def _sine_axis(value, axis, tiled):
    if not tiled:
        return dstn1(value, (axis,))
    # Every line of the transform stays intact. Slabs share only the
    # destination, so the odd extension needs scratch for one slab.
    split_axis = max((i for i in range(value.ndim) if i != axis % value.ndim), key=value.size)
    slab_bytes = value.numel() * value.element_size() // value.size(split_axis)
    for slab in value.split(max(1, _FFT_TILE_BYTES // slab_bytes), dim=split_axis):
        slab.copy_(dstn1(slab, (axis,)))
    return value


class _Block:
    def __init__(self, columns, shifts, raising, diagonal, profile, kinetic, primary,
                 sigma, complement, report, *, photon_orders, model, tolerance, fft_workers,
                 check_cancel):
        self.columns = columns
        self.primary = primary
        self.complement = complement
        self.device = model.device
        self.fft_workers = fft_workers
        volume_bytes = kinetic.size * 16
        self.full_workspace_bytes = self.workspace_bytes = 12 * volume_bytes * len(columns)
        self.kinetic_actions = self.operator_actions = self.longest = 0
        amplitude = np.abs(profile)
        coupling = amplitude.max() * (raising + raising.conj().T)
        kmax = float(kinetic.max())
        self.energy_scale = max(kmax + np.abs(diagonal).max() + np.linalg.norm(coupling, np.inf),
                                np.finfo(float).tiny)
        if np.any(diagonal[:primary] < 0.):
            raise ValueError('TN 直接束缚投影需以共同的最低逃逸阈值为锚点')
        # In the spatially gauged basis all columns use the same kinetic
        # operator. A single carrier gives the same recoil delta on each edge.
        rows, cols = np.nonzero(raising)
        recoil = shifts[rows[0]] - shifts[cols[0]]
        edge_orders = photon_orders[rows] - photon_orders[cols]
        if (abs(edge_orders[0]) != 1 or not np.all(edge_orders == edge_orders[0])
                or not np.allclose(shifts[rows] - shifts[cols], recoil, rtol=1e-13, atol=1e-13)):
            raise ValueError('TN 直接束缚投影需要单载频的统一光子反冲')
        photon_orders = (photon_orders - photon_orders[0]) * edge_orders[0]

        def gauged_profile():
            axes = np.ix_(*(model.g[a][1:] for a in 'xyz'))
            return profile * np.exp(1j * sum(axis * k for axis, k in zip(axes, recoil)))

        self.dressing = None
        self.window = bool(np.any(diagonal < 0.))
        self.cutoffs = np.asarray([sigma if self.window else 0., 0.]) / self.energy_scale
        self.error = 0.
        self.compact = None
        self.shifted = None
        self._setup_full = None
        self._full_ready = False
        partition = report['partition']
        wide = self.energy_scale > 256. * max(partition['depth_mhz'], kmax)
        if len(columns) == 2 and diagonal[0] == 0. and diagonal[1] > 0.:
            detuning = diagonal[1]
            if detuning > 16. * max(np.abs(coupling[1, 0]), kmax):
                optical = gauged_profile()
                local = optical * raising[1, 0] + optical.conj() * raising[0, 1].conj()
                self._dress(local, detuning, kmax, tolerance)

        def setup_full(details):
            optical = gauged_profile()
            if wide:
                self.shifted = shifted_projector(raising, diagonal, optical, photon_orders, kmax,
                                                 partition, self.device, tolerance, self._kinetic,
                                                 self.energy_scale, check_cancel)
            if self.shifted is not None:
                details.update(self.shifted[-1][-1], spectral_operator='local_shifted_inverse')
                if len(self.shifted) > 1:
                    details['coarse_shift'] = self.shifted[0][-1]
            else:
                self.diagonal = torch.as_tensor(diagonal / self.energy_scale, device=self.device)
                self.field = torch.as_tensor(optical / self.energy_scale, device=self.device)
                plus = torch.as_tensor(raising, device=self.device)
                if len(columns) >= 16 and len(rows) < len(columns)**2 // 3:
                    plus = plus.to_sparse()
                self.couplings = (plus, plus.mH)
                details['spectral_operator'] = 'full_hamiltonian'
            self._full_ready = True

        if self.dressing is None:
            if wide and 2 * primary < len(columns):
                self.compact = schur_projector(
                    coupling, diagonal, amplitude, photon_orders, primary, kmax, sigma, partition,
                    device=self.device, tolerance=tolerance, kinetic=self._kinetic,
                    kinetic_scale=self.energy_scale, gauged_profile=gauged_profile,
                    check_cancel=check_cancel)
            if self.compact is None:
                self.chunk()
                setup_full(report)
            else:
                probe_bytes = volume_bytes * primary
                self.workspace_bytes = 6 * probe_bytes + 5 * min(probe_bytes, _FFT_TILE_BYTES)
                self.refinement = dict(full_probe_rows=0, workspace_limited_rows=0,
                                       full_workspace_bytes=self.full_workspace_bytes)
                report.update(self.compact.report, refinement=self.refinement)
                maximum = (int(torch.cuda.get_device_properties(self.device).total_memory * .7)
                           if self.device.type == 'cuda' else 3 * 1024**3)
                if self.full_workspace_bytes <= maximum:
                    self._setup_full = setup_full
        else:
            report.update(spectral_operator='dressed_kinetic',
                          spectral_margin_mhz=float(self.cutoffs[-1] * self.energy_scale))
        self.kinetic = torch.as_tensor(kinetic / self.energy_scale, device=self.device)
        if self.compact is None:
            report['spectral_reduction_bound'] = float(self.error)
        report['workspace_bytes'] = self.workspace_bytes

    def _dress(self, coupling, detuning, tmax, tolerance):
        """Use the exact local lower eigenvector and keep its full kinetic term."""
        magnitude = np.abs(coupling)
        potential = -2. * magnitude**2 / (detuning + np.hypot(detuning, 2. * magnitude))
        ratio = -coupling / (detuning - potential)
        large = 1. / np.sqrt(1. + np.abs(ratio)**2)
        small = large * ratio
        depth = -potential.min()
        # Rotate H to these local eigenvectors: H = [[A, B†], [B, D + Tq]].
        # Here D >= detuning, ||Tq|| <= tmax, and only T couples the bands.
        # The graph Y=[I;-D^-1 B] has residual HY-YA bounded below.
        cross = 2. * np.abs(small).max() * tmax
        angle = cross / detuning
        residual = angle * np.hypot(cross, tmax + max(depth, tmax))
        budget = tolerance / 32.
        if angle >= budget:
            return
        self.energy_scale = max(depth, tmax, np.finfo(float).tiny)
        margin = max(residual / budget, _ROUND * self.energy_scale)
        mixing = np.hypot(angle + residual / margin, angle)
        self.error = float(2. * mixing + mixing**2)
        self.cutoffs = np.array([-margin, margin]) / self.energy_scale
        self.dressing = torch.as_tensor(np.stack((large, small)), dtype=tn.COMPLEX, device=self.device)
        self.potential = torch.as_tensor(potential / self.energy_scale, device=self.device)
        self.window = False

    def _kinetic(self, value):
        self.kinetic_actions += value.shape[0] * value.shape[1]
        if value.device.type == 'cpu':
            kwargs = dict(type=1, norm='ortho', axes=(-3, -2, -1), workers=self.fft_workers)
            sine = fft.dstn(value.numpy(), **kwargs)
            sine *= self.kinetic.numpy()
            return torch.from_numpy(fft.dstn(sine, overwrite_x=True, **kwargs))
        tiled = value.numel() * value.element_size() > _FFT_TILE_BYTES
        sine = value.clone(memory_format=torch.contiguous_format) if tiled else value
        # Extend one axis at a time to avoid an eightfold 3D temporary.
        for axis in (-3, -2, -1):
            sine = _sine_axis(sine, axis, tiled)
        sine.mul_(self.kinetic)
        for axis in (-1, -2, -3):
            sine = _sine_axis(sine, axis, tiled)
        return sine

    def apply(self, value):
        if self.dressing is not None:
            motion = self._kinetic(value * self.dressing)
            return (motion * self.dressing.conj()).sum(dim=1, keepdim=True) + self.potential * value
        rows = value.transpose(0, 1).flatten(1)
        plus, minus = self.couplings
        forward, reverse = plus @ rows, minus @ rows
        result = self._kinetic(value)
        result += value * self.diagonal[None, :, None, None, None]
        result += self.field * forward.reshape_as(value.transpose(0, 1)).transpose(0, 1)
        result += self.field.conj() * reverse.reshape_as(value.transpose(0, 1)).transpose(0, 1)
        return result

    def _workspace_budget(self):
        if self.device.type == 'cuda':
            free, _ = torch.cuda.mem_get_info(self.device)
            free += torch.cuda.memory_reserved(self.device) - torch.cuda.memory_allocated(self.device)
            return int(free * .7)
        return 3 * 1024**3

    def chunk(self):
        workspace = self.workspace_bytes
        budget = self._workspace_budget()
        if workspace > budget:
            raise MemoryError('TN 直接束缚投影单探针工作区约 %.2f GiB，超出可用预算 %.2f GiB'
                              % (workspace / 2**30, budget / 2**30))
        return max(1, min(budget, 768 * 1024**2) // workspace)

    def _measure(self, operator, probe, norms, cutoffs, width, check_cancel, *,
                 window=False, limit=_ORDERS[-1], enclosure=None):
        lower, upper, calls, longest = _spectral_weights(
            operator, probe, norms, cutoffs, window, width, check_cancel, limit=limit,
            enclosure=enclosure)
        self.operator_actions += calls
        self.longest = max(self.longest, longest)
        return lower, upper

    def _shifted_weights(self, probe, norms, width, check_cancel):
        full = norms.cpu().numpy()

        def project(transform, samples, mass, budget, limit):
            operator, cutoffs, error, _ = transform
            target = torch.maximum(budget * .2, budget - 2. * error * mass)
            lo, hi = self._measure(operator, samples, mass, cutoffs, target, check_cancel, limit=limit)
            margin = error * mass.cpu().numpy()
            return np.maximum(0., lo - margin), np.minimum(mass.cpu().numpy(), hi + margin)

        lo, hi = project(self.shifted[0], probe, norms, width, 8 if len(self.shifted) > 1 else _ORDERS[-1])
        if len(self.shifted) > 1:
            budget = width.cpu().numpy()
            scaled = np.divide(hi - lo, budget, out=np.zeros_like(full), where=budget > 0.)
            if scaled.sum() > len(probe):
                pending = np.flatnonzero(scaled > 1.)
                rows = torch.as_tensor(pending, device=self.device)
                a, b = project(self.shifted[1], probe.index_select(0, rows),
                               norms.index_select(0, rows), width.index_select(0, rows), _ORDERS[-1])
                a, b = np.maximum(lo[pending], a), np.minimum(hi[pending], b)
                valid = a <= b
                lo[pending[valid]], hi[pending[valid]] = a[valid], b[valid]
        return lo, hi

    def _full_weights(self, probe, width, check_cancel):
        norms = _squared_norm(probe)
        if self.shifted is not None:
            return self._shifted_weights(probe, norms, width, check_cancel)
        if self.dressing is not None:
            scalar = (probe * self.dressing.conj()).sum(dim=1, keepdim=True)
            scalar_norms = _squared_norm(scalar)
        else:
            scalar, scalar_norms = probe, norms
        low, high = self._measure(self.apply, scalar, scalar_norms, self.cutoffs, width, check_cancel,
                                  window=self.window)
        # The full near and far spectral projectors differ from the
        # separated trial sectors by at most the residual divided by the
        # distance to the cutoff, plus the graph rotation. Spectral mass
        # inside [-margin, margin] is included in the bracket.
        full = norms.cpu().numpy()
        return np.maximum(0., low - self.error * full), np.minimum(full, high + self.error * full)

    def weights(self, laboratory, rows, populations, width, check_cancel):
        if self.compact is None:
            probe = _interior_probe(laboratory, rows, self.levels, self.phase)
            return self._full_weights(probe, width, check_cancel)
        primary = self.primary
        probe = _interior_probe(laboratory, rows, self.levels[:primary], self.phase[:primary])
        norms = _squared_norm(probe)
        # A physical level can occur at several photon orders. Count each
        # far copy, before restricting the spatial norm to the interior.
        far = populations.index_select(0, rows).index_select(1, self.levels[primary:]).sum(1).clamp_min_(0.)
        near_mass, far_mass = norms.cpu().numpy(), far.cpu().numpy()
        allowance = (np.sqrt(near_mass[:, None]) * self.compact.near_error
                     + np.sqrt(far_mass[:, None]) * self.compact.far_error)
        lo, hi = self._measure(self.compact.apply, probe, norms, self.compact.cutoffs, width,
                               check_cancel, enclosure=(allowance, near_mass + far_mass))
        del probe
        budget = width.cpu().numpy()
        scaled = np.divide(hi - lo, budget, out=np.zeros_like(hi), where=budget > 0.)
        if scaled.sum() <= len(rows):
            return lo, hi
        pending = np.flatnonzero(scaled > 1.)
        available = self._workspace_budget()
        if available >= self.full_workspace_bytes and self._setup_full is not None:
            try:
                self._setup_full(self.refinement)
            except (MemoryError, torch.OutOfMemoryError):
                available = 0
            else:
                available = self._workspace_budget()
            self._setup_full = None
        if not self._full_ready or available < self.full_workspace_bytes:
            self.refinement['workspace_limited_rows'] += len(pending)
            return lo, hi
        size = max(1, min(available, 768 * 1024**2) // self.full_workspace_bytes)
        for subset in np.array_split(pending, (len(pending) + size - 1) // size):
            indices = torch.as_tensor(subset, device=rows.device)
            selected = rows.index_select(0, indices)
            try:
                probe = _interior_probe(laboratory, selected, self.levels, self.phase)
                a, b = self._full_weights(probe, width.index_select(0, indices), check_cancel)
            except (MemoryError, torch.OutOfMemoryError):
                self.refinement['workspace_limited_rows'] += len(subset)
                continue
            finally:
                probe = None
            a, b = np.maximum(lo[subset], a), np.minimum(hi[subset], b)
            valid = a <= b
            lo[subset[valid]], hi[subset[valid]] = a[valid], b[valid]
            self.refinement['full_probe_rows'] += len(subset)
        return lo, hi


class BoundSpectralReadout:
    criterion = 'bound_modes'
    final_only = True
    energies = None
    reports_bounds = True

    def __init__(self, states, trap, model, spec, time_ns, initial, check_cancel):
        self.check_cancel = check_cancel
        self.tolerance = float(spec['bound_modes']['probability_tolerance'])
        self.coordinates = model.coordinates
        self.mode_reports = []
        options = dict(M=spec.get('photon_order'), subspace='exact')
        factory = partial(_Block, model=model, tolerance=self.tolerance,
                          fft_workers=spec['bound_modes'].get('fft_workers'), check_cancel=check_cancel)
        _, self.blocks = _trap_modes(
            dict(spec['bound_modes'], field=trap['label']), states, [trap], options,
            model.g, time_ns, initial, check_cancel, {}, self.mode_reports, 'recapture',
            spectrum_factory=factory, basis_factory=self._install)
        for block in self.blocks:
            block.chunk()
        self.workspace_bytes = max((block.workspace_bytes for block in self.blocks), default=0)
        self.report = dict(stage='recapture', kind=self.criterion, representation='spectral_projector',
                           field=trap['label'], probability_tolerance=self.tolerance,
                           gram_error=self.gram_error, boundary='dirichlet',
                           operator_applications=0, kinetic_applications=0, max_lanczos_steps=0,
                           max_probability_error=0.)

    def _install(self, blocks, geometry, _shifts, _grid, time_ns, n_states):
        blocks = [block for block in blocks if block is not None]
        counts = np.zeros((2, n_states), dtype=int)
        phase = np.exp(1j * (geometry['nphase'] - geometry['nphase'][geometry['p_center']]) * time_ns)
        for block in blocks:
            photons, levels = np.divmod(block.columns, n_states)
            counts[0] += np.bincount(levels[:block.primary], minlength=n_states)
            counts[1] += np.bincount(levels[block.primary:], minlength=n_states)
            block.levels = torch.as_tensor(levels, device=block.device)
            block.phase = torch.as_tensor(phase[photons], device=block.device)
        p, q = counts
        alpha = max((block.complement for block in blocks), default=0.)
        self.gram_error = float(max(0, p.max() - 1) + 2. * alpha * np.sqrt((p * q).max())
                                + alpha**2 * max(0, q.max() - 1))
        if self.gram_error >= 1.:
            raise ValueError('TN 直接束缚投影无法界定光子通道相干重构的误差')
        return blocks

    def estimate(self, laboratory, populations, norm, live, *, momentum_offset=None):
        if momentum_offset is not None:
            phases = (torch.exp((1j * float(shift)) * axis)[None]
                      for axis, shift in zip(self.coordinates, momentum_offset))
            laboratory = tn.multiply_spatial(laboratory, phases)
        lower, upper = np.zeros(len(norm)), np.zeros(len(norm))
        norms = norm.cpu().numpy()
        g = self.gram_error
        occupied_blocks = [populations.index_select(1, block.levels).sum(1) > 0.
                           for block in self.blocks]
        widths = 1.5 * self.tolerance * (1. - g) * norm
        if occupied_blocks:
            widths /= torch.stack(occupied_blocks).sum(0).clamp_min_(1)
        for block, occupied in zip(self.blocks, occupied_blocks):
            active = torch.where(live & occupied)[0]
            if not len(active):
                continue
            for rows in active.split(block.chunk()):
                self.check_cancel()
                lo, hi = block.weights(laboratory, rows, populations, widths.index_select(0, rows),
                                       self.check_cancel)
                ids = rows.cpu().numpy()
                lower[ids] += lo
                upper[ids] += hi
        lower /= 1. + g
        upper = np.minimum(norms, upper / (1. - g))
        inconsistent = lower > upper + _ROUND * norms
        lower = np.where(inconsistent, 0., np.minimum(lower, upper))
        upper = np.where(inconsistent, norms, upper)
        radius = np.divide(upper - lower, 2. * norms, out=np.zeros_like(norms), where=norms > 0.)
        largest = float(radius.max(initial=0.))
        self.report['operator_applications'] = sum(b.operator_actions for b in self.blocks)
        self.report['kinetic_applications'] = sum(b.kinetic_actions for b in self.blocks)
        self.report['max_lanczos_steps'] = max((b.longest for b in self.blocks), default=0)
        self.report['max_probability_error'] = max(self.report['max_probability_error'], largest)
        self.last_bounds = norm.new_tensor(np.stack((lower, upper), axis=1))
        return self.last_bounds.mean(1), None
