"""Compiled Sambe layout and the low-rank split step, shared by CPU and CUDA."""
from collections import OrderedDict
from dataclasses import dataclass
from math import ceil

import numpy as np
import torch
from scipy import sparse
from scipy.constants import hbar
from scipy.sparse.csgraph import connected_components

from src.core.evolve_util import CONV, env_at
from src.core.grid_fields import _assemble_grid_fields, active_fields
from src.core.grid_geometry import (SampledProfile, absorber_axes, frozen_unitary,
                                    gravity_acceleration, kinetic_axis)
from src.core.grid_subspace import ReachableBlocks

from . import tn
from .spatial import ProfileBank, cross_profile
from src.core.detuned import fold_detuned_pairs


def _array(value, device, dtype=tn.COMPLEX):
    return torch.as_tensor(value, dtype=dtype, device=device)


class Columns:
    """Packed Sambe columns and their laboratory reconstruction."""

    def __init__(self, geo, shift, ids, coordinates, n, device):
        self.ids = ids
        vectors = shift[ids]
        self.recoil = _array(vectors, device, tn.REAL)
        self.common_recoil = bool(np.all(vectors == vectors[0]))
        photons, levels = np.divmod(ids, n)
        self.level_ids = levels
        self.distinct_levels = np.unique(levels).size == levels.size
        self.levels = _array(levels, device, torch.long)
        self.frequencies = geo['nphase'][photons] - geo['nphase'][geo['p_center']]
        self.coordinates = coordinates
        self._pair_rephase = None
        self.center = np.full(n, -1, dtype=int)
        central = np.flatnonzero(photons == geo['p_center'])
        self.center[levels[central]] = central
        self.n = n
        self.groups = []
        for photon in np.unique(photons):
            slots = np.flatnonzero(photons == photon)
            recoil = shift[ids[slots[0]]]
            phase = geo['nphase'][photon] - geo['nphase'][geo['p_center']]
            factors = tuple(torch.exp(1j * axis * float(k)) if k else None
                            for axis, k in zip(coordinates, recoil))
            slot_index = _array(slots, device, torch.long)
            self.groups.append((slot_index, self.levels.index_select(0, slot_index),
                                float(phase), factors))

    def initial(self, vector):
        support = np.flatnonzero(vector)
        core = np.zeros(len(self.ids), complex)
        core[self.center[support]] = vector[support]
        return core

    def free_recoil(self, cores):
        """A shared recoil per trajectory makes free motion a product of local maps."""
        if self.common_recoil:
            return self.recoil[:1].repeat(cores[3].shape[0], 1)
        occupied = cores[3].ne(0.).any(dim=(1, 3))
        first = occupied.to(torch.int32).argmax(dim=1)
        recoil = self.recoil.index_select(0, first)
        if tn.paired_axis(cores) is not None:
            return recoil
        mixed = (self.recoil != recoil[:, None]).any(dim=2) & occupied
        return None if mixed.any() else recoil

    def level_weights(self, weights):
        """Map column weights to physical levels on an isometric support."""
        return weights.new_zeros((len(weights), self.n)).index_add_(1, self.levels, weights)

    def laboratory(self, cores, time_ns, compress, *, recoil=None, columns=None):
        """Reconstruct the optical laboratory frame, leaving the common force phase factored out."""
        if columns is not None:
            cores = [*cores[:3], cores[3].index_select(2, columns)]
        position = tn.fft(cores, inverse=True)
        c = position[3]
        axis = tn.paired_axis(position)
        if axis is not None:
            if self._pair_rephase is None or self._pair_rephase[0] != axis:
                self._pair_rephase = axis, torch.exp(1j * self.coordinates[axis][:, None]
                                                     * self.recoil[:, axis])
            phase = _array(np.exp(-1j * self.frequencies * time_ns), c.device)
            factors = self._pair_rephase[1]
            levels = self.levels
            if columns is not None:
                factors = factors.index_select(1, columns)
                phase = phase.index_select(0, columns)
                levels = levels.index_select(0, columns)
            phased = c * (factors * phase)[None, :, :, None]
            right = c.new_zeros(c.shape[:2] + (self.n, 1))
            right.index_add_(2, levels, phased)
            for i, factor in enumerate(self.groups[0][3]):
                if i != axis and factor is not None:
                    position[i] = position[i] * factor[None, None, :, None]
            return [*position[:3], right]
        if recoil is not None:
            # One recoil per row on the occupied support. All rephasing is
            # local and needs no MPS sum or compression.
            phase = _array(np.exp(-1j * self.frequencies * time_ns), c.device)
            right = c.new_zeros(c.shape[:2] + (self.n, 1))
            right.index_add_(2, self.levels, c * phase[None, None, :, None])
            spatial = [core * torch.exp(1j * recoil[:, a, None] * x)[:, None, :, None]
                       for a, (core, x) in enumerate(zip(position[:3], self.coordinates))]
            return [*spatial, right]
        combined = None
        for slots, levels, frequency, factors in self.groups:
            part = [core if factor is None else core * factor[None, None, :, None]
                    for core, factor in zip(position[:3], factors)]
            right = c.new_zeros(c.shape[:2] + (self.n, 1))
            right.index_copy_(2, levels, c.index_select(2, slots)
                              * np.exp(-1j * frequency * time_ns))
            part.append(right)
            combined = part if combined is None else compress(tn.add(combined, part))
        return combined


@dataclass(frozen=True)
class _Term:
    wave: int
    power: int
    matrix: sparse.csr_matrix
    edges: torch.Tensor
    amplitudes: torch.Tensor
    norm_bound: float
    profile: tuple | None = None
    profile_bound: float = 1.
    profile_error: float = 0.


class Support:
    """Exact structural support of a fused batch, expanded by drives and jumps."""

    def __init__(self, columns):
        self.columns = np.flatnonzero(columns)
        self.labels = self.groups = None
        self.indices = None

    def extend(self, columns):
        if not np.isin(columns, self.columns).all():
            self.columns = np.union1d(self.columns, columns)
            self.labels = self.groups = None
            self.indices = None

    def close(self, labels):
        if labels is not self.labels:
            self.groups = np.unique(labels[self.columns])
            self.columns = np.flatnonzero(np.isin(labels, self.groups))
            self.labels = labels
            self.indices = None
        return self.groups

    def sparse_indices(self, core, *, fraction=.1):
        # The FFT pair benefits from gathering at higher occupancy than a
        # pointwise phase. The cutoff only selects a kernel.
        if len(self.columns) > core.size(2) * fraction:
            return None
        if self.indices is None:
            self.indices = _array(self.columns, core.device, torch.long)
        return self.indices


class _Uniform:
    """One coupling topology and its sparse block assembly templates."""

    def __init__(self, matrices, labels, *, check_cancellation=True):
        self.labels = labels
        sizes = np.bincount(labels)
        columns = np.flatnonzero(sizes[labels] > 1)
        columns = columns[np.argsort(labels[columns], kind='stable')]
        cuts = np.flatnonzero(np.diff(labels[columns])) + 1
        self.blocks = {labels[block[0]]: block for block in np.split(columns, cuts) if block.size}
        self.matrices = matrices
        self.diagonals = tuple(matrix.diagonal().real for matrix in matrices)
        self.templates = {}
        self.overlaps = None
        if check_cancellation and len(matrices) > 1:
            counts = sum(matrix.astype(bool).astype(np.int32) for matrix in matrices)
            shared = (counts > 1).tocoo()
            mask = shared.row != shared.col
            if mask.any():
                rows, cols = shared.row[mask], shared.col[mask]
                self.overlaps = np.asarray([np.asarray(m[rows, cols]).ravel() for m in matrices])

    def resolved(self, coefficients):
        """Keep exactly canceled edges out of the blocks sent to the solver."""
        if self.overlaps is not None:
            summed = sum(c * v for c, v in zip(coefficients, self.overlaps))
            if np.any(summed == 0.):
                matrix = sum(c * m for c, m in zip(coefficients, self.matrices))
                matrix.eliminate_zeros()
                _, labels = connected_components(matrix.astype(bool), directed=False)
                return _Uniform(self.matrices, labels, check_cancellation=False)
        return self

    def template(self, group, model):
        if group not in self.templates:
            block = self.blocks[group]
            levels = model.columns.level_ids[block]
            # Relative photon indices remove any spectator translation
            # before floating-point energy assembly. The discarded anchor
            # is restored as a scalar phase for this block.
            quanta = model.photon_quanta[block]
            diagonal = model.energies[levels] - model.energies[levels[0]]
            for order, frequency in zip((quanta - quanta[0]).T, model.geo['carrier_mhz']):
                diagonal -= order * frequency
            matrices = tuple(matrix[block][:, block].tocoo() for matrix in self.matrices)
            real = all(not np.any(matrix.data.imag) for matrix in matrices)
            entries = tuple((m.row, m.col, m.data.real if real else m.data) for m in matrices)
            signature = (diagonal.tobytes(), tuple(tuple(axis.tobytes() for axis in term)
                                                  for term in entries))
            self.templates[group] = (_array(block, model.device, torch.long), diagonal, entries,
                                     real, signature, model.diag_mhz[block[0]])
        return self.templates[group]


class _LocalStep:
    def __init__(self, phase, topology):
        self.phase = phase
        self.topology = topology
        self.blocks = {}
        self.spectra = {}
        self.nbytes = phase.numel() * phase.element_size()


class TTEngine:
    """One Hamiltonian and stepper for the entire interval."""

    def __init__(self, states, fields, duration, g, ext, initial, radiation,
                 device, compression, *, per_freq_M=None, r_crit=0.):
        self.g = g
        self.shape = tuple(g['n' + a] for a in 'xyz')
        self.device = device
        self.compress = compression
        self.coordinates = tuple(_array(g[a], device, tn.REAL) for a in 'xyz')
        self.k = tuple(_array(g['k' + a], device, tn.REAL) for a in 'xyz')
        self.coeff = g['kinetic_coefficient']
        self.gravity_m_s2 = gravity_acceleration(ext.get('gravity_m_s2'))
        self.k_acceleration = (g['mass_kg'] * 1e-15 / hbar) * self.gravity_m_s2
        self.has_gravity = bool(np.any(self.gravity_m_s2))
        self.energies = np.array([float(state['E_mhz']) for state in states])
        self.energies -= self.energies.min()
        self.fields = active_fields(fields, 0., duration)
        self.ac_r_crit = float(r_crit)
        self.fields, shifts, self.ac_report = fold_detuned_pairs(
            self.energies, self.fields, max_mixing=self.ac_r_crit, duration=duration,
            decaying=radiation.gamma > 0.)
        options = dict(M=per_freq_M, t_max_ns=duration)
        compact = ext.get('subspace', 'exact') == 'exact' and not radiation.coupled
        starts = np.unique(np.r_[np.flatnonzero(initial),
                                 radiation.targets[radiation.targets < len(states)]])
        guard_initial = np.zeros_like(initial)
        guard_initial[starts] = 1.
        geo, recoil, ops = _assemble_grid_fields(
            self.fields, self.energies, options, g, compact=True, psi0=guard_initial,
            structured=True)
        self.geo = geo
        ids = np.arange(geo['dim'])
        if compact:
            required = geo['p_center'] * len(states) + starts
            ids, _ = ReachableBlocks(ops, geo['dim']).close(required, tuple(range(len(ops))))
            ids = np.sort(ids)
        self.columns = Columns(geo, recoil, ids, self.coordinates, len(states), device)
        projection = recoil[ids] @ self.k_acceleration
        self._gravity_recoil = _array(projection, device, tn.REAL) if np.any(projection) else None
        self._recoil = recoil
        self.photon_quanta = np.asarray(geo['nvecs'], int).reshape(-1, geo['P']).T[ids // len(states)]
        self.diag_mhz = geo['diag'][ids]
        self.diag = _array(self.diag_mhz, device, tn.REAL)
        self.recoil_groups = [torch.unique(column, sorted=True, return_inverse=True)
                              for column in self.columns.recoil.T]
        shift_by_field = {id(f): shift for f, shift in zip(self.fields, shifts)}
        self.fields = [f for f, _, _ in ops]
        self.terms = self._terms(ops, shift_by_field)
        self._profile_axes = {i: tuple(axis for axis, factor in enumerate(term.profile)
                                      if factor is not None)
                              for i, term in enumerate(self.terms) if term.profile is not None}
        if self._profile_axes:
            supports = [set(rows).union(cols) for rows, cols in
                        (term.matrix.nonzero() for term in self.terms)]
            overlaps = sparse.csr_matrix([[not a.isdisjoint(b) for b in supports] for a in supports])
            _, self._term_components = connected_components(overlaps, directed=False)
        # The source is a product. A spectator coordinate stays a product
        # when the Hamiltonian acts on it only through one-coordinate terms.
        coupled = {axis for axis, (recoil, _) in enumerate(self.recoil_groups) if len(recoil) > 1}
        coupled.update(axis for axes in self._profile_axes.values() for axis in axes)
        self.paired_axis = None
        if len(coupled) == 1:
            axis, = coupled
            if compression.chi_max is None or min(self.shape[axis], len(ids)) <= compression.chi_max:
                self.paired_axis = axis
        rates = absorber_axes(g, ext)
        self.absorber = (None if rates is None else tuple(_array(axis, device, tn.REAL) for axis in rates))
        self._kick_cache = None
        self._free_cache = None
        self._absorber_cache = None
        self._local_cache = OrderedDict()
        self._uniform_topologies = OrderedDict()
        self._graph = ReachableBlocks([(None, term.matrix, None) for term in self.terms], len(ids))
        self._weak_cache = None
        self._profile_cache = None
        self._profile_banks = OrderedDict()
        self._diagonal_cache = None
        self.max_uniform_block = 1
        self.uniform_eigensolves = 0
        self.uniform_spectral_reuses = 0
        self.two_site_kicks = 0
        self.kick_residual = 0.
        self.kick_discarded = 0.
        self.weak_uniform_steps = 0
        self.used_spatial_step = False
        self.profile_step_error = 0.
        self.profile_bank_actions = 0

    @property
    def uniform_workspace_bytes(self):
        uniform = tuple(i for i in range(len(self.terms)) if i not in self._profile_axes)
        labels = self._graph.labels(uniform)
        largest = np.bincount(labels).max(initial=1)
        return int(6 * largest**2 * np.dtype(np.complex128).itemsize)

    @property
    def local_commutes_with_kinetic(self):
        return self.columns.common_recoil and not self._profile_axes and self.absorber is None

    def squeeze(self, cores, targets):
        """Pack dark-state columns, reserving central columns for retained jumps."""
        occupied = np.flatnonzero(cores[3].ne(0.).any(dim=(0, 1, 3)).cpu().numpy())
        slots = np.union1d(occupied, self.columns.center[targets])
        if not len(slots) or len(slots) == len(self.columns.ids):
            return None, None
        layout = Columns(self.geo, self._recoil, self.columns.ids[slots], self.coordinates,
                         self.columns.n, self.device)
        return _array(slots, self.device, torch.long), layout

    def momentum_offset(self, time_ns):
        """Laboratory wave vector minus the accelerated-frame wave vector."""
        return time_ns * self.k_acceleration if self.has_gravity else None

    def _gravity_factors(self, dt, midpoint, slots=None):
        # psi_lab = exp(i q(t)·r) psi_acc, q(t) = m g t / hbar.
        # The scalar potential -m g·r is then included in K(k + recoil + q).
        # Factoring out the force-free kinetic phase leaves only one-site terms.
        tau = -1j * CONV * dt * self.coeff
        spatial = tuple(torch.exp(k * (2. * tau * midpoint * float(rate)))[None] if rate else None
                        for k, rate in zip(self.k, self.k_acceleration))
        internal = None
        if self._gravity_recoil is not None:
            recoil = self._gravity_recoil if slots is None else self._gravity_recoil.index_select(0, slots)
            internal = torch.exp((2. * tau * midpoint) * recoil)
        mean_q2 = float(self.k_acceleration @ self.k_acceleration) * (midpoint**2 + dt**2 / 12.)
        return spatial, internal, np.exp(tau * mean_q2)

    def _free_pair(self, cores, axis, dt, energy_dt, midpoint, slots, columns=None):
        key = (axis, dt, energy_dt)
        if self._free_cache is None or self._free_cache[0] != key or self._free_cache[1] is not slots:
            factors = self._kinetic_factors(-1j * CONV * dt, axis, selected=slots)
            diagonal = self.diag if slots is None else self.diag.index_select(0, slots)
            factors[axis].mul_(torch.exp((-1j * CONV * energy_dt) * diagonal))
            self._free_cache = key, slots, factors
        force = self._gravity_factors(dt, midpoint, slots) if self.has_gravity else None
        return self._multiply_pair(cores, axis, self._free_cache[2], columns, force=force)

    def free_step(self, cores, dt, recoil, slots=None, *, midpoint):
        """Exact free unitary on a fused pair or a common-recoil support."""
        axis = tn.paired_axis(cores)
        if axis is not None:
            return self._free_pair(cores, axis, dt, dt, midpoint, slots)
        tau = -1j * CONV * dt
        shift = midpoint * self.k_acceleration
        variance = (dt * self.k_acceleration)**2 / 12.
        factors = (torch.exp(tau * self.coeff * ((k + recoil[:, a, None] + float(shift[a])).square()
                                                 + float(variance[a])))
                   for a, k in enumerate(self.k))
        result = tn.multiply_spatial(cores, factors)
        result[3] = result[3] * torch.exp(tau * self.diag)[None, None, :, None]
        return result

    def _terms(self, ops, shifts):
        terms = []
        self.profile_discarded = 0.
        self.profile_residual = 0.
        self.max_profile_rank = 1

        def operator(wave, power, matrix, factors, bound, error=0.):
            matrix.sum_duplicates()
            matrix.eliminate_zeros()
            matrix.sort_indices()
            entries = matrix.tocoo()
            edges = _array(np.stack((entries.row, entries.col)), self.device, torch.long)
            magnitude = abs(matrix)
            norm_bound = float(np.sqrt(magnitude.sum(0).max() * magnitude.sum(1).max()))
            terms.append(_Term(wave, power, matrix, edges, _array(entries.data, self.device),
                               norm_bound, factors, bound, error))

        def append(wave, power, matrix, profile):
            factors, bound, residual = None, 1., 0.
            if isinstance(profile, tuple):
                factors = tuple(None if factor is None else _array(factor, self.device)[None, :, None]
                                for factor in profile)
            elif profile is not None:
                budget = min(1e-10, self.compress.tolerance / 10.)
                train, loss, residual, peak = cross_profile(profile.sample, self.shape, budget)
                factors = tuple(_array(core if phase is None else core * phase[None, :, None],
                                       self.device) for core, phase in zip(train, profile.phase_factors))
                self.profile_discarded = max(self.profile_discarded, loss)
                self.profile_residual = max(self.profile_residual, residual)
                self.max_profile_rank = max(self.max_profile_rank, *(core.shape[2] for core in train))
                bound = peak + residual
            operator(wave, power, matrix, factors, bound, residual)
            return factors, bound, residual

        ids = self.columns.ids
        for i, (field, plus, profile) in enumerate(ops):
            coupling = plus[ids][:, ids]
            if coupling.nnz:
                adjoint = coupling.getH().tocsr()
                if profile is None:
                    append(i, 1, coupling + adjoint, None)
                else:
                    factors, bound, error = append(i, 1, coupling, profile)
                    operator(i, 1, adjoint, tuple(None if f is None else f.conj() for f in factors),
                             bound, error)
            shifts_here = shifts[id(field)][ids % self.columns.n]
            if np.any(shifts_here):
                matrix = sparse.diags(shifts_here, format='csr')
                intensity = None
                if isinstance(profile, SampledProfile):
                    intensity = SampledProfile(lambda *indices: np.abs(profile.sample(*indices))**2,
                                               (None,) * 3)
                append(i, 2, matrix, intensity)
        return terms

    def _kinetic_factors(self, tau, paired_axis, selected=None):
        operators = []
        for a, (recoil, slots) in enumerate(self.recoil_groups):
            energy = kinetic_axis(self.coeff, self.k[a], recoil)
            table = torch.exp(tau * energy)
            if paired_axis is not None:
                if a == paired_axis and selected is not None:
                    slots = slots.index_select(0, selected)
                factor = table[:, slots] if a == paired_axis else table[:, 0][None]
            else:
                factors, residual, discarded = tn.axis_column_factors(
                    table, slots, a, self.shape, self.compress.tolerance / 4.)
                factor = factors, residual, discarded, table
            operators.append(factor)
        return operators

    @staticmethod
    def _multiply_forced_tiles(core, kinetic, spatial, internal):
        # A bounded scratch tile lets CUDA read and write the batched state
        # once. Only the small phase tile receives the three multiplies.
        result = torch.empty_like(core)
        row_bytes = kinetic.size(1) * kinetic.element_size()
        rows = min(kinetic.size(0), max(1, 2 * 1024**2 // row_bytes))
        scratch = kinetic.new_empty((rows, kinetic.size(1)))
        for start in range(0, kinetic.size(0), rows):
            stop = min(start + rows, kinetic.size(0))
            phase = scratch[:stop - start]
            if spatial is not None:
                torch.mul(kinetic[start:stop], spatial[0, start:stop, None], out=phase)
                if internal is not None:
                    phase.mul_(internal)
            else:
                torch.mul(kinetic[start:stop], internal, out=phase)
            torch.mul(core[:, start:stop], phase[None, :, :, None], out=result[:, start:stop])
        return result

    @staticmethod
    def _multiply_pair(cores, axis, factors, columns=None, *, force=None):
        result = list(cores)
        first, second = (i for i in range(3) if i != axis)
        spatial, fc, phase = force if force is not None else ((None, None, None), None, None)
        for i in (first, second):
            factor = factors[i]
            if i == first and phase is not None:
                factor = factor * phase
            if spatial[i] is not None:
                factor = factor * spatial[i]
            result[i] = cores[i] * factor[:, None, :, None]
        kinetic, force_axis = factors[axis], spatial[axis]
        core = cores[3]
        if force_axis is None and fc is None:
            right = tn.scale_columns(core, kinetic[None, :, :, None], columns)
        elif (columns is None and core.is_cuda and core.nbytes >= 64 * 1024**2
              and kinetic.nbytes > 2 * 1024**2):
            right = TTEngine._multiply_forced_tiles(core, kinetic, force_axis, fc)
        else:
            selected, phase = core, kinetic
            if columns is not None:
                selected, phase = core.index_select(2, columns), kinetic.index_select(1, columns)
                if fc is not None:
                    fc = fc.index_select(0, columns)
            right = selected * phase[None, :, :, None]
            if force_axis is not None:
                right.mul_(force_axis[:, :, None, None])
            if fc is not None:
                right.mul_(fc[None, None, :, None])
            if columns is not None:
                right = core.new_zeros(core.shape).index_copy_(2, columns, right)
        result[3] = right
        return result

    def _kick(self, cores, dt, midpoint, support, *, slots=None):
        paired = tn.paired_axis(cores)
        key = (dt, paired)
        if self._kick_cache is None or self._kick_cache[0] != key or self._kick_cache[1] is not slots:
            self._kick_cache = key, slots, self._kinetic_factors(-1j * CONV * dt, paired, selected=slots)
        kinetic = self._kick_cache[2]
        if paired is not None:
            columns = support.sparse_indices(cores[3]) if support is not None else None
            force = self._gravity_factors(dt, midpoint, slots) if self.has_gravity else None
            return self._multiply_pair(cores, paired, kinetic, columns, force=force)
        for axis, (factors, residual, discarded, table) in enumerate(kinetic):
            core = cores[axis]
            b, left, dim, bond = core.shape
            width = cores[3].shape[2]
            rank = factors[axis].shape[-1]
            if (axis == len(cores) - 2 and rank > 1 and min(left * dim, width) <= 2 * bond * rank
                    and b * left * dim * width * core.element_size() <= 64 * 1024**2):
                column_group = self.recoil_groups[axis][1]
                cores = self.compress.adjacent_kick(cores, table[:, column_group])
                self.two_site_kicks += 1
            else:
                cores = tn.diagonal(cores, factors, self.compress, operator_error=residual)
                self.kick_residual = max(self.kick_residual, residual)
                self.kick_discarded = max(self.kick_discarded, discarded)
        if self.has_gravity:
            spatial, internal, phase = self._gravity_factors(dt, midpoint)
            cores = tn.multiply_spatial(cores, spatial)
            cores[0] = cores[0] * phase
            if internal is not None:
                cores[3] = cores[3] * internal[None, None, :, None]
        return cores

    def _weak_uniform_step(self, cores, terms, dt):
        """Evaluate the same exponential to roundoff with one Dyson term."""
        support = np.flatnonzero(cores[3].ne(0.).any(dim=(0, 1, 3)).cpu().numpy())
        key = (dt, support.tobytes())
        if self._weak_cache is None or self._weak_cache[0] != key:
            tau = CONV * dt
            phase = np.exp(-1j * tau * self.diag_mhz)
            self._weak_cache = key, _array(phase, self.device), _array(support, self.device, torch.long), {}
        _, phase, columns, operators = self._weak_cache
        original = cores[3].index_select(2, columns)
        right = cores[3] * phase[None, None, :, None]
        for coefficient, term in terms:
            term_key = (term.wave, term.power)
            if term_key not in operators:
                matrix = term.matrix[:, support].tocoo()
                rows, row_ids = np.unique(matrix.row, return_inverse=True)
                tau = CONV * dt
                diff = tau * (self.diag_mhz[matrix.row] - self.diag_mhz[support[matrix.col]])
                data = (-1j * tau) * matrix.data * np.exp(.5j * diff) * np.sinc(diff / (2 * np.pi))
                edges = _array(np.stack((row_ids, matrix.col)), self.device, torch.long)
                operator = torch.sparse_coo_tensor(edges, _array(data, self.device),
                                                   (len(rows), len(support))).coalesce()
                operators[term_key] = _array(rows, self.device, torch.long), operator
            rows, operator = operators[term_key]
            if rows.numel():
                update = tn.apply_internal([*cores[:3], original], operator)[3]
                right.index_add_(2, rows, update * (coefficient * phase[rows])[None, None, :, None])
        return [*cores[:3], right]

    def _advance_internal(self, cores, active, coefficients, dt, support):
        if not active:
            if self._diagonal_cache is None or self._diagonal_cache[0] != dt:
                self._diagonal_cache = dt, torch.exp((-1j * CONV * dt) * self.diag)
            return [*cores[:3], cores[3] * self._diagonal_cache[1][None, None, :, None]]
        terms = [(value, self.terms[i]) for i, value in zip(active, coefficients)]
        # The integrated interaction-picture norm is at most beta.
        # exp(beta) * beta**2 / 2 bounds all omitted Dyson terms.
        beta = (CONV * dt) * sum(abs(coefficient) * term.norm_bound for coefficient, term in terms)
        if beta <= np.sqrt(np.finfo(float).eps / 2.):
            self.weak_uniform_steps += 1
            if support is not None:
                support.close(self._graph.labels(active))
            return self._weak_uniform_step(cores, terms, dt)
        key = (active, coefficients, dt)
        limit = 64 * 1024**2
        local = self._local_cache.pop(key, None)
        if local is None:
            if self._local_cache and next(reversed(self._local_cache.values())).nbytes >= limit:
                self._local_cache.clear()
            topology = self._uniform_topologies.pop(active, None)
            if topology is None:
                topology = _Uniform(tuple(term.matrix for _, term in terms), self._graph.labels(active))
            self._uniform_topologies[active] = topology
            if len(self._uniform_topologies) > 8:
                self._uniform_topologies.popitem(last=False)
            topology = topology.resolved(coefficients)
            diagonal = self.diag_mhz.copy()
            for (coefficient, _), values in zip(terms, topology.diagonals):
                diagonal += coefficient * values
            local = _LocalStep(_array(np.exp(-1j * CONV * dt * diagonal), self.device), topology)
        self._local_cache[key] = local
        topology = local.topology
        selected = support.sparse_indices(cores[3]) if support is not None else None
        right = tn.scale_columns(cores[3], local.phase[None, None, :, None], selected)
        if not topology.blocks:
            return [*cores[:3], right]
        # A disconnected block with identically zero input contributes zero.
        # Solve only occupied blocks as the pulse or a jump brings them into use.
        if support is None:
            occupied = cores[3].ne(0.).any(dim=(0, 1, 3)).cpu().numpy()
            groups = np.unique(topology.labels[occupied])
        else:
            groups = support.close(topology.labels)
        for group in groups:
            if group not in topology.blocks:
                continue
            if group not in local.blocks:
                columns, diagonal, entries, real, signature, anchor = topology.template(group, self)
                unitary = local.spectra.get(signature)
                if unitary is None:
                    h = np.diag(diagonal.astype(float if real else complex))
                    for (coefficient, _), (row, col, data) in zip(terms, entries):
                        h[row, col] += coefficient * data
                    unitary = frozen_unitary(_array(h, self.device, tn.REAL if real else tn.COMPLEX), dt)
                    local.spectra[signature] = unitary
                    local.nbytes += unitary.numel() * unitary.element_size()
                    self.uniform_eigensolves += 1
                    self.max_uniform_block = max(self.max_uniform_block, len(columns))
                else:
                    self.uniform_spectral_reuses += 1
                local.blocks[group] = columns, unitary, np.exp((-1j * CONV * dt) * anchor)
            columns, unitary, phase = local.blocks[group]
            value = cores[3].index_select(2, columns)
            flat = value[..., 0].reshape(-1, len(columns))
            update = torch.addmm(flat, flat, unitary.T, beta=0., alpha=complex(phase))
            right.index_copy_(2, columns, update.view_as(value))
        while len(self._local_cache) > 1 and (len(self._local_cache) > 16 or
                sum(value.nbytes for value in self._local_cache.values()) > limit):
            self._local_cache.popitem(last=False)
        return [*cores[:3], right]

    def _profile_bank(self, active):
        if active in self._profile_banks:
            self._profile_banks.move_to_end(active)
            return self._profile_banks[active]
        profiles = [self.terms[i].profile for i in active]
        ranks = [tuple(1 if profile is None or profile[axis] is None else profile[axis].shape[2]
                       for axis in range(3)) for profile in profiles]
        bank = None
        if any(max(rank) > 1 for rank in ranks):
            left = 1
            for size, widths in zip(self.shape, zip(*ranks)):
                right = sum(widths)
                if left * size * right * self.diag.element_size() * 2 > 64 * 1024**2:
                    break
                left = min(left * size, right)
            else:
                bank = ProfileBank(profiles, self.shape, self.terms[active[0]].amplitudes)
        self._profile_banks[active] = bank
        if len(self._profile_banks) > 4:
            self._profile_banks.popitem(last=False)
        return bank

    def _advance_profile(self, cores, active, coefficients, dt):
        self.used_spatial_step = True
        if self._profile_cache is None or self._profile_cache[0] != dt:
            self._profile_cache = dt, {}
        stored = self._profile_cache[1]
        tau = CONV * dt
        bank = self._profile_bank(active) if self.max_profile_rank > 1 else None
        operators = []
        bound = error = 0.
        for j, (i, coefficient) in enumerate(zip(active, coefficients)):
            term = self.terms[i]
            if i not in stored:
                rows, cols = term.edges
                diff = tau * (self.diag[rows] - self.diag[cols])
                # First Magnus term centered at the middle of the step,
                # in the interaction picture of the bare diagonal.
                values = (-1j * tau) * torch.sinc(diff / (2 * np.pi)) * term.amplitudes
                magnitude = values.abs()
                row_bound = torch.zeros_like(self.diag).index_add_(0, rows, magnitude).max()
                col_bound = torch.zeros_like(self.diag).index_add_(0, cols, magnitude).max()
                size = (len(self.diag),) * 2
                matrix = torch.sparse_coo_tensor(term.edges, values, size, is_coalesced=True)
                strength = float((row_bound * col_bound).sqrt())
                profile = None if term.profile is None else (*term.profile, None)
                stored[i] = matrix, profile, strength
            matrix, profile, strength = stored[i]
            shared_error = 0. if bank is None else bank.errors[j]
            weighted = abs(coefficient) * strength
            bound += weighted * (term.profile_bound + shared_error)
            error += weighted * (term.profile_error + shared_error)
            operators.append((matrix, profile, coefficient))
        if error:
            self.profile_step_error = max(self.profile_step_error, float(np.expm1(error)))
        if bank is not None:
            stack = bank.stack([matrix for matrix, _, _ in operators], dt)
            weights = bank.tail * _array(coefficients, self.device)[None]
        scales = max(1, ceil(bound))
        # Scale each exponential to operator norm <= 1. The Taylor remainder
        # is at most e times the first omitted scalar term.
        norm = bound / scales
        tail, terms_needed = norm, 0
        budget = np.finfo(float).eps / (3. * scales)
        while tail > budget:
            terms_needed += 1
            tail *= norm / (terms_needed + 1)
        for _ in range(scales):
            result = term_state = cores
            for order in range(1, terms_needed + 1):
                divisor = scales * order
                if bank is not None and bank.fits(term_state):
                    term_state = bank.apply(term_state, stack, weights, 1. / divisor, self.compress)
                    self.profile_bank_actions += 1
                else:
                    next_term = None
                    for matrix, profile, coefficient in operators:
                        component = tn.apply_internal(term_state, matrix)
                        component[3] = component[3] * (coefficient / divisor)
                        if profile is not None:
                            component = tn.diagonal(component, profile, self.compress)
                        next_term = (component if next_term is None
                                     else self.compress(tn.add(next_term, component)))
                    term_state = next_term
                result = self.compress(tn.add(result, term_state))
            cores = result
        return cores

    def _advance_local(self, cores, active, profiles, coefficients, dt, support):
        """Evolve disjoint internal blocks and spatially coupled blocks together."""
        internal, correction = active, ()
        if profiles:
            # Keep every term that can mix with a spatial term in the same
            # Magnus generator. The remaining internal factors commute with it.
            components = self._term_components
            coupled = {components[i] for i in profiles}
            internal = tuple(i for i in active if components[i] not in coupled)
            correction = tuple(i for i in active if components[i] in coupled)
        values = tuple(coefficients[i] for i in internal)
        # For an identity correction the two equal factors combine exactly.
        inner_dt = dt / 2. if correction else dt
        cores = self._advance_internal(cores, internal, values, inner_dt, support)
        if correction:
            if support is not None:
                support.close(self._graph.labels(correction))
            cores = self._advance_profile(cores, correction, tuple(coefficients[i] for i in correction), dt)
            cores = self._advance_internal(cores, internal, values, inner_dt, support)
        return cores

    def step(self, cores, dt, midpoint, support=None, *, slots=None, pending_kinetic=0., defer_kinetic=False):
        """Split step, with the retained norm and any reusable column weights."""
        # Packed columns only occur in an analytically field-free span.
        active = profiles = coefficients = ()
        if slots is None:
            envelopes = tuple(env_at(f.get('waveform'), midpoint) for f in self.fields)
            coefficients = tuple(envelopes[term.wave]**term.power for term in self.terms)
            active = tuple(i for i, coefficient in enumerate(coefficients) if coefficient != 0.)
            if self._profile_axes:
                profiles = tuple(i for i in active if i in self._profile_axes)
        axis = tn.paired_axis(cores)
        free_pair = not active and axis is not None
        if free_pair and self.absorber is None and not pending_kinetic and not defer_kinetic:
            return self.free_step(cores, dt, None, slots, midpoint=midpoint), None, None
        position_axes = ()
        if profiles:
            position_axes = (tuple(range(3)) if self.absorber is not None else
                             tuple(sorted({a for i in profiles for a in self._profile_axes[i]})))
        half = dt / 2.
        first_kick = half + pending_kinetic
        first_midpoint = midpoint - first_kick / 2.
        if free_pair and defer_kinetic:
            columns = support.sparse_indices(cores[3]) if support is not None else None
            cores = self._free_pair(cores, axis, first_kick, dt, first_midpoint, slots, columns)
        else:
            cores = self._kick(cores, first_kick, first_midpoint, support, slots=slots)
        if position_axes:
            cores = tn.fft(cores, inverse=True, axes=position_axes)
        if not free_pair:
            cores = self._advance_local(cores, active, profiles, coefficients, dt, support)
        retained = populations = columns = None
        if self.absorber is not None:
            if not position_axes:
                # The internal factor commutes with the spatial FFT.
                # Gather after it has expanded support, and run both FFTs
                # on occupied columns when the core is large enough to
                # amortize gathering and scattering.
                if support is not None and cores[3].nbytes >= 32 * 1024**2:
                    columns = support.sparse_indices(cores[3], fraction=.5)
                if columns is not None:
                    shape = cores[3].shape
                    cores = [*cores[:3], cores[3].index_select(2, columns)]
                cores = tn.fft(cores, inverse=True)
                position_axes = tuple(range(3))
            before = tn.norm2(cores)
            if self._absorber_cache is None or self._absorber_cache[0] != dt:
                self._absorber_cache = dt, tuple(torch.exp(-dt * rate)[None] for rate in self.absorber)
            cores = tn.multiply_spatial(cores, self._absorber_cache[1])
            if axis is not None:
                # The remaining FFT and kinetic phases are unitary per
                # column. The jump test can reuse these weights.
                populations = tn.marginal(cores, 3)
            after = tn.norm2(cores) if populations is None else populations.sum(1)
            retained = after / torch.where(before > 0., before, 1.)
            retained = torch.where(before > 0., retained.clamp(0., 1.), 1.)
        if position_axes:
            cores = tn.fft(cores, axes=position_axes)
        if columns is not None:
            cores[3] = cores[3].new_zeros(shape).index_copy_(2, columns, cores[3])
            populations = populations.new_zeros((shape[0], shape[2])).index_copy_(1, columns, populations)
        if defer_kinetic:
            return cores, retained, populations
        if free_pair:
            # The internal diagonal commutes with the absorber and all
            # Fourier maps, so apply it in the last half kick.
            columns = support.sparse_indices(cores[3]) if support is not None else None
            cores = self._free_pair(cores, axis, half, dt, midpoint + half / 2., slots, columns)
        else:
            cores = self._kick(cores, half, midpoint + half / 2., support, slots=slots)
        return cores, retained, populations
