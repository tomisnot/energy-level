"""TN recapture as operator expectations on the equal-time laboratory MPS."""
from functools import lru_cache, partial

import numpy as np
import torch

from src.core.grid_fields import _assemble_grid_fields
from src.core.grid_phase_space import KB, TrapShiftTables, capture_field, thermal_acceptance

from . import tn
from .bound_basis import BoundBasis
from .bound_cache import BoundModeCache
from .config import BOUND_SOLVER_KEYS


def _spatial_mpo(values, device):
    table = torch.as_tensor(np.ascontiguousarray(values, dtype=float), device=device)
    factors, _ = tn.tensor_train(table)
    internal = torch.ones((1, 1, 1), dtype=tn.COMPLEX, device=device)
    return tuple(factor.to(tn.COMPLEX) for factor in factors) + (internal,)


def _population_support(populations, norm, live, coverage):
    """Keep the smallest set attaining the coverage for each live trajectory."""
    if coverage == 1.:
        return live[:, None] & (populations > 0.)
    weights, order = populations.sort(dim=1, descending=True, stable=True)
    before = torch.cat((weights.new_zeros((len(weights), 1)), weights.cumsum(1)[:, :-1]), dim=1)
    keep = (before < coverage * norm[:, None]) & (weights > 0.) & live[:, None]
    return torch.empty_like(keep).scatter_(1, order, keep)


class PhaseSpaceMPO:
    final_only = False
    energies = None
    mode_reports = ()

    def __init__(self, states, fields, model, spec, temperature, check_cancel):
        options = spec['phase_space']
        self.criterion = options.get('criterion', 'sharp')
        sharp = self.criterion == 'sharp'
        self.population_coverage = float(options.get('population_coverage', 0.999))
        if not sharp:
            temperature = float(options.get('temperature_K', temperature))
            if not np.isfinite(temperature) or temperature < 0.:
                raise ValueError('tn recapture.phase_space.acceptance 需要非负温度')
        trap = capture_field(states, fields, spec)
        geometry, _, ops = _assemble_grid_fields(
            [trap], model.energies, dict(M=spec.get('photon_order')), model.g, compact=True)
        targets = geometry['p_center'] * len(states) + np.arange(len(states))
        _, raising, profile = ops[0]
        shape, device = model.shape, model.device
        profile = np.abs(np.broadcast_to(profile, shape))
        tables = TrapShiftTables(geometry['diag'], raising, targets, options.get('potential_samples', 96))
        self.coeff = model.coeff
        self.k = model.k
        self.check_cancel = check_cancel
        self.labels = [s.get('label', str(i)) for i, s in enumerate(states)]
        self.focus_depths = focus_depths = {}
        self._report = dict(
            stage='recapture', kind='phase_space', criterion=self.criterion, representation='mpo',
            field=trap.get('label'), photon_order=int(geometry['Ms'][0]),
            population_coverage=self.population_coverage, n_basis_states=len(states))
        axis = model.paired_axis
        self.paired_axis = axis
        self.spectators = tuple(i for i in range(3) if i != axis)
        if sharp:
            self._report['momentum_statistic'] = 'squared_trajectory_mean'
        else:
            self._report.update(temperature_K=temperature,
                                sigma_v_m_per_s=float(np.sqrt(KB * temperature / model.g['mass_kg'])))

        # A response is materialized only after a trajectory needs that level.
        # Bound the cached grid data independently of the number of levels.
        grid_bytes = int(np.prod(shape)) * np.dtype(float).itemsize
        response_bytes = grid_bytes if axis is not None else (2 if sharp else 4) * grid_bytes
        cache_size = max(1, min(len(states), (512 * 1024**2) // response_bytes))

        @lru_cache(maxsize=cache_size)
        def response(state):
            focus, depth = tables.depth(state, profile)
            focus_depths[state] = focus
            if depth is None:
                return None
            if not sharp:
                depth = thermal_acceptance(depth, temperature)
            if axis is not None:
                return torch.as_tensor(np.moveaxis(depth, axis, -1).reshape(-1, shape[axis]),
                                       device=device)
            if sharp:
                return depth, np.unique(depth)
            return _spatial_mpo(depth, device)

        self.response = response
        if axis is None and sharp:
            @lru_cache(maxsize=min(16, (128 * 1024**2) // (4 * grid_bytes)))
            def mask(state, index):
                depth, cutoffs = response(state)
                return _spatial_mpo(depth > cutoffs[index - 1], device)

            self.mask = mask

    @property
    def report(self):
        evaluated = sorted(self.focus_depths)
        return dict(self._report, states=[self.labels[i] for i in evaluated],
                    depth_mhz=[self.focus_depths[i] for i in evaluated],
                    n_states_evaluated=len(evaluated))

    @staticmethod
    def _paired_expectation(xy, density, response, kinetic):
        # Use the diagonal MPO with coordinate-selector bonds. Contracting
        # the two rank-one transverse factors eliminates those bonds before
        # the paired coordinate/state contraction, so each threshold can be used directly.
        if kinetic is None:
            return ((xy @ response) * density).sum(1)
        chunk = max(1, 8_000_000 // xy.numel())
        total = kinetic.new_zeros(len(kinetic))
        for table, weights in zip(response.split(chunk, dim=1), density.split(chunk, dim=1)):
            mask = (table[None] > kinetic[:, None, None]).to(xy.dtype)
            accepted = torch.bmm(xy[:, None], mask)[:, 0]
            total += (accepted * weights).sum(1)
        return total

    def _kinetic(self, laboratory, norm, momentum_offset=None):
        momentum = tn.fft(laboratory)
        safe_norm = torch.where(norm > 0., norm, 1.)
        offset = (0., 0., 0.) if momentum_offset is None else momentum_offset
        return self.coeff * sum(
            ((tn.marginal(momentum, axis) * k).sum(1) / safe_norm + float(shift)).square()
            for axis, (k, shift) in enumerate(zip(self.k, offset)))

    def _generic_expectation(self, laboratory, rows, state, response, kinetic):
        selected = tn.take_rows([*laboratory[:3], laboratory[3][:, :, state:state + 1]], rows)
        if kinetic is None:
            return tn.diagonal_expectation(selected, response)
        # Every energy between two adjacent grid depths yields the identical
        # strict mask. In particular, equality takes the higher cutoff index.
        _, cutoffs = response
        keys = cutoffs.searchsorted(kinetic.cpu().numpy(), side='right')
        total = kinetic.new_zeros(len(kinetic))
        for key in np.unique(keys):
            if key == len(cutoffs):
                continue
            self.check_cancel()
            rows = torch.as_tensor(np.flatnonzero(keys == key), device=kinetic.device)
            cores = tn.take_rows(selected, rows)
            values = (tn.norm2(cores) if key == 0 else
                      tn.diagonal_expectation(cores, self.mask(state, int(key))))
            total.index_copy_(0, rows, values)
        return total

    def estimate(self, laboratory, populations, norm, live, *, momentum_offset=None):
        keep = _population_support(populations, norm, live, self.population_coverage)
        omitted = populations.masked_fill(keep, 0.).sum(1) * live
        kept = keep.cpu().numpy()
        states = np.flatnonzero(kept.any(0))
        total = torch.zeros_like(norm)
        if not len(states):
            return total, omitted
        # Momentum uses the full trajectory so deleting a level changes only
        # that level's probability contribution.
        kinetic = self._kinetic(laboratory, norm, momentum_offset) if self.criterion == 'sharp' else None
        axis = self.paired_axis
        if axis is not None:
            weights = tn.paired_weights(laboratory)
            x, y = (weights[i] for i in self.spectators)
            xy = (x[:, :, None] * y[:, None, :]).flatten(1)
        for state in states:
            self.check_cancel()
            response = self.response(int(state))
            if response is None:
                continue
            rows = torch.as_tensor(np.flatnonzero(kept[:, state]), device=norm.device)
            energy = None if kinetic is None else kinetic.index_select(0, rows)
            if axis is not None:
                values = self._paired_expectation(xy.index_select(0, rows),
                                                  weights[axis][:, :, state].index_select(0, rows),
                                                  response, energy)
            else:
                values = self._generic_expectation(laboratory, rows, int(state), response, energy)
            total.index_add_(0, rows, values.clamp_min(0.).minimum(populations[rows, state]))
        return total, omitted


class BoundMPO:
    criterion = 'bound_modes'
    final_only = True

    def __init__(self, states, fields, model, spec, time_ns, initial, check_cancel):
        from src.core.grid_modes import _trap_modes

        trap = capture_field(states, fields, spec)
        bound = spec['bound_modes']
        options = {key: bound[key] for key in BOUND_SOLVER_KEYS & bound.keys()}
        options.update(M=spec.get('photon_order'), subspace='exact',
                       projector_backend=options.pop('spectral_backend', None))
        cache = BoundModeCache(trap, model.energies, model.g, options, bound,
                              [state['label'] for state in states], initial)
        stored = cache.load()
        if stored is not None:
            try:
                self.energies, self.basis, self.mode_reports = BoundBasis.restore(stored, model.device)
                cache.hits += 1
            except (KeyError, TypeError, ValueError):
                stored = None
        if stored is None:
            self.mode_reports = []
            self.energies, self.basis = _trap_modes(
                dict(bound, field=trap['label']), states, [trap], options, model.g, time_ns,
                initial, check_cancel, {}, self.mode_reports, 'recapture',
                basis_factory=partial(BoundBasis.build, device=model.device,
                                      check_cancel=check_cancel), scalar_ritz=True)
        self.phases, self.rotation = self.basis.at_time(time_ns, model.device)
        if stored is None:
            cache.save(self.basis, self.energies, self.mode_reports)
        self.report = dict(stage='recapture', kind=self.criterion, representation='mpo',
                           field=trap['label'], n_modes=self.basis.count,
                           mode_cache_hits=cache.hits, mode_cache_saved=cache.saved)
        self.coordinates = model.coordinates

    def estimate(self, laboratory, _populations, norm, _live, *, momentum_offset=None):
        if momentum_offset is not None:
            factors = (torch.exp((1j * float(shift)) * axis)[None]
                       for axis, shift in zip(self.coordinates, momentum_offset))
            laboratory = tn.multiply_spatial(laboratory, factors)
        # The projector is a sum of outer products. Keeping these products
        # factorized avoids squaring the mode bond dimensions.
        return self.basis.expectation(laboratory, self.phases, self.rotation), None


def build_recapture(states, fields, model, spec, temperature, time_ns,
                    initial, check_cancel):
    if spec.get('phase_space') is not None:
        return PhaseSpaceMPO(states, fields, model, spec, temperature, check_cancel)
    if 'probability_tolerance' in spec['bound_modes']:
        from .bound_spectrum import BoundSpectralReadout

        return BoundSpectralReadout(states, capture_field(states, fields, spec), model,
                                    spec, time_ns, initial, check_cancel)
    return BoundMPO(states, fields, model, spec, time_ns, initial, check_cancel)
