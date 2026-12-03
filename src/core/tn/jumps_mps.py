"""Radiative jumps on the same four-core state on either device."""
from bisect import bisect_left, bisect_right

import numpy as np
import torch

from src.core.grid_fields import JumpSampler, _recoil_direction

from . import tn


class Jumps:
    def __init__(self, model, operators, frame_compress):
        self.model = model
        self.frame_compress = frame_compress
        self.operators = operators
        self.sampler = JumpSampler(operators, model.device)
        self.targets = np.unique(operators.targets[operators.targets < model.columns.n])
        self.reconstructed_rows = 0

    def _laboratory(self, cores, time_ns, recoil=None, layout=None, columns=None):
        self.reconstructed_rows += cores[3].shape[0]
        return (layout or self.model.columns).laboratory(
            cores, time_ns, self.frame_compress, recoil=recoil, columns=columns)

    @staticmethod
    def _diagonal_decay(cores, factors, populations, columns=None):
        right = tn.scale_columns(cores[3], factors[:, None, :, None], columns)
        norm = (populations * factors.square()).sum(1)
        return tn.normalize([*cores[:3], right], norm)

    def _free_attenuation(self, elapsed, populations, layout):
        # A common scalar cancels from the conditioned state. Remove it to
        # keep the surviving amplitudes representable over long free intervals.
        rates = self.sampler.gamma[(layout or self.model.columns).levels]
        slowest = torch.where(populations > 0., rates, torch.inf).amin(dim=1)
        slowest = torch.where(slowest.isfinite(), slowest, 0.)
        relative = (rates - slowest[:, None]).clamp_min(0.)
        return torch.exp((-0.5e-3 * elapsed) * relative)

    def free_decay(self, cores, elapsed, populations, layout=None):
        """Condition on no jump while the diagonal rates commute with motion."""
        if not elapsed:
            return cores
        return self._diagonal_decay(cores, self._free_attenuation(elapsed, populations, layout), populations)

    def decay_weights(self, elapsed, populations, layout=None):
        """Unnormalized readout weights on a diagonal no-jump segment."""
        if not elapsed:
            return populations
        return populations * self._free_attenuation(elapsed, populations, layout).square()

    @staticmethod
    def _coherent_limits(pop, levels, n_levels):
        norm = np.sqrt(pop)
        summed = np.bincount(levels, weights=norm, minlength=n_levels)
        largest = np.zeros_like(summed)
        np.maximum.at(largest, levels, norm)
        # The lab map only rephases and translates each column unitarily.
        # The triangle inequalities bound the norm of each coherent sum.
        slack = 32. * np.finfo(float).eps * max(1, len(levels))
        upper = (summed * (1. + slack))**2
        lower = np.maximum(2. * largest * (1. - slack) - summed * (1. + slack), 0.)**2
        return upper, lower, slack

    @staticmethod
    def _constant_bound(upper, lower, rates, steps, slack):
        occupied = upper > 0.
        # A common attenuation cancels in the lab norm ratio. Relative to
        # the slowest occupied level each contribution is nonincreasing.
        relative = np.maximum(rates - rates[occupied].min(), 0.)
        denominator = np.dot(lower, np.exp(-steps * relative))
        probabilities = -np.expm1(-rates)
        bound = probabilities[occupied].max()
        if denominator > 0.:
            bound = min(bound, float(np.dot(upper, probabilities) / denominator))
        return min(1., bound + slack)

    @classmethod
    def _coherent_bound(cls, pop, levels, rates, steps):
        """Bound the conditional jump probability throughout a diagonal free span."""
        upper, lower, slack = cls._coherent_limits(pop, levels, len(rates))
        return cls._constant_bound(upper, lower, rates, steps, slack)

    @classmethod
    def _coherent_proposal(cls, pop, levels, rates, steps, clock):
        """Sample the first proposal under a decreasing bound on lattice hazard."""
        upper, lower, slack = cls._coherent_limits(pop, levels, len(rates))
        bound = cls._constant_bound(upper, lower, rates, steps, slack)
        if bound == 1.:
            return 1, 1.
        cap = -np.log1p(-bound)
        # Use the norm of the slowest surviving sector to bound the denominator.
        relative = np.maximum(rates - rates[upper > 0.].min(), 0.)
        anchor = lower[relative == 0.].sum()
        if not anchor or clock >= cap * steps:
            # The decreasing clock is bounded by the old constant clock.
            return (int(clock / cap) + 1, bound) if clock < cap * steps else (steps + 1, 0.)
        emitting = (rates > 0.) & (upper > 0.)
        strengths = (-np.expm1(-rates[emitting])) * upper[emitting] / anchor
        # For q <= bound, -log(1-q) <= q * cap / bound. The minimum of
        # this exponential sum and cap bounds the hazard at every step.
        strengths *= (cap / bound) * (1. + slack)
        relative = relative[emitting]

        def intensity(index):
            return float(np.dot(strengths, np.exp(-relative * index)))

        cut = bisect_left(range(steps), 0., key=lambda i: cap - intensity(i))
        prefix = cut * cap
        if clock < prefix:
            return int(clock / cap) + 1, bound
        strengths *= np.exp(-relative * cut)
        denominator = -np.expm1(-relative)

        def integrated(length):
            geometric = np.divide(-np.expm1(-relative * length), denominator,
                                  out=np.full_like(relative, length), where=denominator > 0.)
            return float(np.dot(strengths, geometric))

        tail = bisect_right(range(1, steps - cut + 1), clock - prefix, key=integrated)
        offset = cut + tail + 1
        if offset > steps:
            return steps + 1, 0.
        hazard = min(cap, float(np.dot(strengths, np.exp(-relative * tail))))
        return offset, -np.expm1(-hazard)

    def waiting_steps(self, populations, dt, steps, rngs, *, layout=None):
        """Draw the next proposal and its conditional uniform on the step lattice."""
        weights = populations.clamp_min(0.).cpu().numpy()
        waiting = np.full(len(weights), steps + 1, dtype=int)
        # A negative threshold marks an already accepted isometric event.
        thresholds = np.full(len(weights), -1.)
        level_rates = (1e-3 * dt) * self.operators.gamma
        levels = (layout or self.model.columns).level_ids
        rates = level_rates[levels]
        for row, (pop, rng) in enumerate(zip(weights, rngs)):
            occupied = pop > 0.
            if steps == 0 or not np.any(occupied & (rates > 0.)):
                continue
            if len(np.unique(levels[occupied])) < occupied.sum():
                offset, bound = self._coherent_proposal(pop, levels, level_rates, steps, rng.exponential())
                if offset <= steps:
                    waiting[row] = offset
                    thresholds[row] = bound * rng.random()
                continue
            cumulative = np.cumsum(pop)
            column = cumulative.searchsorted(rng.random() * cumulative[-1], side='right')
            rate = rates[min(column, len(rates) - 1)]
            clock = rng.exponential()
            if clock < rate * steps:
                waiting[row] = int(clock / rate) + 1
        return waiting, thresholds

    def proposal_steps(self, cores, dt, steps, rngs, layout=None):
        """Spectral clock for a span whose motion still needs lattice steps."""
        layout = layout or self.model.columns
        if not self.operators.coupled and tn.paired_axis(cores) is not None:
            # With diagonal propagation and absorption, exact column zeros
            # persist until an accepted jump. Bound each row on its support.
            occupied = cores[3].ne(0.).any(dim=(1, 3))
            rates = torch.where(occupied, self.sampler.gamma[layout.levels], 0.).amax(1).cpu().numpy()
        else:
            rates = np.full(len(rngs), self.sampler.max_rate)
        waiting = np.full(len(rngs), steps + 1, dtype=int)
        thresholds = np.zeros(len(rngs))
        for row, (rate, rng) in enumerate(zip(rates, rngs)):
            if rate > 0. and steps:
                hazard = (1e-3 * dt) * rate
                bound = min(1., -np.expm1(-hazard) + 32. * np.finfo(float).eps)
                hazard = -np.log1p(-bound) if bound < 1. else np.inf
                clock = rng.exponential()
                if clock < hazard * steps:
                    waiting[row] = int(clock / hazard) + 1
                    thresholds[row] = bound * rng.random()
        return waiting, thresholds

    def _possible_proposals(self, populations, candidates, uniforms, dt, layout):
        # Plane-wave rephasing is unitary on each column. The same triangle
        # bound used for a dark interval also rules out individual draws.
        rows = torch.as_tensor(candidates, device=populations.device)
        weights = populations.index_select(0, rows).clamp_min(0.).cpu().numpy()
        rates = (1e-3 * dt) * self.operators.gamma
        radiating = rates[layout.level_ids] > 0.
        return np.asarray([np.any(pop[radiating] > 0.) and
                           uniform < self._coherent_bound(pop, layout.level_ids, rates, 0)
                           for pop, uniform in zip(weights, uniforms)], dtype=bool)

    def step(self, cores, dt, time_ns, live, rngs, populations, *, scheduled=None,
             recoil=None, layout=None, support=None):
        """Sample on candidate rows and apply the full jump only on acceptance."""
        layout = layout or self.model.columns
        probabilities, no_jump, pre_jump = self.sampler.factors(dt)
        columns = support.sparse_indices(cores[3]) if support is not None else None
        if self.operators.coupled:
            blocks = cores[3][..., 0].reshape(*cores[3].shape[:2], -1, layout.n)
            right = (blocks @ no_jump.T).reshape_as(cores[3])
            conditioned = [*cores[:3], right]
            conditioned = tn.normalize(conditioned, tn.norm2(conditioned))
        else:
            conditioned = self._diagonal_decay(cores, no_jump[layout.levels][None], populations, columns)

        if scheduled is not None and not len(scheduled[0]):
            return conditioned, None, 0
        if scheduled is None:
            # The largest eigenvalue of I - exp(-dt G) bounds the total
            # jump probability for any laboratory state. Reuse the same
            # uniform variate in the full test, with slack for roundoff.
            bound = -np.expm1(-1e-3 * dt * self.sampler.max_rate) + 32 * np.finfo(float).eps
            uniforms = np.fromiter((rng.random() for rng in rngs), float, len(rngs))
            candidates = np.flatnonzero(uniforms < bound)
            uniforms = uniforms[candidates]
            known = None
        else:
            candidates, thresholds = scheduled
            known = thresholds < 0.
            uniforms = np.maximum(thresholds, 0.)
        if (len(candidates) and tn.paired_axis(cores) is not None and not self.operators.coupled
                and not layout.distinct_levels and (known is None or not known.all())):
            if known is None:
                possible = self._possible_proposals(populations, candidates, uniforms, dt, layout)
            else:
                unknown = ~known
                possible = known.copy()
                possible[unknown] = self._possible_proposals(populations, candidates[unknown], uniforms[unknown],
                                                             dt, layout)
                known = known[possible]
            candidates, uniforms = candidates[possible], uniforms[possible]
        if not len(candidates):
            return conditioned, None, 0

        rows = torch.as_tensor(candidates, device=self.model.device)
        selected = tn.take_rows(cores, rows)
        alive = live.index_select(0, rows)
        candidate_rngs = [rngs[row] for row in candidates]
        lab = density = None
        if not self.operators.coupled and (layout.distinct_levels or (known is not None and known.all())):
            # The lab map is an isometry on this support. Per-level weights
            # are just column weights, irrespective of recoil and photon phase.
            pops = layout.level_weights(populations.index_select(0, rows).clamp_min(0.))
        else:
            if len(layout.groups) != 1:
                selected_recoil = None if recoil is None else recoil.index_select(0, rows)
                lab = self._laboratory(selected, time_ns, selected_recoil, layout, columns)
            incoming = selected if lab is None else lab
            if self.operators.coupled:
                density = tn.internal_density(incoming)
                pops = density.diagonal(dim1=1, dim2=2).real
                density = torch.where(alive[:, None, None], density, 0.)
            else:
                pops = tn.marginal(incoming, 3)
        pops = torch.where(alive[:, None], pops.clamp_min(0.), 0.)
        events, _ = self.sampler.draw(probabilities, pops, None, candidate_rngs,
                                      density, uniforms=uniforms)
        if known is not None and sum(known[row] for row, _ in events) != known.sum():
            raise RuntimeError('tn 辐射事件的等待时间和跳跃权重不一致')
        candidate_recoil = None if recoil is None else recoil.index_select(0, rows)
        result = self._apply(conditioned, selected, lab, time_ns, candidates, candidate_rngs,
                             live, events, pre_jump, layout, candidate_recoil, columns, support)
        if candidate_recoil is not None and events:
            # Only actual jumps reset the momentum gauge. Rejected
            # proposals leave the occupied recoil columns in place.
            accepted = torch.as_tensor([candidates[row] for row, _ in events], device=rows.device)
            recoil.index_fill_(0, accepted, 0.)
        return result

    def _apply(self, cores, selected, lab, time_ns, candidates, rngs, live, events, pre_jump,
               layout, free_recoil, columns, support):
        lost = None
        retained, recoil = [], []
        component_rows, sources, targets, coefficients = [], [], [], []
        for row, group in events:
            links = self.operators.groups[group]
            _, target, _, q, k = self.operators.channels[links[0]]
            if target is None:
                if lost is None:
                    lost = torch.zeros_like(live)
                lost[int(candidates[row])] = True
            else:
                component_rows.extend([len(retained)] * len(links))
                sources.extend(self.operators.sources[links])
                targets.extend(layout.center[self.operators.targets[links]])
                coefficients.extend(self.sampler.amplitudes(group))
                retained.append(row)
                recoil.append(k * _recoil_direction(q, rngs[row]) if k else np.zeros(3))

        if retained:
            if support is not None:
                support.extend(targets)
            device = self.model.device
            rows = torch.as_tensor(retained, device=device)
            if lab is None:
                shift = None if free_recoil is None else free_recoil.index_select(0, rows)
                lab = self._laboratory(tn.take_rows(selected, rows), time_ns, shift, layout, columns)
            else:
                lab = tn.take_rows(lab, rows)
            source = torch.as_tensor(sources, device=device)
            target = torch.as_tensor(targets, device=device)
            component = torch.as_tensor(component_rows, device=device)
            vectors = torch.as_tensor(np.asarray(recoil), device=device)
            # Recoil and the common gravity gauge are commuting position phases.
            kick = (torch.exp(1j * vectors[:, axis, None] * x)
                    for axis, x in enumerate(self.model.coordinates))
            lab = tn.multiply_spatial(lab, kick)
            selected = lab[3][..., 0]
            if self.operators.coupled:
                selected = selected @ pre_jump.T
            bond = selected.shape[1]
            amplitudes = selected[component, :, source] * selected.new_tensor(coefficients)[:, None]
            width = len(layout.ids)
            internal = selected.new_zeros((len(retained) * width, bond))
            internal.index_add_(0, component * width + target, amplitudes)
            jump = tn.fft([*lab[:3], internal.reshape(len(retained), width, bond).transpose(1, 2)[..., None]])
            rows = torch.as_tensor(candidates[retained], device=device)
            cores = tn.replace_rows(cores, rows, tn.normalize(jump, tn.norm2(jump)))
        if lost is not None:
            cores = tn.scale(cores, (~lost).to(tn.REAL))
        return cores, lost, len(events)
