"""Radiative jumps on the same four-core state on either device."""
import numpy as np
import torch

from src.core.grid_fields import _recoil_direction

from . import tn


class Jumps:
    def __init__(self, model, gamma, channels, frame_compress):
        self.model = model
        self.channels = channels
        self.frame_compress = frame_compress
        self.gamma = torch.as_tensor(gamma * 1e-3, dtype=tn.REAL, device=model.device)
        self.sources = torch.as_tensor([c[0] for c in channels], dtype=torch.long,
                                       device=model.device)
        self.branches = torch.as_tensor([c[2] / gamma[c[0]] for c in channels],
                                        dtype=tn.REAL, device=model.device)
        self._step_factors = None

    def _factors(self, dt):
        if self._step_factors is None or dt != self._step_factors[0]:
            gamma = dt * self.gamma
            rates = -torch.expm1(-gamma[self.sources]) * self.branches
            no_jump = torch.exp(-0.5 * gamma[self.model.columns.levels])
            self._step_factors = dt, (rates, no_jump)
        return self._step_factors[1]

    def _choose(self, populations, probabilities, live, rngs):
        norm = populations.sum(1)
        weights = populations[:, self.sources] * probabilities
        weights = weights / torch.where(norm > 0., norm, 1.)[:, None]
        weights = torch.where(live[:, None], weights, 0.).cpu().numpy()
        events = []
        for row, (rng, rates) in enumerate(zip(rngs, weights)):
            total = rates.sum()
            if total > 0. and rng.random() < total:
                events.append((row, int(rng.choice(len(rates), p=rates / total))))
        return events

    def step(self, cores, dt, time_ns, live, rngs):
        """One sampled event per substep. Successful jumps restart in the central block."""
        layout = self.model.columns
        lab = layout.laboratory(cores, time_ns, self.frame_compress)
        rates, no_jump = self._factors(dt)
        events = self._choose(tn.marginal(lab, 3).clamp_min(0.), rates, live, rngs)
        lost = torch.zeros_like(live)
        retained, sources, targets, recoil = [], [], [], []
        for row, index in events:
            source, target, _, q, k = self.channels[index]
            if target is None:
                lost[row] = True
            else:
                retained.append(row)
                sources.append(source)
                targets.append(int(layout.center[target]))
                recoil.append(k * _recoil_direction(q, rngs[row]) if k else np.zeros(3))

        cores = [*cores[:3], cores[3] * no_jump[None, None, :, None]]
        cores = tn.normalize(cores, tn.norm2(cores))
        if retained:
            rows = torch.as_tensor(retained, device=self.model.device)
            source = torch.as_tensor(sources, device=self.model.device)
            target = torch.as_tensor(targets, device=self.model.device)
            vectors = torch.as_tensor(np.asarray(recoil), device=self.model.device)
            jump = []
            for axis, x in enumerate(self.model.coordinates):
                wave = lab[axis].index_select(0, rows)
                kick = torch.exp(1j * vectors[:, axis, None] * x)
                jump.append(wave * kick[:, None, :, None])
            selected = lab[3].index_select(0, rows)
            bond = selected.shape[1]
            amplitudes = selected.gather(2, source[:, None, None, None].expand(-1, bond, 1, 1))
            internal = selected.new_zeros((len(retained), bond, len(layout.ids), 1))
            internal.scatter_(2, target[:, None, None, None].expand_as(amplitudes), amplitudes)
            jump = tn.fft([*jump, internal])
            cores = tn.replace_rows(cores, rows, tn.normalize(jump, tn.norm2(jump)))
        return tn.scale(cores, (~lost).to(tn.REAL)), lost, len(events)
