"""Photon-resolved factors of the equal-time bound projector."""
from dataclasses import dataclass
import json

import numpy as np
import torch

from src.core.grid_bound_modes import PackedModes, orthogonalizer
from src.core.run_model import _json_number

from . import tn


@dataclass(frozen=True)
class _Part:
    mode: int
    frequency: float
    states: np.ndarray
    cores: tuple

    def restrict(self, positions):
        columns = torch.as_tensor(positions, device=self.cores[-1].device)
        return (*self.cores[:3], self.cores[3].index_select(1, columns))


class BoundBasis:
    """MPS factors grouped by the optical phase of each mode component."""

    def __init__(self, count, parts, gram):
        self.count = count
        self.parts = parts
        self.gram = gram
        self.indices = np.array([part.mode for part in parts], dtype=int)
        self.frequencies = np.array([part.frequency for part in parts])

    @property
    def nbytes(self):
        return self.gram.nbytes + sum(part.states.nbytes + sum(core.nbytes for core in part.cores)
                                      for part in self.parts)

    @classmethod
    def build(cls, groups, geometry, shifts, grid, _time_ns, n_states, *, device, check_cancel):
        parts, count = [], 0
        frequencies = geometry['nphase'] - geometry['nphase'][geometry['p_center']]
        scale = np.sqrt(grid['dv'])
        for group in groups:
            if not len(group):
                continue
            photons, states = np.divmod(group.columns, n_states)
            for photon in np.unique(photons):
                slots = np.flatnonzero(photons == photon)
                recoil = shifts[group.columns[slots[0]]]
                factors = [torch.as_tensor(np.exp(1j * k * grid[axis]), device=device)[None, :, None]
                           if k else None for axis, k in zip('xyz', recoil)]
                dressing = None
                if not isinstance(group, PackedModes):
                    dressing = np.stack([group.dressing(int(slot)) for slot in slots], axis=-1)
                for i, wave in enumerate(group.vectors):
                    check_cancel()
                    if dressing is None:
                        mode = np.take(wave, slots, axis=-1)
                    else:
                        mode = np.pad(wave[..., None] * dressing, [(1, 0)] * 3 + [(0, 0)])
                    cores, _ = tn.tensor_train(torch.as_tensor(scale * mode, device=device,
                                                                dtype=tn.COMPLEX))
                    cores = tuple(core if factor is None else core * factor
                                  for core, factor in zip(cores[:3], factors)) + (cores[3],)
                    parts.append(_Part(count + i, frequencies[photon], states[slots], cores))
            count += len(group)
        gram = torch.zeros((len(parts), len(parts)), dtype=tn.COMPLEX, device=device)
        for i, a in enumerate(parts):
            check_cancel()
            for j, b in enumerate(parts[:i + 1]):
                shared, left, right = np.intersect1d(a.states, b.states, return_indices=True)
                if len(shared):
                    overlap = tn.overlap([core[None] for core in a.restrict(left)], b.restrict(right))[0]
                    gram[i, j] = overlap
                    gram[j, i] = overlap.conj()
        return cls(count, parts, gram.cpu().numpy())

    def at_time(self, time_ns, device):
        phases = np.exp(-1j * self.frequencies * time_ns)
        gram = np.zeros((self.count, self.count), complex)
        np.add.at(gram, (self.indices[:, None], self.indices),
                  self.gram * phases[:, None] * phases.conj())
        rotation = orthogonalizer(gram) if self.count else gram
        return phases.conj(), torch.as_tensor(rotation.conj().T.copy(), device=device)

    def expectation(self, laboratory, phases, rotation):
        amplitudes = laboratory[3].new_zeros((len(laboratory[3]), self.count))
        selected = {}
        for part, phase in zip(self.parts, phases):
            key = tuple(part.states)
            if key not in selected:
                columns = torch.as_tensor(part.states, device=rotation.device)
                selected[key] = [*laboratory[:3], laboratory[3].index_select(2, columns)]
            amplitudes[:, part.mode] += phase * tn.overlap(selected[key], part.cores)
        return (amplitudes @ rotation).abs().square().sum(1)

    def serialize(self, energies, reports):
        data = dict(energies=energies, indices=self.indices, frequencies=self.frequencies,
                    gram=self.gram, reports=np.asarray(json.dumps(reports, default=_json_number)))
        for i, part in enumerate(self.parts):
            data[f'states_{i}'] = part.states
            for j, core in enumerate(part.cores):
                data[f'core_{i}_{j}'] = core.cpu().numpy()
        return data

    @classmethod
    def restore(cls, data, device):
        energies, gram, indices, frequencies = (data[key] for key in
                                                ('energies', 'gram', 'indices', 'frequencies'))
        if (energies.ndim != 1 or indices.ndim != 1 or frequencies.shape != indices.shape
                or gram.shape != (len(indices), len(indices))
                or np.any(indices < 0) or np.any(indices >= len(energies))):
            raise ValueError('invalid bound projector cache dimensions')
        reports = json.loads(data['reports'].item())
        if not isinstance(reports, list):
            raise ValueError('invalid bound projector cache report')
        parts = [_Part(int(mode), float(frequency), data[f'states_{i}'],
                       tuple(torch.as_tensor(data[f'core_{i}_{j}'], device=device) for j in range(4)))
                 for i, (mode, frequency) in enumerate(zip(indices, frequencies))]
        return energies, cls(len(energies), parts, gram), reports
