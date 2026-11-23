"""Compact Floquet modes and their equal-time laboratory projection."""
import numpy as np


class PackedModes:
    def __init__(self, columns, vectors):
        self.columns = columns
        self.vectors = vectors

    def __len__(self):
        return len(self.vectors)

    def component(self, column, weights=None):
        if weights is None:
            return self.vectors[..., column]
        return np.einsum('m,mxyz->xyz', weights, self.vectors[..., column])


class TrapBasis:
    """Reconstruct one physical channel at a time, including photon interference."""
    def __init__(self, groups, geometry, shift, grid, tv, n_states):
        self.groups = [group for group in groups if len(group)]
        self.shift = shift
        self.dv = grid['dv']
        self.shape = tuple(grid['n' + axis] for axis in 'xyz')
        self.axes = np.ix_(*(grid[axis] for axis in 'xyz'))
        self.interior = (slice(1, None),) * 3
        self.interior_axes = np.ix_(*(grid[axis][1:] for axis in 'xyz'))
        self.phase = np.exp(-1j * (geometry['nphase']
                                   - geometry['nphase'][geometry['p_center']]) * tv)
        self.by_state = {}
        offset = 0
        for group in self.groups:
            slots = slice(offset, offset + len(group))
            for col, index in enumerate(group.columns):
                photon, internal = divmod(index, n_states)
                self.by_state.setdefault(internal, []).append((group, slots, col, index, photon))
            offset += len(group)
        self.count = offset
        self.bands = {}
        self.orthogonal = np.empty((0, 0), complex)
        if not offset:
            return
        if all(hasattr(group, 'dressing') for group in self.groups):
            for internal, entries in self.by_state.items():
                for group, slots, col, index, photon in entries:
                    _, states = self.bands.setdefault(group, (slots, {}))
                    states.setdefault(internal, []).append((col, index, photon))
            gram = self._band_gram()
        else:
            gram = np.zeros((offset, offset), complex)
            for internal in self.by_state:
                rows = self._channel(internal).reshape(offset, -1)
                gram += rows @ rows.conj().T
        self.orthogonal = orthogonalizer(gram * self.dv)

    def __len__(self):
        return self.count

    def _phase(self, index, photon, axes):
        shift = self.shift[index]
        if not np.any(shift):
            return self.phase[photon]
        return self.phase[photon] * np.exp(1j * sum(axis * k for axis, k in zip(axes, shift)))

    def _band_channel(self, group, entries):
        return sum(group.dressing(col) * self._phase(index, photon, self.interior_axes)
                   for col, index, photon in entries)

    def _band_gram(self):
        gram = np.zeros((self.count, self.count), complex)
        groups = list(self.bands.items())
        for i, (a, (sa, states_a)) in enumerate(groups):
            for b, (sb, states_b) in groups[:i+1]:
                shared = states_a.keys() & states_b.keys()
                if not shared:
                    continue
                density = sum(self._band_channel(a, states_a[j])
                              * self._band_channel(b, states_b[j]).conj() for j in sorted(shared))
                left = (a.vectors * density).reshape(len(a), -1)
                gram[sa, sb] = left @ b.vectors.reshape(len(b), -1).conj().T
                if a is not b:
                    gram[sb, sa] = gram[sa, sb].conj().T
        return gram

    def _channel(self, internal, weights=None):
        shape = (self.count, *self.shape) if weights is None else self.shape
        wave = np.zeros(shape, complex)
        for group, slots, col, index, photon in self.by_state[internal]:
            local = None if weights is None else weights[slots]
            if local is not None and not np.any(local):
                continue
            component = group.component(col, local)
            factor = self._phase(index, photon, self.axes)
            if weights is None:
                wave[slots] += component * factor
            else:
                wave += component * factor
        return wave

    def sample(self, mode, dtype=complex):
        ids = np.array(sorted(self.by_state), dtype=int)
        weights = self.orthogonal[mode]
        if self.bands:
            result = np.zeros((*self.shape, len(ids)), dtype=dtype)
            slots = {internal: i for i, internal in enumerate(ids)}
            for group, (part, states) in self.bands.items():
                if np.any(weights[part]):
                    wave = np.einsum('m,mxyz->xyz', weights[part], group.vectors)
                    for internal, entries in states.items():
                        result[self.interior + (slots[internal],)] += (
                            wave * self._band_channel(group, entries))
            return ids, result
        result = np.empty((*self.shape, len(ids)), dtype=dtype)
        for i, internal in enumerate(ids):
            result[..., i] = self._channel(internal, weights)
        return ids, result

    def overlaps(self, amp, ids):
        coefficients = np.zeros(self.count, complex)
        if self.bands:
            slots = {internal: i for i, internal in enumerate(ids)}
            for group, (part, states) in self.bands.items():
                shared = states.keys() & slots.keys()
                if shared:
                    wave = sum(self._band_channel(group, states[i]).conj()
                               * amp[self.interior + (slots[i],)] for i in sorted(shared))
                    coefficients[part] = group.vectors.reshape(len(group), -1).conj() @ wave.ravel()
        else:
            for i, internal in enumerate(ids):
                if internal in self.by_state:
                    rows = self._channel(internal).reshape(self.count, -1)
                    coefficients += rows.conj() @ amp[..., i].ravel()
        return (self.orthogonal.conj() @ coefficients) * self.dv


def orthogonalizer(gram):
    norm_error = np.max(np.abs(gram - np.eye(len(gram))))
    if norm_error > 1e-3:
        raise ValueError('grid 同时刻束缚模正交误差 %.3g；请检查光子阶数与网格收敛'
                         % norm_error)
    values, vectors = np.linalg.eigh(gram)
    return (vectors / np.sqrt(values)) @ vectors.conj().T
