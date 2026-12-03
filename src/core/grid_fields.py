"""网格引擎的场组装与初态构造（从旧引擎抽出的共享件）。

`grid2`（生产引擎）与 `archive/evolve_grid_legacy.py`（历史归档）都从这里取，
所以**归档文件成为叶子**：没有任何生产代码需要导入它。
"""
from functools import lru_cache

import numpy as np
import scipy.sparse as sp
from scipy import fft as sfft
from scipy.constants import c

from src.core.evolve_util import CONV, as_vector, resolve_state_idx
from src.core.grid_atom import photon_occupation
from src.core.grid_geometry import (absorber_layer, field_profile, grid_from_spec,
                                    spatial_geometry, wave_k)
from src.core.field_build import coupling_matrix, env_span, group_by_freq
from src.core.sambe import lift_carrier, photon_geometry, photon_raising, resolve_photon_orders


from src.core.grid_bound import bound_modes

ENV_FLOOR = 1e-8


def carrier_orders(order, fields, selected):
    """Project per-carrier orders onto the selected fields of an interval or trap."""
    if order is None or np.isscalar(order):
        return order
    if not isinstance(order, dict):
        carriers = _carriers(fields)
        if len(order) != len(carriers):
            raise ValueError('external.M 列表长度须与载频数一致')
        order = dict(zip(carriers, order))
    carriers = _carriers(selected)
    return [order[frequency] for frequency in carriers] if all(f in order for f in carriers) else None


def _carriers(fields):
    return list(dict.fromkeys(float(field['omega_L_mhz']) for field in fields
                              if field.get('kind') != 'direct'))


def active_fields(fields, start, end):
    """Omit a field only if its analytic envelope is zero on the whole interval."""
    lo, hi = np.nextafter(start, end), np.nextafter(end, start)
    return [field for field in fields
            if env_span(field.get('waveform'), lo, hi, fallback=False) != (0., 0.)]


def _assemble_grid_fields(fields, energies, ext, g, *, compact=False, psi0=None,
                          structured=False):
    fields = list(fields)
    groups = group_by_freq(field for field in fields if field.get('kind') != 'direct')
    order = resolve_photon_orders(energies, groups, ext.get('M'), initial=psi0,
                                  duration=ext.get('t_max_ns'))
    geo = photon_geometry(energies, groups, order)
    n = len(energies)
    block_shift = np.zeros((geo['P'], 3))
    ops = []
    for gi, group in enumerate(groups):
        representative = group['fields'][0]
        direction, _, _ = spatial_geometry(representative.get('space'))
        reference_k = wave_k(representative) * direction
        blocks = geo['nvecs'][gi]
        block_shift += (blocks - order[gi])[:, None] * reference_k
        raising = photon_raising(geo, gi)
        for field, matrix in zip(group['fields'], group['As']):
            plus = lift_carrier(raising, matrix)
            if not compact:
                plus = plus.toarray()
            profile = field_profile(field, g, reference_k=reference_k, structured=structured)
            if np.isscalar(profile):
                plus = plus * profile
                profile = None
            if compact:
                plus.eliminate_zeros()
            ops.append((field, plus.astype(complex), profile))
    if any(field.get('kind') == 'direct' for field in fields):
        identity = sp.eye(geo['P'], format='csr')
        for field in fields:
            if field.get('kind') == 'direct':
                plus = lift_carrier(identity, coupling_matrix(field))
                ops.append((field, plus if compact else plus.toarray(), None))
    return geo, np.repeat(block_shift, n, axis=0), ops

def _recoil_direction(q, rng):
    """Dipole radiation angular distribution around the atomic z axis."""
    while True:
        u = rng.uniform(-1.0, 1.0)
        density = 1.0 - u * u if q == 0 else 0.5 * (1.0 + u * u)
        if rng.random() < density:
            break
    phi = rng.uniform(0.0, 2.0 * np.pi)
    sin_theta = np.sqrt(1.0 - u * u)
    return np.array([sin_theta * np.cos(phi), sin_theta * np.sin(phi), u])


def jump_factors(gamma_mhz, sources, branches, dt_ns):
    """Channel probabilities and no-jump amplitudes for a frozen rate step."""
    import torch

    rate_dt = (1e-3 * dt_ns) * gamma_mhz
    probability = -torch.expm1(-rate_dt[sources]) * branches
    return probability, torch.exp(-0.5 * rate_dt)


def _decay_channels(decays, states, temperature, *, spontaneous_rates=None, phases=None):
    if not np.isfinite(temperature) or temperature < 0.:
        raise ValueError('bbr_temperature_K 须为有限非负数')

    def magnetic_projection(state):
        if state.get('mI') is not None:
            return float(state['mj']) + float(state['mI'])
        return float(state.get('m', 0.0))

    gamma = np.zeros(len(states))
    channels = []

    def append(channel, spontaneous=0., phase=None):
        channels.append(channel)
        if spontaneous_rates is not None:
            spontaneous_rates.append(spontaneous)
        if phases is not None:
            phases.append(phase)

    for d in decays:
        phase = None
        if isinstance(d, dict):
            source, target, rate = d['from'], d.get('to'), float(d['gamma_mhz'])
            q = d.get('q')
            phase = d.get('phase')
        elif hasattr(d, 'i'):
            source, target, rate = int(d.i), d.to, float(d.gamma)
            q = None
        else:
            source, target, rate = int(d[0]), d[2], float(d[1])
            q = None
        if not np.isfinite(rate) or rate < 0:
            raise ValueError('grid 衰变速率须为有限非负数')
        if not rate:
            continue
        source = resolve_state_idx(states, source)
        target = resolve_state_idx(states, target)
        if source is None:
            raise ValueError('衰变源态须在当前基组中')
        if target is None or target == source:
            gamma[source] += rate
            append((source, target, rate, 0, 0.0))
            continue
        signed_frequency = float(states[source]['E_mhz']) - float(states[target]['E_mhz'])
        frequency = abs(signed_frequency)
        if q is None:
            q = round(magnetic_projection(states[target]) - magnetic_projection(states[source]))
        if q not in (-1, 0, 1):
            raise ValueError('grid 电偶极衰变的 q 须为 -1、0 或 1')
        nb = photon_occupation(signed_frequency, temperature)
        recoil = 2.0 * np.pi * frequency / c
        emission = rate * (1.0 + nb)
        gamma[source] += emission
        append((source, target, emission, q, -np.sign(signed_frequency) * recoil),
               rate if signed_frequency > 0 else 0., phase)
        if nb:
            absorption = rate * nb
            gamma[target] += absorption
            append((target, source, absorption, -q, recoil),
                   phase=None if phase is None else np.conj(phase))
    return gamma, channels


class DecayOperators:
    """Sparse jump operators with complex amplitudes in the retained basis."""

    def __init__(self, decays, states, temperature):
        phases = []
        self.gamma, self.channels = _decay_channels(decays, states, temperature, phases=phases)
        n = len(states)
        self.sources = np.array([ch[0] for ch in self.channels], dtype=int)
        self.targets = np.array([n if ch[1] is None else ch[1] for ch in self.channels], dtype=int)
        self.phases = np.array([1. if p is None else p for p in phases], dtype=complex)
        magnitudes = np.abs(self.phases)
        if not np.all(np.isfinite(magnitudes) & (magnitudes > 0.)):
            raise ValueError('辐射跃迁相位须为有限非零复数')
        self.phases /= magnitudes
        self.line_rates = np.array([ch[2] for ch in self.channels])
        self.amplitudes = self.phases * np.sqrt(self.line_rates)
        groups, by_polarization = [], {}
        energies = np.array([float(state['E_mhz']) for state in states])
        # Secular E1 model. Coalesce equal Bohr frequencies within the roundoff
        # of the tabulated energies. Custom rates specify independent jumps.
        tolerance = 4. * np.spacing(np.max(np.abs(energies), initial=0.))
        for i, ((source, target, _, q, _), phase) in enumerate(zip(self.channels, phases)):
            if phase is None:
                groups.append([i])
            else:
                frequency = energies[source] - energies[target]
                by_polarization.setdefault(q, []).append((frequency, i))
        for lines in by_polarization.values():
            start = None
            for frequency, i in sorted(lines):
                if start is None or frequency - start > tolerance or start * frequency < 0.:
                    groups.append([])
                    start = frequency
                groups[-1].append(i)
        self.groups = [np.array(group, dtype=int) for group in sorted(groups, key=min)]
        self.group_id = np.empty(len(self.channels), dtype=int)
        self.coupled = False
        for index, group in enumerate(self.groups):
            self.group_id[group] = index
            self.coupled |= np.unique(self.targets[group]).size < group.size

    def matrix(self, group, n_out):
        matrix = np.zeros((n_out, self.gamma.size), complex)
        np.add.at(matrix, (self.targets[group], self.sources[group]), self.amplitudes[group])
        return matrix


class JumpSampler:
    """Shared frozen dissipative step for the dense grid and MPS trajectories."""

    def __init__(self, operators, device):
        import torch

        self.operators = operators
        self.sources = torch.as_tensor(operators.sources, device=device)
        self.gamma = torch.as_tensor(operators.gamma, device=device)
        self.fractions = self.gamma.new_tensor([ch[2] / operators.gamma[ch[0]]
                                                for ch in operators.channels])
        self.max_rate = float(operators.gamma.max(initial=0.))
        self._cached = None
        self._amplitudes = operators.amplitudes
        if operators.coupled:
            matrices = np.stack([operators.matrix(group, operators.gamma.size + 1)
                                 for group in operators.groups])
            gram = torch.as_tensor(matrices.conj().transpose(0, 2, 1) @ matrices, device=device)
            rates, self.axes = torch.linalg.eigh(gram.sum(dim=0))
            self.rates = rates.clamp_min(0.)
            self.max_rate = float(self.rates.max())
            self.gram = gram

    def factors(self, dt):
        import torch

        if self._cached is None or dt != self._cached[0]:
            if self.operators.coupled:
                step = 1e-3 * dt
                rates = self.rates
                positive = rates > 0.
                # K_j = L_j F, with F² G = I - exp(-dt G), G = sum L_j† L_j.
                ratio = -torch.expm1(-step * rates) / torch.where(positive, rates, 1.)
                pre_jump = (self.axes * torch.where(positive, ratio, step).sqrt()) @ self.axes.mH
                no_jump = (self.axes * torch.exp(-.5 * step * rates)) @ self.axes.mH
                factors = (pre_jump @ self.gram @ pre_jump, no_jump, pre_jump)
            else:
                rates, no_jump = jump_factors(self.gamma, self.sources, self.fractions, dt)
                self._amplitudes = self.operators.phases * rates.sqrt().cpu().numpy()
                factors = (rates, no_jump, None)
            self._cached = dt, factors
        return self._cached[1]

    def draw(self, probabilities, pops, alive, rngs, density=None, *, uniforms=None):
        import torch

        norm = pops.sum(dim=1)
        if density is None:
            weights = pops[:, self.sources] * probabilities
        else:
            weights = torch.einsum('cij,bji->bc', probabilities, density).real.clamp_min(0.)
        host = torch.cat((norm[:, None], weights), dim=1).cpu().numpy()
        norm_h, weights = host[:, 0], host[:, 1:]
        total = weights.sum(axis=1)
        events = []
        for row, rng in enumerate(rngs):
            if alive is not None and not alive[row]:
                continue
            draw = rng.random() if uniforms is None else uniforms[row]
            if draw * norm_h[row] < total[row]:
                index = int(rng.choice(weights.shape[1], p=weights[row] / total[row]))
                events.append((row, int(self.operators.group_id[index]) if density is None else index))
        return events, norm - norm.new_tensor(total) if density is not None else None

    def amplitudes(self, group):
        return self._amplitudes[self.operators.groups[group]]
