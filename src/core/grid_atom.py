# -*- coding: utf-8 -*-
"""Atomic dipole and radiative channels used by the single-atom spatial grid."""
import numpy as np
from scipy.constants import c, epsilon_0, h, hbar, k

from . import static_atom as atom


def resolve_nuclear_spin(cache, states, field_b):
    """Resolve the nuclear projections of levels without ARC hyperfine data."""
    result = []
    mapping = []
    for state in states:
        first = len(result)
        if state['kind'] != 'mJ' or cache.I == 0:
            result.append(state)
        else:
            for mi in np.arange(-cache.I, cache.I + 1, 1.0):
                energy = state['E_mhz'] + atom.MU_B_MHZ_PER_G * field_b * cache.gI * mi
                result.append(dict(state, mI=float(mi), E_mhz=energy,
                                   parent_label=state['label'],
                                   label='%s, m_I=%+.1f' % (state['label'], mi)))
        mapping.append(tuple(range(first, len(result))))
    return result, mapping


def _uncoupled(s):
    if s['kind'] == 'F':
        return [(mj, s['mF'] - mj, amp) for mj, amp in s['amps'].items()]
    return [(s['mj'], s.get('mI', 0.0), 1.0)]


def dipole_q(cache, lower, upper):
    """Three spherical elements <upper|d_q|lower>, conserving nuclear spin."""
    if abs(lower['l'] - upper['l']) != 1 or abs(lower['j'] - upper['j']) > 1.0:
        return np.zeros(3, complex)
    initial = _uncoupled(lower)
    final = _uncoupled(upper)
    a = (lower['n'], lower['l'], lower['j'])
    b = (upper['n'], upper['l'], upper['j'])
    result = np.zeros(3, complex)
    for mj1, mi1, a1 in initial:
        for mj2, mi2, a2 in final:
            q = round(mj2 - mj1)
            if mi1 == mi2 and abs(q) <= 1 and a1 and a2:
                result[q + 1] += np.conj(a2) * a1 * cache.dme(*a, mj1, *b, mj2, q)
    return result


def _occupation(freq_hz, temperature):
    if temperature <= 0.0 or freq_hz <= 0.0:
        return 0.0
    exponent = h * freq_hz / (k * temperature)
    return 1.0 / np.expm1(exponent) if exponent < 700.0 else 0.0


def radiative_channels(cache, states, temperature=0.0, bbr_n_max=None):
    """Resolve E1 branching in the basis and account for omitted bound levels."""
    if not np.isfinite(temperature) or temperature < 0.0:
        raise ValueError('bbr_temperature_K 须为有限非负数')
    n_max = max(int(s['n']) for s in states)
    if temperature > 0.0:
        bbr_n_max = n_max + 10 if bbr_n_max is None else int(bbr_n_max)
        if bbr_n_max <= n_max:
            raise ValueError('bbr_n_max 须大于当前基组的最大主量子数')
    else:
        bbr_n_max = 0
    result = []
    electronic = [(int(s['n']), int(s['l']), float(s['j'])) for s in states]
    totals = {}
    for configuration in set(electronic):
        lifetime = cache.atom.getStateLifetime(
            *configuration, temperature=temperature if temperature > 0.1 else 0.0,
            includeLevelsUpTo=bbr_n_max)
        if not np.isfinite(lifetime) or lifetime <= 0.0:
            raise ValueError('ARC 寿命不可用：%r' % (configuration,))
        totals[configuration] = 1e-6 / lifetime
    accounted = np.zeros(len(states))
    emitted = {}
    fine_energy = {key: float(cache.E_mhz(*key)) for key in totals}
    coefficient = (2 * np.pi * 1e6) ** 3 * (atom.E_CHARGE * atom.A0) ** 2
    coefficient /= 3 * np.pi * epsilon_0 * hbar * c ** 3 * 1e6
    for i, first in enumerate(states):
        for j in range(i + 1, len(states)):
            second = states[j]
            lo, hi = (i, j) if first['E_mhz'] < second['E_mhz'] else (j, i)
            freq = float(states[hi]['E_mhz'] - states[lo]['E_mhz'])
            if not freq:
                continue
            strength = np.abs(dipole_q(cache, states[lo], states[hi])) ** 2
            if not np.any(strength):
                continue
            rates = coefficient * freq ** 3 * strength
            for q, rate in zip((-1, 0, 1), rates):
                if rate:
                    result.append({'from': hi, 'to': lo, 'gamma_mhz': rate, 'q': -q})
                    emitted.setdefault(hi, []).append(len(result) - 1)
            # ARC's total omits hyperfine/Zeeman frequency shifts. Subtract
            # the represented strengths evaluated on that same fine spectrum.
            fine_freq = abs(fine_energy[electronic[hi]] - fine_energy[electronic[lo]])
            fine_rate = coefficient * fine_freq ** 3 * strength.sum()
            fine_nb = _occupation(fine_freq * 1e6, temperature)
            accounted[hi] += fine_rate * (1.0 + fine_nb)
            accounted[lo] += fine_rate * fine_nb
    # ARC reports one total rate per fine-structure configuration, so the
    # resolved channels must be summed over every state of that configuration
    # before subtracting. Comparing the total against a single state invents a
    # large "omitted" branch for every state and turns real E1 decay into loss.
    grouped = {}
    for i, configuration in enumerate(electronic):
        grouped.setdefault(configuration, []).append(i)
    # ARC's lifetime is the calibrated quantity; its dipole matrix elements for
    # high-n levels come from a model potential and can be several times small.
    # Keep the relative branching from the dipole strengths but rescale each
    # state's resolved channels so its total rate equals 1/lifetime. A state with
    # no resolved channel at all then loses its whole rate, which is the only
    # honest way to report a truncated basis.
    for i in range(len(states)):
        total = totals[electronic[i]]
        resolved = accounted[i]
        channels = emitted.get(i, ())
        if resolved > 0.0 and channels:
            scale = total / resolved
            for k in channels:
                result[k]['gamma_mhz'] *= scale
        elif total > max(total * 1e-12, 1e-12):
            result.append({'from': i, 'to': None, 'gamma_mhz': total})
    return result, bbr_n_max
