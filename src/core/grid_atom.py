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
            # mJ-only 态的 mi=0 是**未指定**占位符（kind='mJ' 的里德堡态没
            # 展开核自旋），物理上它应当与另一态的真实 mI 匹配；否则
            # 6P(F 基组, mI=1.5) ↔ 60S(mJ 基组, mI=0) 的偶极元被错算成 0，
            # 逼得绿线只能手搭 A_plus 矩阵。只有两边都指定了 mI 才强制相等。
            mi_ok = (mi1 == mi2) or (mi1 == 0.0) or (mi2 == 0.0)
            if mi_ok and abs(q) <= 1 and a1 and a2:
                result[q + 1] += np.conj(a2) * a1 * cache.dme(*a, mj1, *b, mj2, q)
    return result


def _occupation(freq_hz, temperature):
    if temperature <= 0.0 or freq_hz <= 0.0:
        return 0.0
    exponent = h * freq_hz / (k * temperature)
    return 1.0 / np.expm1(exponent) if exponent < 700.0 else 0.0


def degenerate_channel_groups(channels, states, resolution_mhz=1e-6):
    """Group decay channels whose emitted photon is indistinguishable.

    Two channels belong to the same group when they have
      * the same direction (emission vs absorption),
      * the same upper/lower fine-structure configuration,
      * the same photon polarization ``q``,
      * the same photon frequency (to ``resolution_mhz``).
    Such channels differ only in a spectator quantum number (nuclear spin /
    m_I).  The environment cannot tell which one fired, so a jump must be one
    projector onto the whole group, not a per-channel draw of a source state.

    Accepts both the dicts returned by :func:`radiative_channels` and the
    ``(source, target, rate, q, recoil)`` tuples built by the grid engine.
    Returns ``{group_key: [channel_index, ...]}`` (singletons included).
    """
    groups = {}
    for index, channel in enumerate(channels):
        if isinstance(channel, dict):
            source = int(channel['from'])
            target = channel.get('to')
            q = channel.get('q')
        else:
            source = int(channel[0])
            target = channel[1]
            q = channel[3] if len(channel) > 3 else None
        if target is None:
            continue
        energy = float(states[source]['E_mhz']) - float(states[target]['E_mhz'])
        hi, lo = (source, target) if energy > 0.0 else (target, source)
        direction = 1 if energy > 0.0 else -1     # emission vs absorption
        frequency = round(abs(energy) / resolution_mhz) * resolution_mhz

        def configuration(state):
            return (int(state['n']), int(state['l']), float(state['j']))

        key = (configuration(states[hi]), configuration(states[lo]), direction,
               q, round(frequency, 9))
        groups.setdefault(key, []).append(index)
    return groups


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
    # Branch accounting.  Every surviving channel keeps its own dipole rate:
    # rescaling them by total/resolved is exactly what used to hand a missing
    # branch's rate to the survivors (A), and it also re-folded an entirely
    # absent target configuration (4D(3/2) for 6P) into 5S/6S/4D(5/2) (B).
    #
    #   accounted[i] = outgoing budget at T (emission 1+n_B + absorption n_B)
    #   totals[i]    = 1/lifetime(T), the ARC total *leaving* rate including
    #                  black-body absorption to levels above the basis.
    #
    # The LOSS residual is the full outgoing deficit `total - accounted`.  Any
    # target outside the basis (e.g. 62P+ for 60S, or 4D(3/2) for 6P) has no
    # place to land, so it is booked as LOSS.  This is "missing -> LOSS", not a
    # re-distribution: the total leaving rate stays equal to ARC, and a 60S-only
    # basis no longer loses half of its 300 K black-body rate.  Putting the
    # missing target groups into the basis turns that LOSS back into real
    # transitions (see tools/bbr_60s_thermal.py).
    for i in range(len(states)):
        total = totals[electronic[i]]
        resolved = accounted[i]
        channels = emitted.get(i, ())
        if channels and resolved > total > 0.0:
            # Over-resolved dipole strengths are shrunk to the calibrated
            # total; never scale anything up.
            scale = total / resolved
            for k in channels:
                result[k]['gamma_mhz'] *= scale
            deficit = 0.0
        else:
            deficit = total - resolved
        if deficit > max(abs(total), 1e-12) * 1e-9:
            result.append({'from': i, 'to': None, 'gamma_mhz': deficit})
    return result, bbr_n_max
