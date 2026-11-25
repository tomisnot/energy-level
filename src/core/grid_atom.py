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


def _state_key(state):
    """Identity key used by the hyperfine-manifold completeness check."""
    if state['kind'] == 'F':
        return (int(state['n']), int(state['l']), round(float(state['j']), 6),
                'F', round(float(state['F']), 6), round(float(state['mF']), 6))
    return (int(state['n']), int(state['l']), round(float(state['j']), 6),
            'mJ', round(float(state.get('mj', 0.0)), 6),
            round(float(state.get('mI', 0.0)), 6))


def _manifold_closed(index, state, nuclear_spin):
    """Is every partner of this state inside its own hyperfine manifold present?

    A truncated target manifold is not the same thing as a truncated basis:
    ARC reports one total rate per fine-structure level, and the branching of
    each m_F state over its targets is fixed by the dipole strengths.  If only
    part of a target manifold survives in the basis, the surviving channels
    must keep their own rates (the missing partners become a LOSS residual);
    they must not be rescaled by ``total / resolved`` to soak up the missing
    partners, which is what the old per-state rescaling did.
    """
    if state['kind'] == 'F':
        F = float(state['F'])
        return all((int(state['n']), int(state['l']), round(float(state['j']), 6),
                    'F', round(F, 6), round(float(mF), 6)) in index
                   for mF in np.arange(-F, F + 1.0, 1.0))
    if state.get('mI') is None or nuclear_spin == 0:
        return True
    mj = float(state['mj'])
    return all((int(state['n']), int(state['l']), round(float(state['j']), 6),
                'mJ', round(mj, 6), round(float(mI), 6)) in index
               for mI in np.arange(-nuclear_spin, nuclear_spin + 1.0, 1.0))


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
    index = {_state_key(state) for state in states}
    closed = {}
    for configuration, members in grouped.items():
        closed[configuration] = all(
            _manifold_closed(index, states[k], cache.I) for k in members)
    # Completeness is a property of the *target* manifolds: a source state may
    # itself be a single m_F member of its own manifold, but its decay targets
    # must be intact for the calibrated rescaling to be legitimate.
    complete = {}
    for i, channel_indices in emitted.items():
        complete[i] = all(closed[electronic[result[k]['to']]]
                          for k in channel_indices)
    # `accounted[i]` is the *outgoing* budget of state i: spontaneous emission
    # to lower states (with the 1+n_B factor) plus black-body absorption to
    # higher states (n_B).  Black-body absorption is already emitted as a real
    # transition by the grid engine, so it must never be booked again as LOSS.
    # ARC's lifetime is the authoritative total rate (it is exactly the sum of
    # the per-pair transition rates over every lower configuration).  A state
    # whose target manifolds are all present may therefore be rescaled to it;
    # the rescale also absorbs the small fine-vs-hyperfine frequency difference.
    # If part of a target manifold was cut in the basis, the surviving branches
    # keep their own dipole rates and the unresolved residual becomes LOSS --
    # rescaling them would hand the missing partners' rate to the survivors and
    # silently change cascades/recoil.
    # NOTE: a target *configuration* that is absent in its entirety (e.g. 6S/4D
    # for 6P in the reduced green-line basis) is still folded into the present
    # channels by the rescale.  That is the legacy behaviour the green line
    # pins; see the acceptance report for the honest alternative.
    for i in range(len(states)):
        total = totals[electronic[i]]
        resolved = accounted[i]
        channels = emitted.get(i, ())
        scale = 1.0
        residual = total - resolved
        if resolved <= 0.0:
            pass
        elif channels and complete.get(i, False):
            scale = total / resolved
            residual = 0.0
        elif channels and resolved > total:
            # Over-resolved channels may be shrunk to the calibrated total, but
            # a truncated manifold must never be scaled up.
            scale = total / resolved
            residual = 0.0
        if channels and scale != 1.0:
            for k in channels:
                result[k]['gamma_mhz'] *= scale
        if residual > max(abs(total), 1e-12) * 1e-9:
            result.append({'from': i, 'to': None, 'gamma_mhz': residual})
    return result, bbr_n_max
