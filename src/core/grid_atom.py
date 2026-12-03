# -*- coding: utf-8 -*-
"""Atomic dipole and radiative channels used by the single-atom spatial grid."""
import numpy as np
from scipy.constants import c, epsilon_0, h, hbar, k

from . import static_atom as atom

_E1 = ((2 * np.pi * 1e6) ** 3 * (atom.E_CHARGE * atom.A0) ** 2
       / (3 * np.pi * epsilon_0 * hbar * c ** 3 * 1e6))


def resolve_nuclear_spin(cache, states, field_b):
    """Resolve the nuclear projections of levels without ARC hyperfine data."""
    result = []
    mapping = []
    for state in states:
        first = len(result)
        if state['kind'] != 'mJ' or state.get('mI') is not None or cache.I == 0:
            result.append(dict(state, index=first))
        else:
            for mi in np.arange(-cache.I, cache.I + 1, 1.0):
                energy = state['E_mhz'] + atom.MU_B_MHZ_PER_G * field_b * cache.gI * mi
                result.append(dict(state, mI=float(mi), E_mhz=energy, index=len(result),
                                   parent_label=state['label'],
                                   label='%s, m_I=%+.1f' % (state['label'], mi)))
        mapping.append(tuple(range(first, len(result))))
    return result, mapping


def _uncoupled(s):
    if s['kind'] == 'F':
        return [(mj, s['mF'] - mj, amp) for mj, amp in s['amps'].items()]
    return [(s['mj'], s.get('mI'), 1.0)]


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
            mi_ok = mi1 is None or mi2 is None or mi1 == mi2
            if mi_ok and abs(q) <= 1 and abs(mj2 - mj1 - q) < 1e-9 and a1 and a2:
                # ARC uses the first state as the bra and spherical index -q.
                result[q + 1] += np.conj(a2) * a1 * cache.dme(*b, mj2, *a, mj1, -q)
    return result


def dipole_matrices(cache, states, progress=None):
    """D[q+1, j, i] = <j|d_q|i>, with D_q† = (-1)^q D_{-q}."""
    n = len(states)
    matrices = np.zeros((3, n, n), complex)
    adjoint_sign = np.array([-1., 1., -1.])
    for i, source in enumerate(states):
        if progress is not None and (i % 2 == 0 or i == n - 1):
            progress((i + 1) / n)
        for j in range(i + 1, n):
            elements = dipole_q(cache, source, states[j])
            matrices[:, j, i] = elements
            matrices[:, i, j] = adjoint_sign * elements[::-1].conj()
    return matrices


def photon_occupation(freq_mhz, temperature):
    if temperature <= 0.0 or freq_mhz <= 0.0:
        return 0.0
    exponent = h * (freq_mhz * 1e6) / (k * temperature)
    return 1.0 / np.expm1(exponent) if exponent < 700.0 else 0.0


def fine_configuration(state):
    return int(state['n']), int(state['l']), float(state['j'])


def _e1_partners(cache, source, thermal_n):
    """Enumerate bound E1 partners through the vacuum and thermal thresholds."""
    data = cache.atom
    _, l, j = source
    energy = cache.E_mhz(*source)
    if not np.isfinite(energy) or energy >= 0.:
        raise ValueError('束缚态 E1 求和需要有限的负能级能量：%r' % (source,))
    # Above the tabulated spectrum each (l, j) Rydberg series rises to zero.
    tabulated = (min(data.NISTdataLevels, data.minQuantumDefectN - 1)
                 if data.preferQuantumDefects else data.NISTdataLevels)
    for ell in (l - 1, l + 1):
        if ell < 0:
            continue
        first_n = max(data.groundStateN, ell + 1)
        for jj in (ell - .5, ell + .5):
            if jj < .5 or abs(jj - j) > 1.:
                continue
            yield from (key for key in data.extraLevels
                        if key[0] < first_n and key[1:] == (ell, jj))
            n = first_n
            while True:
                target = (n, ell, jj)
                if n > max(tabulated, thermal_n) and cache.E_mhz(*target) >= energy:
                    break
                yield target
                n += 1


def _fine_outgoing(cache, source, temperature, bbr_n_max):
    """Isotropic bound-state rates per initial substate, on the fine spectrum."""
    energy = cache.E_mhz(*source)
    rate = 0.
    for target in _e1_partners(cache, source, bbr_n_max):
        gap = energy - cache.E_mhz(*target)
        thermal = photon_occupation(abs(gap), temperature) if target[0] <= bbr_n_max else 0.
        occupation = float(gap > 0.) + thermal
        if occupation and gap:
            reduced = cache.reduced_dipole(*source, *target)
            rate += _E1 * abs(gap) ** 3 * abs(reduced) ** 2 * occupation / (2 * source[2] + 1)
    return rate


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
    electronic = [fine_configuration(s) for s in states]
    totals = {key: _fine_outgoing(cache, key, temperature, bbr_n_max)
              for key in dict.fromkeys(electronic)}
    accounted = np.zeros(len(states))
    fine_energy = {key: float(cache.E_mhz(*key)) for key in totals}
    for i, first in enumerate(states):
        for j in range(i + 1, len(states)):
            second = states[j]
            lo, hi = (i, j) if first['E_mhz'] < second['E_mhz'] else (j, i)
            freq = float(states[hi]['E_mhz'] - states[lo]['E_mhz'])
            dipole = dipole_q(cache, states[lo], states[hi])
            strength = np.abs(dipole) ** 2
            if not strength.any():
                continue
            rates = _E1 * freq ** 3 * strength
            for q, element, rate in zip((-1, 0, 1), dipole, rates):
                if rate:
                    phase = (-1) ** abs(q) * element.conjugate() / abs(element)
                    result.append({'from': hi, 'to': lo, 'gamma_mhz': rate, 'q': -q,
                                   'phase': complex(phase)})
            # The unresolved remainder uses the fine spectrum, including its
            # own energy ordering. Resolved lines use their actual frequencies.
            gap = fine_energy[electronic[hi]] - fine_energy[electronic[lo]]
            fine_rate = _E1 * abs(gap) ** 3 * strength.sum()
            thermal = photon_occupation(abs(gap), temperature)
            accounted[hi] += fine_rate * (float(gap > 0.) + thermal)
            accounted[lo] += fine_rate * (float(gap < 0.) + thermal)

    for i, configuration in enumerate(electronic):
        total = totals[configuration]
        deficit = total - accounted[i]
        if deficit > total * 1e-12:
            result.append({'from': i, 'to': None, 'gamma_mhz': deficit})
    return result, bbr_n_max
