"""网格引擎的场组装与初态构造（从旧引擎抽出的共享件）。

`grid2`（生产引擎）与 `archive/evolve_grid_legacy.py`（历史归档）都从这里取，
所以**归档文件成为叶子**：没有任何生产代码需要导入它。
"""
from functools import lru_cache

import numpy as np
import scipy.sparse as sp
from scipy import fft as sfft
from scipy.constants import c, h, k

from src.core.evolve_util import CONV, as_vector
from src.core.grid_geometry import (absorber_layer, field_profile, grid_from_spec,
                                    spatial_geometry, wave_k)
from src.core.sambe import _m_analytic, photon_geometry


from src.core.grid_bound import bound_modes

ENV_FLOOR = 1e-8


def _assemble_grid_fields(fields, energies, ext, g, *, compact=False, psi0=None):
    groups_by_frequency = {}
    for field in fields:
        groups_by_frequency.setdefault(float(field['omega_L_mhz']), []).append(field)
    groups = [dict(omega_mhz=freq, As=[f.get('A_plus', f['A']) for f in members])
              for freq, members in groups_by_frequency.items()]
    order = ext.get('M')
    auto_order = order is None
    if auto_order:
        order = _m_analytic(groups, 1e-6, energies)
    elif np.isscalar(order):
        order = [int(order)] * len(groups)
    else:
        order = [int(m) for m in order]
    if any(m < 1 for m in order):
        raise ValueError('dynamic.external.M 须至少为 1')
    # Same guard as the sambe engine: a carrier that is absorbed twice in
    # resonance needs two photon blocks, and truncating that is silent (the norm
    # still conserves).  Auto order must refuse; an explicit order below the
    # requirement must also be refused instead of producing a wrong zero.
    from src.core.sambe import _required_blocks
    _n = len(energies)
    if psi0 is None or np.size(psi0) != _n:
        # No usable initial state here: assume every state may be reached, which
        # is conservative (it can only add requirements, never remove them).
        psi0 = np.ones(_n, dtype=complex) / np.sqrt(_n)
    ks, info = _required_blocks(energies, groups, psi0=psi0, T=ext.get('t_max_ns'))
    if len(ks) == len(order):
        for gi, (need, have) in enumerate(zip(ks, order)):
            if int(have) < int(need):
                raise ValueError(
                    'grid 载频 %s MHz：检测到需要 %d 阶光子块（连续共振），而'
                    'dynamic.external.M=%d 会静默截断它（范数守恒但结果定性错误）。'
                    '请显式设 M>=%d（或 per_freq_M）。证据：%s'
                    % (groups[gi]['omega_mhz'], int(need), int(have), int(need),
                       info[gi] if gi < len(info) else ''))
    geo = photon_geometry(energies, groups, order)
    n = len(energies)
    block_shift = np.zeros((geo['P'], 3))
    ops = []
    for gi, members in enumerate(groups_by_frequency.values()):
        representative = members[0]
        direction, _, _ = spatial_geometry(representative.get('space'))
        reference_k = wave_k(representative) * direction
        blocks = geo['nvecs'][gi]
        block_shift += (blocks - order[gi])[:, None] * reference_k
        source = np.flatnonzero(blocks < 2 * order[gi])
        target = source + geo['strides'][gi]
        raising = sp.csr_matrix((np.ones(len(source)), (target, source)),
                                shape=(geo['P'], geo['P']))
        for field in members:
            plus = sp.kron(raising, 0.5 * field.get('A_plus', field['A']), format='csr')
            if not compact:
                plus = plus.toarray()
            profile = field_profile(field, g, reference_k=reference_k)
            if np.ndim(profile) == 0:
                plus = plus * profile
                profile = None
            if compact:
                plus.eliminate_zeros()
            ops.append((field, plus.astype(complex), profile))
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


def _decay_channels(decays, states, temperature, *, spontaneous_rates=None):
    def magnetic_projection(state):
        if state.get('mI') is not None:
            return float(state['mj']) + float(state['mI'])
        return float(state.get('m', 0.0))

    gamma = np.zeros(len(states))
    channels = []

    def append(channel, spontaneous=0.):
        channels.append(channel)
        if spontaneous_rates is not None:
            spontaneous_rates.append(spontaneous)

    for d in decays:
        if isinstance(d, dict):
            source, target, rate = int(d['from']), d.get('to'), float(d['gamma_mhz'])
            q = d.get('q')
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
        if target is not None:
            target = int(target)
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
        nb = 0.0
        if temperature > 0.0 and frequency > 0.0:
            exponent = h * frequency * 1e6 / (k * temperature)
            nb = 1.0 / np.expm1(exponent) if exponent < 700.0 else 0.0
        recoil = 2.0 * np.pi * frequency / c
        emission = rate * (1.0 + nb)
        gamma[source] += emission
        append((source, target, emission, q, -recoil), rate if signed_frequency > 0 else 0.)
        if nb:
            absorption = rate * nb
            gamma[target] += absorption
            append((target, source, absorption, -q, recoil))
    return gamma, channels
