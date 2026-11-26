# -*- coding: utf-8 -*-
"""单原子三维外态。Sambe 光场、FFT 动能和逐轨迹辐射跳跃。"""
from functools import lru_cache, partial
import os

import numpy as np
import scipy.sparse as sp
from scipy import fft as sfft
from scipy.constants import c, h, k

import time as _time

_DEBUG_K = bool(os.environ.get('EL_DEBUG_K'))
_DEBUG_TIMING = bool(os.environ.get('EL_DEBUG_TIMING'))
_DEBUG_PS = bool(os.environ.get('EL_DEBUG_PS'))   # 临时：定位动量读出的 8 倍差

from .calibrated_readout import CalibratedReadout
from .evolve_util import CONV, as_vector
from .grid_detector import GridDetector
from .grid_diagnostics import GridDiagnostics
from .grid_fluorescence import GridFluorescence
from .grid_subspace import ReachableBlocks
from .sambe import _m_analytic, photon_geometry


# Envelope values below this fraction of the peak count as exactly zero. Without
# it a Gaussian tail keeps every step of a long flight "driven", which forces a
# fresh local propagator per step instead of the cached uniform one.
ENV_FLOOR = 1e-8


SPATIAL_AXES = (0, 1, 2)


def _cast(value, dtype):
    """Device array cast that works for numpy, cupy and torch alike."""
    cast = getattr(value, 'astype', None)
    if cast is not None:
        return cast(dtype)
    from .grid_torch import to_torch_dtype
    return value.to(to_torch_dtype(dtype))


def _copy(value):
    """Backend-neutral copy: numpy/cupy `copy` vs torch `clone`."""
    copier = getattr(value, 'copy', None)
    return copier() if copier is not None else value.clone()


def _fill(value, scalar):
    """In-place fill that works for numpy, cupy and torch alike."""
    fill = getattr(value, 'fill', None)
    if fill is None:
        value.fill_(scalar)
    else:
        fill(scalar)
    return value


def grid_from_spec(spec):
    """三维 FFT 网格，坐标单位 µm。"""
    from scipy.constants import atomic_mass, h, hbar
    s = dict(spec or {})
    n_in = s.get('n_xyz', s.get('n_z', 64))
    if np.isscalar(n_in):
        ns = [int(n_in)] * 3
    else:
        ns = [int(v) for v in n_in]
        if len(ns) != 3:
            raise ValueError('dynamic.external.n_xyz 须是 int 或 [nx,ny,nz]')
    for v in ns:
        if v < 8 or v % 2:
            raise ValueError('dynamic.external 的每维点数须为 >=8 的偶数（当前 %r）' % ns)
    nx, ny, nz = ns
    zmin = float(s.get('z_min_um', -25.0)); zmax = float(s.get('z_max_um', 25.0))
    if zmax <= zmin:
        raise ValueError('dynamic.external 的 z_max_um 须大于 z_min_um')
    Lz = zmax - zmin
    Lx = 2.0 * float(s.get('x_max_um', 0.0)) or Lz
    Ly = 2.0 * float(s.get('y_max_um', 0.0)) or Lz
    dx, dy, dz = Lx / nx, Ly / ny, Lz / nz
    x = -Lx / 2 + dx * np.arange(nx)
    y = -Ly / 2 + dy * np.arange(ny)
    z = zmin + dz * np.arange(nz)
    kx = 2.0 * np.pi * np.fft.fftfreq(nx, d=dx)
    ky = 2.0 * np.pi * np.fft.fftfreq(ny, d=dy)
    kz = 2.0 * np.pi * np.fft.fftfreq(nz, d=dz)
    mass = float(s.get('mass_kg') or 86.909180527 * atomic_mass)
    kin = (hbar * 1e6) ** 2 / (2.0 * mass) / h / 1e6
    kin3 = (kin * (kx[:, None, None] ** 2 + ky[None, :, None] ** 2
                   + kz[None, None, :] ** 2))
    return dict(nx=nx, ny=ny, nz=nz, dx=dx, dy=dy, dz=dz, dv=dx * dy * dz,
                x=x, y=y, z=z, kx=kx, ky=ky, kz=kz, kin3=kin3, kinetic_coefficient=kin,
                mass_kg=mass)


def absorber_layer(g, spec):
    """Rate of the absorbing layer (1/ns) near each wall, or None.

    The FFT grid is periodic, so an atom that leaves the box comes back in on the
    other side and would be judged "still trapped".  A quadratic absorbing layer
    near each wall makes the domain open, which is what the experiment does.

    ``absorber_frac`` is the fraction of each half-axis used by the layer (0
    disables it, the historical behaviour).  This is deliberately NOT stored in
    the grid dict ``g``: ``g`` is echoed into the run card, and an ndarray there
    breaks the remote result transport.
    """
    s = dict(spec or {})
    frac = float(s.get('absorber_frac', 0.0) or 0.0)
    depth = float(s.get('absorber_optical_depth', 12.0) or 0.0)
    if frac <= 0.0 or depth <= 0.0:
        return None
    if not 0.0 < frac < 1.0:
        raise ValueError('dynamic.external.absorber_frac 须在 (0,1)')
    ref = float(s.get('absorber_ref_mm_s', 20.0) or 20.0) * 1e-3 * 1e-3   # mm/s -> um/ns
    rate = []
    # Distance from each axis's own centre, so the layer hugs every wall and
    # nothing else.  (Comparing a distance-to-wall against a distance-from-centre
    # threshold would put the absorber in the middle of the box.)
    for axis in (g['x'], g['y'], g['z']):
        centre = 0.5 * (float(axis[0]) + float(axis[-1]))
        half = 0.5 * (float(axis[-1]) - float(axis[0]))
        dist = np.abs(np.asarray(axis) - centre)
        width = frac * half
        start = half - width
        # W = A*((d-start)/width)^2 ; A chosen so an atom crossing at ``ref``
        # accumulates ``depth`` in the exponent over the whole layer.
        scale = 3.0 * depth * ref / max(width, 1e-12)
        rate.append(np.where(dist > start,
                             scale * ((dist - start) / width) ** 2, 0.0))
    return (rate[0][:, None, None] + rate[1][None, :, None]
            + rate[2][None, None, :])


def spatial_geometry(space):
    """Resolve a beam direction and its phase reference point in lab coordinates."""
    space = space or {}
    direction = np.asarray(space.get('direction', [0.0, 0.0, 1.0]), float)
    origin = np.asarray(space.get('origin_um', [0.0, 0.0, 0.0]), float)
    if direction.shape != (3,) or not np.all(np.isfinite(direction)):
        raise ValueError('space.direction 须为有限三维矢量')
    scale = np.max(np.abs(direction))
    if scale == 0.0:
        raise ValueError('space.direction 须为非零矢量')
    direction = direction / scale
    if origin.shape != (3,) or not np.all(np.isfinite(origin)):
        raise ValueError('space.origin_um 须为有限三维矢量')
    phase = float(space.get('phase_rad', 0.0))
    if not np.isfinite(phase):
        raise ValueError('space.phase_rad 须为有限实数')
    return direction / np.linalg.norm(direction), origin, phase


def wave_k(w):
    """Carrier wave number in rad/µm for frequency in MHz."""
    return 2.0 * np.pi * float(w['omega_L_mhz']) / c


def _dot_grid(vector, coordinates):
    x, y, z = coordinates
    return (vector[0] * x[:, None, None] + vector[1] * y[None, :, None]
            + vector[2] * z[None, None, :])


def field_profile(w, g, reference_k=None):
    """Complex positive-frequency spatial field in the specified momentum gauge."""
    space = w.get('space') or {}
    direction, origin, origin_phase = spatial_geometry(space)
    kk = wave_k(w)
    if not np.isfinite(kk) or kk <= 0.0:
        raise ValueError('grid 场载频须为正数')
    coordinates = tuple(g[a] for a in 'xyz')
    vector = kk * direction
    residual = vector if reference_k is None else vector - reference_k
    phase = origin_phase - vector @ origin
    if np.any(residual):
        phase = phase + _dot_grid(residual, coordinates)
    kind = space.get('kind', 'uniform')
    if kind == 'uniform':
        return np.exp(1j * phase)
    if kind != 'gaussian':
        raise ValueError('grid 场的空间分布须为 uniform 或 gaussian')
    waist = float(space.get('w0_um') or 0.0)
    if not np.isfinite(waist) or waist <= 0.0:
        raise ValueError('gaussian 场需要有限的 space.w0_um > 0')
    relative = tuple(axis - center for axis, center in zip(coordinates, origin))
    axial = _dot_grid(direction, relative)
    rx, ry, rz = relative
    r2 = rx[:, None, None] ** 2 + ry[None, :, None] ** 2 + rz[None, None, :] ** 2
    rho2 = np.maximum(r2 - axial ** 2, 0.0)
    rayleigh = kk * waist ** 2 / 2.0
    width = waist * np.sqrt(1.0 + (axial / rayleigh) ** 2)
    phase = phase + kk * rho2 * axial / (2.0 * (axial ** 2 + rayleigh ** 2))
    phase = phase - np.arctan2(axial, rayleigh)
    return (waist / width) * np.exp(-rho2 / width ** 2 + 1j * phase)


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
    from .sambe import _required_blocks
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


def _time_segments(t, fields, dt, *, merge_free=False):
    """Keep sample times and known envelope edges on step boundaries.

    ``merge_free`` collapses a field-free segment into ONE step, which is exact
    for the pure kinetic kick.  It is NOT exact once an absorbing layer is
    active (that term is position dependent), so the caller must disable the
    merge whenever ``absorber_frac`` is on -- otherwise the escape rate depends
    on the output sample count.
    """
    cuts = set(t)
    for field in fields:
        cuts.update(edge for edge in field.get('edges_ns', ()) if t[0] < edge < t[-1])
    intervals = []
    output = {tv: i for i, tv in enumerate(t)}
    ordered = sorted(cuts)
    for lo, hi in zip(ordered[:-1], ordered[1:]):
        steps = (1 if merge_free and not fields
                 else max(1, int(np.ceil((hi - lo) / dt - 1e-12))))
        intervals.append((lo, hi, steps, output.get(hi)))
    return intervals


def _trap_modes(spec, states, fields, external, grid, tv, initial, check_cancel, cache,
                reports=None, stage=None):
    from .grid_bound import bound_modes, laboratory_modes
    from .grid_bound_modes import TrapBasis
    from .grid_bound_projection import BoundSpectralProjector

    if not isinstance(spec, dict):
        raise ValueError('grid prepare / recapture 须为字典')
    traps = [f for f in fields if f.get('label') == spec.get('field')]
    if len(traps) != 1 or (traps[0].get('space') or {}).get('kind') != 'gaussian':
        raise ValueError('grid prepare / recapture.field 须唯一指向一束高斯阱光')
    labels = spec.get('state_labels')
    if labels is None:
        indices = list(np.flatnonzero(initial))
        if len(indices) != 1:
            raise ValueError('grid 叠加初态下须显式设置束缚态 state_labels')
    else:
        state_by_label = {s['label']: i for i, s in enumerate(states)}
        if (not isinstance(labels, (list, tuple)) or not labels
                or len(set(labels)) != len(labels)
                or any(label not in state_by_label for label in labels)):
            raise ValueError('grid state_labels 须为当前基组中的唯一态名列表')
        indices = [state_by_label[label] for label in labels]
    energies = np.array([float(s['E_mhz']) for s in states])
    order = external.get('M')
    if isinstance(order, (list, tuple)):
        frequencies = list(dict.fromkeys(f['omega_L_mhz'] for f in fields))
        order = order[frequencies.index(traps[0]['omega_L_mhz'])]
    reduction = spec.get('reduction')
    if reduction is not None and not isinstance(reduction, dict):
        raise ValueError('grid reduction 须为字典')
    projection = spec.get('projector')
    if projection is not None and (stage != 'recapture' or reduction is not None):
        raise ValueError('grid projector 需要单独配置于 recapture')
    compact = external.get('subspace') == 'exact' or reduction is not None or projection is not None
    geo, shift, ops = _assemble_grid_fields(
        traps, energies - energies.min(), dict(M=order), grid, compact=compact)
    graph = ReachableBlocks(ops, geo['dim'])
    projector = (BoundSpectralProjector(projection, geo, grid, tv, len(states), check_cancel,
                                        backend=external.get('projector_backend'))
                 if projection is not None else None)
    tolerance = float(spec.get('edge_tolerance', 0.01))
    if not np.isfinite(tolerance) or not 0.0 < tolerance < 1.0:
        raise ValueError('grid edge_tolerance 须在 (0,1) 内')
    amplitude = float(spec.get('amplitude', 1.0))
    center = geo['p_center'] * len(states)
    eigenvalues = []
    eigenvectors = []
    reduction_key = None if reduction is None else (
        float(reduction.get('tolerance', 0)), float(reduction.get('window_ns', 0)),
        bool(reduction.get('fallback_exact', True)))
    groups = {}
    components = graph.labels((0,))
    for idx in indices:
        groups.setdefault(components[center + idx], []).append(idx)
    if projector is not None:
        # A bound window is anchored at the lowest target of its group. Targets in
        # another hyperfine manifold (gigahertz apart while the trap depth is tens
        # of megahertz) would fall outside that window and silently project to
        # zero, and the projector cannot split them because its blocks must not
        # share columns. Refuse instead of returning a wrong zero.
        # Group by the quantum-number labels, not by an absolute energy bucket:
        # rounding E/1000 shifts with the overall energy zero point, so adding a
        # constant to every level would fake a cross-manifold error.  Fall back to
        # the RELATIVE energy span (which is translation invariant) for inputs
        # that carry no quantum numbers.
        def _manifold_key(i):
            s = states[i]
            if all(s.get(k) is not None for k in ('n', 'l', 'j')):
                return (int(s['n']), int(s['l']), float(s['j']), s.get('F'))
            return None

        keys = {_manifold_key(i) for i in indices}
        if None not in keys and len(keys) > 1:
            raise ValueError(
                'grid recapture.projector 的 state_labels 跨越了 %d 个超精细流形'
                '（能量相差 GHz 量级，而阱深只有几十 MHz）。投影读出只接受同一流形'
                '（同一束缚窗）的目标；请按流形分别给 state_labels，或改用显式束缚模'
                % len(keys))
        if None in keys:
            span = float(np.max(energies[indices]) - np.min(energies[indices]))
            if span > 1000.0:
                raise ValueError(
                    'grid recapture.projector 的 state_labels 相对能量跨度 %.6g MHz'
                    '（阱深只有几十 MHz），投影读出只接受同一束缚窗的目标'
                    % span)
    for group in groups.values():
        targets = tuple(sorted(group))
        idx = min(targets, key=energies.__getitem__)
        max_modes = 64 if projector is not None else int(spec.get('max_modes', 64))
        key = (traps[0]['label'], targets, amplitude, max_modes, tolerance, compact, reduction_key,
               projector is not None)
        if key not in cache:
            report = {}
            levels, modes = bound_modes(
                grid, geo, shift, ops, center + np.asarray(targets), amplitude,
                max_modes=max_modes, edge_tolerance=tolerance,
                check_cancel=check_cancel, fft_workers=external.get('fft_workers'),
                compact=compact, graph=graph, reduction=reduction, report=report,
                projector=projector is not None,
                # ``anchor`` may sit inside ``projector`` or at the ``recapture``
                # level; both must be honoured, otherwise the bound window falls
                # back to anchoring at the lowest target channel and the weight
                # collapses to ~0 (silent wrong answer, not an error).
                anchor=((projection.get('anchor') if projection is not None else None)
                        or (spec.get('anchor') if isinstance(spec, dict) else None)),
                inverse_mode=external.get('inverse_mode'),
                inverse_rtol=external.get('inverse_rtol'),
                far_split=external.get('far_split'),
                inverse_basis=external.get('inverse_basis'),
                inverse_backend=external.get('inverse_backend'),
                # The readout's own backend, never inferred from the propagation
                # backend: the bound operator is a SciPy LinearOperator, so a cupy
                # vector handed to it dies in ``np.asarray``.
                backend=external.get('projector_backend'))
            cache[key] = levels, modes, report
        levels, modes, report = cache[key]
        if reports is not None:
            target_labels = [states[i].get('label', str(i)) for i in targets]
            reports.append(dict(stage=stage, field=traps[0]['label'],
                                state=states[idx].get('label', str(idx)),
                                state_labels=target_labels, **report))
        if levels is not None:
            eigenvalues.extend((energies[idx] - energies[indices[0]]) + levels)
        eigenvectors.append(modes)
    if projector is not None:
        projector.install(eigenvectors)
        modes = projector
    elif compact:
        modes = TrapBasis(eigenvectors, geo, shift, grid, tv, len(states))
    else:
        modes = laboratory_modes(np.concatenate(eigenvectors), geo, shift, grid, tv, len(states))
    return np.asarray(eigenvalues), modes


#: `eigh_dtype="compute"` 允许的每步相位误差上界（rad）。fp32 的尾数只有 24 位，
#: 对角能量 |E| 的分辨率是 eps32*|E|；乘以 CONV*dt 就是传播子相位的绝对误差。
FP32_PHASE_BUDGET = 1e-4
FP32_UNIT_ROUNDOFF = 1.19e-7


def _fp32_phase_error(diagonal, dt_ns):
    """按对角量程估计 fp32 局部传播子每步的相位误差上界（rad）。"""
    scale = float(np.max(np.abs(diagonal))) if len(diagonal) else 0.0
    return abs(CONV) * abs(float(dt_ns)) * FP32_UNIT_ROUNDOFF * scale


def _check_fp32_spectrum(diagonal, dt_ns):
    """`eigh_dtype="compute"` 的安全闸门：量程超出 fp32 尾数就明确报错。

    光学载频的基组对角可以到 1e8–1e9 MHz（内态能量 + 光子阶），而 float32 在 1e9
    处的最小间隔是 ~64 MHz：耦合只有几百 MHz 时相位精度已经被吃掉，结果会系统性
    偏错（实测 pops 0.53 → 0.99997）。宁可报错也不静默给错数。
    """
    error = _fp32_phase_error(diagonal, dt_ns)
    if error > FP32_PHASE_BUDGET:
        raise ValueError(
            'dynamic.external.eigh_dtype="compute" 把局部哈密顿量降到 fp32，但本基组'
            '对角量程 %.3g MHz 在 dt=%.4g ns 下的每步相位误差上界是 %.3g rad（上限 %.1g）。'
            '请用缺省的 complex128，或减小 dt / 载频量程'
            % (float(np.max(np.abs(diagonal))), float(dt_ns), error, FP32_PHASE_BUDGET))


def _local_propagator(xp, dtype, shape, diagonal, waves, *, cache_spatial, check_cancel,
                      probe=None, eigh_dtype=None, batch_mb=8.0, batch_max=256):
    """Build the local exponential action for one active block or the dense reference.

    `eigh_dtype` 默认 complex128（历史行为：H 与对角化都用双精度，与 cupy 路径一致）。
    `eigh_dtype=complex64`（`dynamic.external.eigh_dtype = "compute"`）把 H 与
    批量对角化降到传播精度：消费级 GPU 的 fp64 只有 fp32 的 1/64，实测同一
    近对角 18x18 矩阵的批量 eigh 从 54 µs/矩阵 降到 1.5 µs/矩阵。默认不改；
    调用前必须过 _check_fp32_spectrum 的量程闸门（光学载频会被拒）。
    """
    dim = len(diagonal)
    eigh_dtype = xp.complex128 if eigh_dtype is None else eigh_dtype
    if np.dtype(eigh_dtype) != np.complex128:
        # profile 是复数（高斯场的波前相位/古伊相位），只能降到复数精度，不能取实部。
        waves = [(_cast(plus, eigh_dtype), _cast(minus, eigh_dtype),
                  profile if profile is None else _cast(profile, eigh_dtype))
                 for plus, minus, profile in waves]
    matrix = xp.asarray(np.diag(diagonal), dtype=eigh_dtype)
    use_gpu = bool(getattr(xp, 'is_gpu', xp is not np))
    cache_bytes = np.prod(shape) * dim ** 2 * np.dtype(dtype).itemsize
    previous_key = None
    cached_local = None

    def unitary(H, dt):
        energy, vectors = xp.linalg.eigh(H)
        return _cast((vectors * xp.exp(-1j * CONV * dt * energy)[..., None, :])
                     @ vectors.conj().swapaxes(-1, -2), dtype)

    @lru_cache(maxsize=8)
    def uniform_step(envs, dt):
        H = _copy(matrix)
        for value, (plus, minus, profile) in zip(envs, waves):
            if value and profile is None:
                H += value * (plus + minus)
        if probe is not None:
            row, col = int(probe['row']), int(probe['col'])
            print('[probe] envs=%s H[%d,%d]=%s  H[%d,%d]-(diag gap)=%s'
                  % ([round(float(v), 5) for v in envs], row, col, H[row, col],
                     row, col, H[row, row] - H[col, col]), flush=True)
        return unitary(H, dt)

    def local_step(psi, envs, dt):
        nonlocal previous_key, cached_local
        local = [(value, plus, minus, profile)
                 for value, (plus, minus, profile) in zip(envs, waves)
                 if value and profile is not None]
        if not local:
            return psi @ uniform_step(envs, dt).T
        flat = xp.ascontiguousarray(psi).reshape(-1, dim)
        key = (envs, dt)
        repeated = key == previous_key
        previous_key = key
        if repeated and cached_local is not None:
            return (cached_local @ flat[..., None]).reshape((*shape, dim))
        cached_local = None
        if repeated and cache_spatial:
            available = xp.cuda.runtime.memGetInfo()[0] if use_gpu else 4 * cache_bytes
            if cache_bytes <= available // 4:
                cached_local = xp.empty((len(flat), dim, dim), dtype=dtype)
        H0 = _copy(matrix)
        for value, (plus, minus, profile) in zip(envs, waves):
            if value and profile is None:
                H0 += value * (plus + minus)
        # Bound temporary eigensystem arrays independently of grid size.
        # 默认 8 MiB / 256 就是历史公式；`eigh_batch_mb`/`eigh_batch_max` 可以放宽
        # （complex64 下更大的批更划算，见 grid_torch 的分派说明）。
        batch = max(1, min(int(batch_max), int(float(batch_mb) * 1024 ** 2) // (16 * dim * dim)))
        for lo in range(0, len(flat), batch):
            check_cancel()
            hi = min(lo + batch, len(flat))
            H = _copy(xp.broadcast_to(H0, (hi - lo, dim, dim)))
            for value, plus, minus, profile in local:
                field = value * profile[lo:hi, None, None]
                H += field * plus + field.conj() * minus
            column = flat[lo:hi, :, None]
            if cached_local is not None:
                W = unitary(H, dt)
                cached_local[lo:hi] = W
                updated = W @ column
            else:
                energy, vectors = xp.linalg.eigh(H)
                # H 是 complex128（与 cupy 路径一致），psi 可能只有 complex64：
                # torch 的 matmul 不接受混型，先把列向量提升到 eigh 的精度（cupy
                # 的隐式提升本来就是这么算的）。默认 complex128 下 dtype 相同，
                # 这一步不触发任何拷贝。
                if column.dtype != vectors.dtype:
                    column = _cast(column, vectors.dtype)
                phased = vectors.conj().swapaxes(-1, -2) @ column
                phased *= xp.exp(-1j * CONV * dt * energy)[..., None]
                updated = vectors @ phased
            flat[lo:hi] = updated[..., 0]
        return flat.reshape((*shape, dim))

    return local_step


def evolve_grid(states, fields, psi0, t_grid, *,
                external=None, decays=None, progress_arr=None, log=None,
                cancel=None, **kw):
    """Evolve one atom with p²/2m, its internal Hamiltonian, and -d·E(R,t)."""
    import time
    from .grid_bound_modes import TrapBasis
    from .grid_bound_projection import BoundSpectralProjector

    log = log or (lambda *a: None)
    start = time.perf_counter()
    t = np.asarray(t_grid, float)
    if (t.ndim != 1 or len(t) < 2 or not np.all(np.isfinite(t))
            or t[0] != 0.0 or np.any(np.diff(t) <= 0.0)):
        raise ValueError('grid 时间点须从 0 开始、有限且严格递增（至少两点）')
    fields = list(fields or [])
    ext = dict(external or {})
    calibrated_readout = CalibratedReadout.from_external(ext)
    subspace = ext.get('subspace', 'off')
    if subspace not in ('off', 'exact'):
        raise ValueError('dynamic.external.subspace 须为 off 或 exact')
    compact = subspace == 'exact'
    g = grid_from_spec(ext)
    nx, ny, nz = shape = tuple(g['n' + a] for a in 'xyz')
    x, y, z = coordinates = tuple(g[a] for a in 'xyz')
    dv = g['dv']
    # Absorbing layer (see grid_from_spec).  ``None`` keeps the historical
    # periodic-box behaviour bit for bit.
    absorb = absorber_layer(g, ext)
    absorbed_norm = [0.0]
    n = len(states)
    detector = (GridDetector(ext['detector'], g, states)
                if ext.get('detector') is not None else None)
    energies = np.array([float(s['E_mhz']) for s in states])
    # A trap that is off during flight can still define preparation/readout.
    active_fields = []
    reference_lo = np.nextafter(t[0], t[-1])
    reference_hi = np.nextafter(t[-1], t[0])
    for field in fields:
        owner = getattr(field['waveform'], '__self__', None)
        span = owner.span(reference_lo, reference_hi) if hasattr(owner, 'span') else None
        if span != (0.0, 0.0):
            active_fields.append(field)
    propagation_options = ext
    if isinstance(ext.get('M'), (list, tuple)):
        all_carriers = list(dict.fromkeys(f['omega_L_mhz'] for f in fields))
        if len(all_carriers) != len(ext['M']):
            raise ValueError('dynamic.external.M 列表须与光场载频数一致')
        orders = dict(zip(all_carriers, ext['M']))
        active_carriers = dict.fromkeys(f['omega_L_mhz'] for f in active_fields)
        propagation_options = dict(ext, M=[orders[f] for f in active_carriers])
    geo, shift, ops = _assemble_grid_fields(
        active_fields, energies - energies.min(), propagation_options, g,
        compact=compact, psi0=as_vector(states, psi0))
    P, dim, p_center = geo['P'], geo['dim'], geo['p_center']
    nphase = geo['nphase'] - geo['nphase'][p_center]
    center = slice(p_center * n, (p_center + 1) * n)
    warnings = []
    nyquist = np.array([np.pi / g['d' + a] for a in 'xyz'])
    for field in fields:
        direction, _, _ = spatial_geometry(field.get('space'))
        if np.any(np.abs(wave_k(field) * direction) >= nyquist):
            warnings.append('[grid] %s 场的反冲超出至少一轴的 FFT Nyquist 范围'
                            % field.get('label', ''))
    if np.any(np.abs(shift) >= nyquist):
        warnings.append('[grid] 至少一个光子块的累计反冲超出 FFT Nyquist 范围')
    if ext.get('profile_bins'):
        warnings.append('[grid] 按各格点的复电场传播，profile_bins 已停用')

    # ``dynamic.external.backend`` 只新增 torch 一路；缺省（未设置）时逐位保留
    # 历史的 numpy/cupy 分派，选路逻辑与 dtype 规则都不变。
    backend = str(ext.get('backend') or 'auto').strip().lower()
    if backend not in ('auto', 'numpy', 'cupy', 'torch'):
        raise ValueError('dynamic.external.backend 须为 auto/numpy/cupy/torch'
                         '（缺省 = 现有 numpy/cupy 分派）')
    torch_backend = backend == 'torch'
    torch_real_dtype = None
    xp = np
    if torch_backend:
        from .grid_torch import TorchBackend, real_of
        xp = TorchBackend(ext)
        torch_real_dtype = real_of
    elif backend in ('auto', 'cupy') and (backend == 'cupy' or ext.get('gpu')):
        try:
            import cupy
            if cupy.cuda.runtime.getDeviceCount() == 0:
                raise RuntimeError('无 CUDA 设备')
            xp = cupy
        except Exception as exc:
            if backend == 'cupy':
                raise
            warnings.append('[grid] CUDA 不可用（%s），回落 CPU' % exc)
    use_gpu = bool(getattr(xp, 'is_gpu', xp is not np))
    dtype = xp.complex64 if ext.get('single_precision', use_gpu) else xp.complex128
    # 局部传播子的对角化精度。默认 complex128（历史行为）；"compute" 表示跟随传播
    # dtype —— GPU 单精度传播时用 complex64 对角化，消费级显卡上快一个量级。
    eigh_option = str(ext.get('eigh_dtype') or 'complex128').strip().lower()
    if eigh_option not in ('complex128', 'compute'):
        raise ValueError('dynamic.external.eigh_dtype 须为 complex128（默认）或 compute')
    eigh_dtype = dtype if eigh_option == 'compute' else xp.complex128
    batch_mb = float(ext.get('eigh_batch_mb', 8.0))
    batch_max = int(ext.get('eigh_batch_max', 256))
    if not np.isfinite(batch_mb) or batch_mb <= 0.0 or batch_max < 1:
        raise ValueError('eigh_batch_mb 须为正数、eigh_batch_max 须为正整数')
    fast = not ext.get('force_slow')
    host = xp.asnumpy if (use_gpu or torch_backend) else np.asarray
    workers = ext.get('fft_workers')
    if torch_backend:
        fft, ifft = xp.fft.fftn, xp.fft.ifftn
    else:
        fft = xp.fft.fftn if use_gpu else partial(sfft.fftn, workers=workers)
        ifft = xp.fft.ifftn if use_gpu else partial(sfft.ifftn, workers=workers)

    waveforms = [field['waveform'] for field, _, _ in ops]
    profiles = [None if profile is None else xp.asarray(np.broadcast_to(profile, shape).ravel())
                for _, _, profile in ops]
    reach = ReachableBlocks(ops, dim) if compact else None
    columns = None
    gauge = []
    kinetic = diagonal = None
    physical_ids = physical_slots = photon_slots = None
    detector_selection = None
    central_only = False
    max_channels = max_block = layout_changes = 0

    @lru_cache(maxsize=2)
    def half_kick(dt):
        return _cast(xp.exp((-0.5j * CONV * dt) * kinetic), dtype)

    @lru_cache(maxsize=4)
    def absorb_step(dt):
        # Real damping factor of the absorbing layer (exponent = rate[1/ns]*dt).
        # ``absorb`` is a numpy array while ``xp`` may be cupy: pass it through
        # xp.asarray first, otherwise cupy tries to treat the array as a scalar.
        rate = xp.asarray(absorb)
        return _cast(xp.exp((-dt) * rate[..., None]), dtype)

    def apply_absorb(psi_k, dt):
        """Damp the escaped population, in position space, and book the loss.

        One reduction, and the accumulator stays on the device: converting to a
        Python float here would force a full GPU synchronisation every time the
        layer is applied, which dominated the run time.
        """
        psi_x = ifft(psi_k, axes=SPATIAL_AXES)
        if not fast:
            change_gauge(psi_x, inverse=True)
        damp = absorb_step(dt)
        lost = xp.sum(xp.abs(psi_x) ** 2 * (1.0 - xp.abs(damp) ** 2)) * dv
        absorbed_norm[0] = absorbed_norm[0] + lost
        psi_x *= damp
        if not fast:
            change_gauge(psi_x)
        return fft(psi_x, axes=SPATIAL_AXES)

    # Applying the layer costs two position<->momentum transforms, so it is done
    # once every ``absorber_every`` steps with the accumulated exponent instead of
    # on every step (the layer is a smooth dissipative term, so this is exact to
    # the same order as the rest of the splitting).
    absorb_every = max(1, int(ext.get('absorber_every', 1) or 1))
    absorb_count = [0]
    phase_space_debug = [] if _DEBUG_PS else None
    prof = {}

    def _sync():
        if xp is np:
            return
        try:
            xp.cuda.Stream.null.synchronize()
        except Exception:
            pass

    def mark(key, t_last):
        """Wall time of the phase that just finished (device synchronised)."""
        if not _DEBUG_TIMING:
            return t_last
        _sync()
        now = _time.perf_counter()
        prof[key] = prof.get(key, 0.0) + (now - t_last)
        return now

    @lru_cache(maxsize=2)
    def internal_phase(dt):
        return xp.asarray(np.exp(-1j * CONV * dt * diagonal), dtype=dtype)

    def set_columns(ids):
        nonlocal columns, gauge, kinetic, diagonal, physical_ids, physical_slots
        nonlocal photon_slots, central_only, max_channels, layout_changes
        nonlocal detector_selection
        if columns is not None and np.array_equal(columns, ids):
            return
        columns = ids
        max_channels = max(max_channels, len(ids))
        layout_changes += 1
        recoil = shift[ids] if compact else shift
        diagonal = geo['diag'][ids] if compact else geo['diag']
        # In the momentum gauge each photon block has its own vector recoil.
        gauge = [(ai, xp.asarray(np.exp(1j * axis[:, None] * recoil[None, :, ai]), dtype=dtype))
                 for ai, axis in enumerate(coordinates) if np.any(recoil[:, ai])]
        kinetic = g['kin3'][..., None]
        if fast:
            kinetic = g['kinetic_coefficient'] * sum(
                (g['k' + axis].reshape(dims) + recoil[:, ai]) ** 2
                for ai, (axis, dims) in enumerate(zip('xyz', [
                    (nx, 1, 1, 1), (1, ny, 1, 1), (1, 1, nz, 1)])))
        kinetic = xp.asarray(kinetic)
        half_kick.cache_clear()
        internal_phase.cache_clear()
        if compact:
            physical_ids, slots = np.unique(ids % n, return_inverse=True)
            physical_slots = xp.asarray(ids % n)
            central_only = np.array_equal(ids, center.start + physical_ids)
            photons = ids // n
            photon_slots = []
            for photon in np.unique(photons):
                selected = np.flatnonzero(photons == photon)
                photon_slots.append((photon, xp.asarray(selected), xp.asarray(slots[selected])))
        if detector is not None:
            detector_selection = detector.selection(physical_ids)

    def change_gauge(psi, inverse=False):
        for ai, phase in gauge:
            if inverse:
                phase = phase.conj()
            dims = [1, 1, 1, len(columns)]
            dims[ai] = shape[ai]
            psi *= phase.reshape(dims)
        return psi

    def physical(psi_x, tv):
        if not compact:
            blocks = psi_x.reshape((*shape, P, n))
            if P == 1:
                return blocks[..., 0, :]
            phase = xp.asarray(np.exp(-1j * nphase * tv), dtype=dtype)
            return xp.einsum('p,xyzpi->xyzi', phase, blocks)
        if central_only:
            return psi_x
        # Accumulate in global photon order, including interference of
        # components with the same physical internal label.
        amp = xp.zeros((*shape, len(physical_ids)), dtype=dtype)
        phase = xp.asarray(np.exp(-1j * nphase * tv), dtype=dtype)
        for photon, source, target in photon_slots:
            amp[..., target] += psi_x[..., source] * phase[photon]
        return amp

    def wave_term(operator, profile):
        plus = xp.asarray(operator)
        return plus, plus.conj().T, profile

    def build_local(diag, waves, cache_spatial):
        if eigh_option == 'compute':
            _check_fp32_spectrum(diag, float(ext.get('dt_ns', 0.05)))
        return _local_propagator(xp, dtype, shape, diag, waves, cache_spatial=cache_spatial,
                                 check_cancel=check_cancel,
                                 probe=ext.get('debug_probe'),
                                 eigh_dtype=eigh_dtype, batch_mb=batch_mb,
                                 batch_max=batch_max)

    block_steps = ()
    isolated = None
    spatial_blocks = False

    def activate(psi_k, active):
        nonlocal block_steps, isolated, spatial_blocks, max_block
        block_steps = ()
        packed, blocks = reach.close(columns, active)
        if not np.array_equal(packed, columns):
            order = np.argsort(packed)
            slots = order[np.searchsorted(packed[order], columns)]
            expanded = xp.zeros((*shape, len(packed)), dtype=psi_k.dtype)
            expanded[..., slots] = psi_k
            psi_k = expanded
            set_columns(packed)
        singletons = np.ones(len(packed), dtype=bool)
        block_steps = []
        spatial_blocks = False
        # Propagator cache budget: a pure memory-for-speed knob. A spatially
        # varying field needs one matrix per grid point, so the default 128 MB
        # only covers small blocks; raising ``dynamic.external.cache_mb`` lets a
        # run trade VRAM for repeated-step reuse without changing the operator.
        cache_budget = float(ext.get('cache_mb', 128.0)) * 1024 ** 2
        if use_gpu and blocks:
            cache_budget = min(cache_budget, xp.cuda.runtime.memGetInfo()[0] // 4)
        for part in blocks:
            singletons[part] = False
            ids = packed[part]
            indices, terms = [], []
            for i in active:
                matrix = ops[i][1][ids][:, ids]
                if matrix.nnz:
                    indices.append(i)
                    terms.append(wave_term(matrix.toarray(), profiles[i]))
            spatial = any(term[2] is not None for term in terms)
            spatial_blocks |= spatial
            cache_bytes = nx * ny * nz * len(ids) ** 2 * np.dtype(dtype).itemsize
            use_cache = spatial and cache_bytes <= cache_budget
            if use_cache:
                cache_budget -= cache_bytes
            block_steps.append((part, indices, build_local(diagonal[part], terms, use_cache)))
            max_block = max(max_block, len(ids))
        isolated = xp.asarray(np.flatnonzero(singletons))
        if ext.get('debug_blocks'):
            print('[debug_blocks] columns=%d blocks=%d sizes=%s singletons=%d fields=%s'
                  % (len(packed), len(block_steps),
                     [int(len(packed[part])) for part, _, _ in block_steps],
                     int(singletons.sum()),
                     [[int(i) for i in indices] for _, indices, _ in block_steps]),
                  flush=True)
        if ext.get('debug_columns'):
            columns_probe = np.asarray(ext['debug_columns'], dtype=int)
            local = np.full(columns_probe.shape, -1, dtype=int)
            hits = np.flatnonzero(np.isin(columns_probe, packed))
            if len(hits):
                local[hits] = np.searchsorted(packed, columns_probe[hits])
            print('[debug_columns] %s'
                  % [(int(c), int(l)) for c, l in zip(columns_probe, local)], flush=True)
        return psi_k

    def propagate_local(psi, envs, dt):
        if not compact:
            return dense_local(psi, envs, dt)
        if len(isolated):
            psi[..., isolated] *= internal_phase(dt)[isolated]
        for part, indices, local_step in block_steps:
            psi[..., part] = local_step(psi[..., part], tuple(envs[i] for i in indices), dt)
        return psi

    def check_cancel():
        if ((cancel is not None and cancel.is_set())
                or (progress_arr is not None and len(progress_arr) > 1 and progress_arr[1])):
            raise RuntimeError('cancelled')

    if not compact:
        set_columns(np.arange(dim))
        dense_waves = [wave_term(operator, profile)
                       for (_, operator, _), profile in zip(ops, profiles)]
        cache_bytes = nx * ny * nz * dim ** 2 * np.dtype(dtype).itemsize
        dense_local = build_local(diagonal, dense_waves, cache_bytes <= 128 * 1024 ** 2)

    dt_max = float(ext.get('dt_ns', 0.05))
    if not np.isfinite(dt_max) or dt_max <= 0.0:
        raise ValueError('dynamic.external.dt_ns 须为有限正数')
    n_traj = max(1, int(ext.get('n_traj') or 1))
    rng = np.random.default_rng(int(ext.get('seed') or 0))
    temperature = float(ext.get('bbr_temperature_K') or 0.0)
    if not np.isfinite(temperature) or temperature < 0.0:
        raise ValueError('bbr_temperature_K 须为有限非负数')
    fluorescence_spec = ext.get('fluorescence')
    spontaneous_rates = [] if fluorescence_spec is not None else None
    gamma, channels = _decay_channels(decays or [], states, temperature,
                                      spontaneous_rates=spontaneous_rates)
    fluorescence = (GridFluorescence(fluorescence_spec, states, t, channels, spontaneous_rates)
                    if fluorescence_spec is not None else None)
    # Merging a field-free segment into one step is exact only for the pure
    # kinetic kick; the absorbing layer is position dependent, so it must
    # not be merged past.
    intervals = _time_segments(t, active_fields, dt_max,
                               merge_free=(not channels) and absorb is None)
    n_steps = sum(item[2] for item in intervals)
    if len(gamma) and gamma.max() * dt_max * 1e-3 > 0.1:
        warnings.append('[grid] 最大 Γ dt > 0.1；每步只允许一次跳跃，请检查 dt 收敛')
    if any(abs(ch[4]) >= nyquist.min() for ch in channels):
        warnings.append('[grid] 自发/热辐射反冲可能超出 FFT Nyquist 范围')
    if torch_backend:
        # torch 的原地乘除不允许 complex128 结果塞回 complex64：衰减因子按传播
        # dtype 的实部宽度建，别让 float64 把 complex64 拉成 complex128。
        gamma_step = xp.asarray(gamma, dtype=torch_real_dtype(dtype))
    else:
        gamma_step = xp.asarray(gamma)
    sources = np.array([ch[0] for ch in channels], int)
    fractions = np.array([ch[2] / gamma[ch[0]] for ch in channels])
    max_norm_error = 0.0

    def dissipate(amp, tv, dt):
        nonlocal max_norm_error
        populations = host(xp.sum(xp.abs(amp) ** 2, axis=SPATIAL_AXES,
                                  dtype=xp.float64)) * dv
        if compact:
            present = populations
            populations = np.zeros(n)
            populations[physical_ids] = present
        norm = float(populations.sum())
        if not np.isfinite(norm) or norm <= 0.0:
            raise RuntimeError('grid 重构的物理波函数范数无效')
        # An open domain legitimately loses norm, so compare against the
        # expected decay rather than against 1.
        expected = (float(np.exp(-1e-3 * dt * gamma.max()))
                    if len(gamma) and np.any(gamma > 0.0) else 1.0)
        max_norm_error = max(max_norm_error, abs(norm - expected))
        lost = populations * -np.expm1(-1e-3 * gamma * dt)
        weights = lost[sources] * fractions
        total = weights.sum()
        if rng.random() * norm >= total:
            # No jump: the state decays smoothly, and it is NOT renormalised.
            # Any divisor here (sqrt(survival) or sqrt(norm)) restores the norm
            # the absorbing layer already removed, so the same population gets
            # damped again and again.  In the jump method the norm IS the
            # survival weight, so leaving it alone is the correct bookkeeping.
            scale = xp.exp(-0.5e-3 * dt * gamma_step)
            return scale, None, None, 0.0
        channel = rng.choice(len(channels), p=weights / total)
        source, target, _, q, recoil = channels[channel]
        if target is None:
            if fluorescence is not None:
                fluorescence.lost(tv)
            return None, None, None, 0.0
        # Apply the jump to the reconstructed physical state, discarding every
        # other component. The central photon sector has unit reconstruction phase.
        source_slot = int(np.searchsorted(physical_ids, source)) if compact else source
        projected = _copy(amp[..., source_slot]) / np.sqrt(populations[source])
        # Per-axis recoil variance this jump contributes (direction is isotropic).
        recoil2 = 0.0
        if recoil:
            direction = _recoil_direction(q, rng)
            vector = recoil * direction
            projected *= xp.asarray(np.exp(1j * _dot_grid(vector, coordinates)), dtype=dtype)
            if fluorescence is not None:
                fluorescence.emitted(channel, tv, direction)
            recoil2 = float(np.sum(np.square(np.asarray(vector, dtype=float)))) / 3.0
        return None, projected, target, recoil2

    def apply_decay(psi, scale):
        if compact:
            psi *= scale[physical_slots]
        else:
            psi.reshape((*shape, P, n))[:] *= scale

    internal_initial = as_vector(states, psi0)
    sigma = np.array([float(ext.get('sigma_' + a + '_um',
                                   ext.get('sigma_z_um', 1.0))) for a in 'xyz'])
    prep_spec = ext.get('prepare')
    if isinstance(prep_spec, dict) and str(prep_spec.get('kind', '')) == 'harmonic':
        # Harmonic analytic preparation.  The widths come from the trap curvature
        # derived from the field, so nothing is hand-set — but this IS an
        # approximation (no bound-mode solve), and EL requires it to be loud.
        from .grid_harmonic import trap_harmonic_state
        from .grid_phase_space import derive_depth_mhz

        traps = [f for f in fields if f.get('label') == prep_spec.get('field')]
        if len(traps) != 1 or (traps[0].get('space') or {}).get('kind') != 'gaussian':
            raise ValueError('grid prepare.kind=harmonic 的 field 须唯一指向一束高斯阱光')
        labels = prep_spec.get('state_labels')
        target_state = [i for i, s in enumerate(states)
                        if labels is None or s.get('label') in labels]
        if not target_state:
            raise ValueError('grid prepare.kind=harmonic 的 state_labels 未匹配任何态')
        energies_prep = np.array([float(s['E_mhz']) for s in states])
        geo_p, _, ops_p = _assemble_grid_fields(
            traps, energies_prep - energies_prep.min(), dict(M=ext.get('M')), g,
            compact=False)
        _, raising_p, _ = ops_p[0]
        depth_mhz = derive_depth_mhz(
            geo_p['diag'], raising_p,
            int(geo_p['p_center'] * len(states) + target_state[0]))
        space = traps[0]['space']
        waist_um = float(space.get('w0_um') or space.get('w0') or 1.0)
        wavelength_nm = 2.99792458e8 / (float(traps[0]['omega_L_mhz']) * 1e6) * 1e9
        sigma, nbar, omega = trap_harmonic_state(
            depth_mhz=depth_mhz, waist_um=waist_um, wavelength_nm=wavelength_nm,
            mass_kg=g['mass_kg'],
            temperature_K=float(prep_spec.get('temperature_K', ext.get('thermal_K') or 0.0)))
        warnings.append(
            '[grid] prepare.kind=harmonic：用的是谐振近似初态（宽度由场曲率解析得到，'
            '未解束缚模）。阱深 %.6g MHz、sigma=%.3f/%.3f/%.3f um、nbar=%.2f/%.2f/%.2f；'
            '要精确请改用 prepare 显式束缚模。'
            % (depth_mhz, sigma[0], sigma[1], sigma[2], nbar[0], nbar[1], nbar[2]))
        harmonic_report = dict(
                stage='prepare', kind='harmonic', depth_mhz=depth_mhz, waist_um=waist_um,
                wavelength_nm=wavelength_nm, sigma_um=[float(v) for v in sigma],
                nbar=[float(v) for v in nbar],
                omega_hz=[float(v) for v in omega], approximation=True,
                states=[states[i]['label'] for i in target_state])
    else:
        harmonic_report = None
    if np.any(~np.isfinite(sigma)) or np.any(sigma <= 0):
        raise ValueError('grid 高斯初始原子波包的宽度须为有限正数')
    xyz0 = [float(ext.get(a + '0_um', 0.0)) for a in 'xyz']
    rx, ry, rz = [(axis - center0) / (2 * s)
                  for axis, center0, s in zip(coordinates, xyz0, sigma)]
    packet = np.exp(-(rx[:, None, None] ** 2 + ry[None, :, None] ** 2
                      + rz[None, None, :] ** 2)).astype(complex)
    k0 = np.asarray(ext.get('k0_xyz_per_um', [0.0, 0.0, ext.get('k0_per_um', 0.0)]), float)
    if k0.shape != (3,) or not np.all(np.isfinite(k0)):
        raise ValueError('grid k0_xyz_per_um 须为有限三维矢量')
    if np.any(k0):
        packet *= np.exp(1j * _dot_grid(k0, coordinates))
    if compact:
        initial_ids = np.flatnonzero(internal_initial)
        psi_initial = packet[..., None] * internal_initial[initial_ids]
    else:
        psi_initial = np.zeros((*shape, dim), complex)
        psi_initial[..., center] = packet[..., None] * internal_initial
    norm = np.sum(np.abs(psi_initial) ** 2) * dv
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError('grid 初态波函数范数无效')
    psi_initial = xp.asarray(psi_initial / np.sqrt(norm), dtype=dtype)
    thermal = float(ext.get('thermal_K') or 0.0)
    if not np.isfinite(thermal) or thermal < 0.0:
        raise ValueError('thermal_K 须为有限非负数')
    thermal_k = 0.0
    prep_spec = ext.get('prepare')
    preparation = None
    prep_probability = None
    prep_energies = None
    gibbs_state = None
    trap_cache = {}
    readout_reports = []
    if harmonic_report is not None:
        readout_reports.append(harmonic_report)
    if prep_spec is not None and not (
            isinstance(prep_spec, dict) and str(prep_spec.get('kind', '')) == 'harmonic'):
        prep_energies, preparation = _trap_modes(
            prep_spec, states, fields, ext, g, 0.0, internal_initial, check_cancel,
            trap_cache, readout_reports, 'prepare')
        if not len(prep_energies):
            raise ValueError('grid 制备阱没有满足条件的束缚态')
        prep_temperature = float(prep_spec.get('temperature_K', thermal))
        if not np.isfinite(prep_temperature) or prep_temperature < 0.0:
            raise ValueError('grid 制备温度须为有限非负数')
        above_min = prep_energies - prep_energies.min()
        if prep_temperature:
            prep_probability = np.exp(-h * 1e6 * above_min / (k * prep_temperature))
        else:
            prep_probability = (above_min < 1e-9).astype(float)
        prep_probability /= prep_probability.sum()
        # prepare.kind="gibbs": the exact truncated Gibbs state, realised as a
        # random-phase superposition of the bound modes.  Sampling ONE mode per
        # trajectory (the default) is exact in the ensemble average but very
        # noisy -- N trajectories only ever visit N modes.  With random phases,
        #     psi_i = sum_n sqrt(p_n) e^{i phi_n} |n>
        # every cross term averages to zero, so the ensemble is EXACTLY the
        # Gibbs state for any observable, the norm is 1, and no per-trajectory
        # weight has to be carried.
        if str(prep_spec.get('kind', '') or '') == 'gibbs':
            if thermal:
                raise ValueError(
                    'grid prepare.kind=gibbs 已含动量分布，不能再设 '
                    'dynamic.external.thermal_K（会重复计入）')
            keep = np.flatnonzero(prep_probability > 1e-6)
            if not len(keep):
                raise ValueError('grid prepare.kind=gibbs 没有权重 >1e-6 的束缚模')
            weights = prep_probability[keep]
            dropped = float(1.0 - weights.sum())
            weights = weights / weights.sum()
            modes = []
            ids_g = None
            for index in keep:
                ids_i, mode_i = preparation.sample(int(index),
                                                   dtype=np.dtype(dtype))
                modes.append((ids_i, np.asarray(mode_i)))
                ids_g = ids_i if ids_g is None else np.union1d(ids_g, ids_i)
            gibbs = np.zeros((*shape, len(ids_g)), dtype=np.complex128)
            for (ids_i, mode_i), weight in zip(modes, weights):
                gibbs[..., np.searchsorted(ids_g, ids_i)] += np.sqrt(weight) * mode_i
            gnorm = float(np.sum(np.abs(gibbs) ** 2) * dv)
            if not np.isfinite(gnorm) or gnorm <= 0.0:
                raise ValueError('grid prepare.kind=gibbs 的叠加态范数无效')
            gibbs /= np.sqrt(gnorm)
            gibbs_state = (xp.asarray(gibbs, dtype=dtype), np.asarray(ids_g))
            readout_reports.append(dict(
                stage='prepare', kind='gibbs', modes_kept=int(len(keep)),
                modes_total=int(len(preparation)), dropped_weight=dropped,
                overlap_norm=gnorm,
                states=[states[i]['label'] for i in ids_g]))
    elif thermal:
        from scipy.constants import hbar
        thermal_k = np.sqrt(g['mass_kg'] * k * thermal) / hbar * 1e-6
        warnings.append('[grid] thermal_K 使用自由高斯包加热速度抽样，未制备光镊热态')
    recapture = None
    recapture_energies = None
    phase_space = None
    if ext.get('recapture') is not None:
        spec_rs = ext['recapture']
        if isinstance(spec_rs, dict) and spec_rs.get('phase_space') is not None:
            # Classical phase-space capture with the potential derived from H.
            from .grid_phase_space import PhaseSpaceReadout
            from scipy.constants import hbar as HBAR

            ps_spec = spec_rs['phase_space'] if isinstance(spec_rs['phase_space'], dict) else {}
            label = spec_rs.get('field')
            label_ps = label
            traps = [f for f in fields if f.get('label') == label]
            if len(traps) != 1 or (traps[0].get('space') or {}).get('kind') != 'gaussian':
                raise ValueError('grid recapture.phase_space.field 须唯一指向一束高斯阱光')
            labels = spec_rs.get('state_labels')
            wanted = [i for i, s in enumerate(states)
                      if labels is None or s.get('label') in labels]
            if not wanted:
                raise ValueError('grid recapture.phase_space.state_labels 未匹配任何态')
            energies_for_trap = np.array([float(s['E_mhz']) for s in states])
            geo_ps, _, ops_ps = _assemble_grid_fields(
                traps, energies_for_trap - energies_for_trap.min(),
                dict(M=ext.get('M')), g, compact=False)
            field_ps, raising_ps, profile_ps = ops_ps[0]
            del field_ps
            # One potential per target state: a light field shifts different
            # internal states differently (some are anti-trapped), so sharing the
            # first target's potential would count untrappable atoms as captured.
            targets = [int(geo_ps['p_center'] * len(states) + w) for w in wanted]
            phase_space = PhaseSpaceReadout(
                g, geo_ps['diag'], raising_ps, targets, profile_ps,
                temperature_K=ps_spec.get('temperature_K', thermal or 1e-9),
                mass_kg=g['mass_kg'],
                samples=int(ps_spec.get('samples', 96)))
            phase_space_columns = np.asarray(wanted)
            phase_space_sum = np.zeros(len(t))
            phase_space_sq = np.zeros(len(t))
            readout_reports.append(dict(
                    stage='recapture',
                    # plain floats: this dict is transported to the caller
                    depth_mhz=[float(v) for v in np.atleast_1d(phase_space.depth_mhz)],
                    temperature_K=float(phase_space.temperature_K),
                    sigma_v_m_per_s=float(phase_space.sigma_v),
                    field=label, states=[states[i]['label'] for i in wanted]))
        else:
            recapture_energies, recapture = _trap_modes(
                ext['recapture'], states, fields, ext, g, t[-1], internal_initial,
                check_cancel, trap_cache, readout_reports, 'recapture')
    trap_cache.clear()
    recapture_basis = recapture if isinstance(recapture, TrapBasis) else None
    projector = recapture if isinstance(recapture, BoundSpectralProjector) else None
    recapture_rows = recapture.conj() if isinstance(recapture, np.ndarray) else None
    recapture_samples = np.zeros(n_traj) if recapture is not None else None
    phase_space_samples = np.zeros(n_traj) if phase_space is not None else None
    phase_space_k = np.zeros((n_traj, 3)) if phase_space is not None else None
    # Per-axis momentum variance from the recoils actually applied to each
    # trajectory.  This replaces the launch thermal spread, which by construction
    # could never show heating.
    recoil_var = np.zeros(n_traj) if phase_space is not None else None
    trajectory_k = np.zeros((n_traj, 3)) if phase_space is not None else None
    if projector is not None:
        recapture_bounds = np.zeros((n_traj, 2))
        recapture_order_scan = np.zeros((n_traj, len(projector.orders)))
    del recapture

    loss_count = np.zeros(len(t))
    pops_sum = np.zeros((len(t), n))
    pops_sq = np.zeros_like(pops_sum)
    if detector is not None:
        detected_sum = np.zeros(len(t))
        detected_sq = np.zeros(len(t))
    mean_sum = np.zeros((len(t), 4))
    momentum_means = np.zeros((n_traj, len(t)))
    views = {}
    psi_final = None
    psi_all = [] if ext.get('keep_psi_all') else None
    keep_final = bool(ext.get('keep_psi')) or psi_all is not None
    n_jumps = 0
    diagnostics = GridDiagnostics(g, xp, fft, bool(ext.get('external_view', True)))

    def record(amp, sample, trajectory, raw=None):
        nonlocal max_norm_error
        pops, moments, view = diagnostics.observe(amp, detector_selection)
        norm = float(pops.sum())
        # An open domain loses norm on purpose, and accumulated decay makes the
        # expectation time dependent, which this call site cannot know.  So the
        # diagnostic only applies when the norm must be exactly 1: no absorber
        # and no decay at all.
        if absorb is None and (not len(gamma) or not np.any(gamma > 0.0)):
            max_norm_error = max(max_norm_error, abs(1.0 - norm))
        ids = physical_ids if compact else slice(None)
        pops_sum[sample, ids] += pops
        pops_sq[sample, ids] += pops ** 2
        mean_sum[sample] += moments[:4]
        momentum_means[trajectory, sample] = moments[1]
        if detector is not None:
            if not np.isfinite(norm) or norm <= 0:
                raise RuntimeError('grid 探测时重构物理波函数的范数无效')
            probability = moments[4] / norm
            detected_sum[sample] += probability
            detected_sq[sample] += probability ** 2
        if view:
            if sample not in views:
                views[sample] = view
            else:
                for key, value in view.items():
                    views[sample][key] += value

        if (sample != len(t) - 1
                or (not keep_final and recapture_samples is None
                    and phase_space_samples is None)):
            return None
        amp_host = host(amp)
        if phase_space is not None:
            cols_full = phase_space_columns
            if compact:
                # physical_ids maps compact column j -> physical state index; the
                # readout labels are physical indices too, so select by membership
                # (searchsorted on label indices returns the wrong columns).
                cols = np.where(np.isin(physical_ids, cols_full))[0]
                keep = np.isin(cols_full, physical_ids)
            else:
                cols = cols_full
                keep = np.ones(len(cols_full), dtype=bool)
            # Targets outside the reachable compact layout have zero population;
            # pad so the density axis stays aligned with the per-state potentials.
            density = np.zeros((*shape, len(cols_full)))
            density[..., keep] = np.abs(amp_host[..., cols]) ** 2
            # Velocity must be read off the WHOLE state (the atom may sit in an
            # untrapped internal state), and off the GAUGE-FRAME state: the
            # compact columns are one photon block each, so each column carries
            # its own gauge shift.  Reading the collapsed ``amp`` instead loses
            # the block identity and adds the wrong shift.
            raw_host = host(raw) if raw is not None else amp_host
            # The physical state already carries the lab momentum in its phase:
            # a single pi-pulse leaves k = 14.8 /um where the analytic recoil is
            # 14.96, so the photon-block shift must NOT be added on top of it.
            spectrum = np.abs(np.fft.fftn(amp_host, axes=(0, 1, 2))) ** 2
            total = spectrum.sum()
            k_mean = []
            k_gauge_list = []
            recoil_weighted = []
            for axis_index, axis, npts in zip(range(3), 'xyz',
                                              (shape[0], shape[1], shape[2])):
                # fftfreq gives spatial FREQUENCY (cycles/um); the physics uses
                # the angular wavenumber (rad/um) = 2*pi*freq.
                freq = 2.0 * np.pi * np.fft.fftfreq(npts, d=g['d' + axis])
                axes_out = tuple(i for i in range(3) if i != axis_index)
                marginal = spectrum.sum(axis=axes_out)          # (npts, ncols)
                if total > 0:
                    k_lab = float((marginal * freq[:, None]).sum() / total)
                    k_gauge_list.append(k_lab)
                    recoil_weighted.append(0.0)
                else:
                    k_lab = 0.0
                k_mean.append(k_lab)
            if _DEBUG_K and trajectory == 0:
                print('[dbg] record: k_gauge=%s  recoil_weighted=%s  k_lab=%s  (k_max=%.1f /um)'
                      % (np.round(np.asarray(k_gauge_list), 3),
                         np.round(np.asarray(recoil_weighted), 3),
                         np.round(np.asarray(k_mean), 3),
                         np.pi / g['dx']))
            v_now = np.asarray(k_mean, dtype=float)
            phase_space_k[trajectory] = v_now
            phase_space_samples[trajectory] = phase_space.estimate(
                density, dv, velocity_k_per_um=np.asarray(v_now),
                kinetic_coefficient=g['kinetic_coefficient'])
            if _DEBUG_PS:
                phase_space_debug.append(dict(
                    traj=int(trajectory),
                    k=[float(v) for v in np.atleast_1d(v_now)],
                    rr=float(phase_space_samples[trajectory]),
                    norm=float(np.sum(density) * dv)))
        if projector is not None:
            ids_readout = physical_ids if compact else np.arange(n)
            probability, bounds, scan = projector.estimate(amp_host, ids_readout, norm)
            recapture_samples[trajectory] = probability
            recapture_bounds[trajectory] = bounds
            recapture_order_scan[trajectory] = scan
        elif recapture_basis is not None:
            ids_readout = physical_ids if compact else np.arange(n)
            coefficients = recapture_basis.overlaps(amp_host, ids_readout)
            recapture_samples[trajectory] = np.sum(np.abs(coefficients) ** 2) / norm
        elif recapture_rows is not None:
            rows = recapture_rows
            if amp.shape[-1] != n:
                rows = rows[..., ids]
            coefficients = (rows.reshape(len(rows), amp_host.size) @ amp_host.ravel()) * dv
            recapture_samples[trajectory] = np.sum(np.abs(coefficients) ** 2) / norm
        if keep_final:
            wave = np.moveaxis(amp_host, -1, 0)
            if amp.shape[-1] == n:
                return wave.copy()
            result = np.zeros((n, *shape), dtype=wave.dtype)
            result[ids] = wave
            return result
        return None

    for trajectory in range(n_traj):
        absorb_count[0] = 0
        if use_gpu:
            # Release per-trajectory temporaries before the next one starts. The
            # pool otherwise keeps 4D wavefunctions and batched eigensystem
            # buffers alive across trajectories; once the device allocation
            # spills into shared memory every step becomes many times slower,
            # and a near-full device still reports "used" without a clear sign.
            xp.get_default_memory_pool().free_all_blocks()
            xp.get_default_pinned_memory_pool().free_all_blocks()
        if fluorescence is not None:
            fluorescence.start_trajectory()
        initial = _copy(psi_initial)
        ids = initial_ids if compact else None
        if preparation is not None:
            if gibbs_state is not None:
                # Every trajectory carries the SAME Gibbs superposition; only the
                # random phases differ, and those are already baked into it.
                state, ids_g = gibbs_state
                if compact:
                    present = np.any(state != 0, axis=SPATIAL_AXES)
                    ids = ids_g[present]
                    initial = state[..., present]
                else:
                    _fill(initial, 0.0)
                    initial[..., center.start + ids_g] = state
                    ids = ids_g
            elif isinstance(preparation, TrapBasis):
                selected_mode = rng.choice(len(preparation), p=prep_probability)
                ids, mode = preparation.sample(selected_mode, dtype=np.dtype(dtype))
                if compact:
                    present = np.any(mode != 0, axis=SPATIAL_AXES)
                    ids = ids[present]
                    initial = xp.asarray(mode[..., present])
                else:
                    _fill(initial, 0.0)
                    initial[..., center.start + ids] = xp.asarray(mode)
            elif compact:
                selected_mode = rng.choice(len(preparation), p=prep_probability)
                mode = preparation[selected_mode]
                ids = np.flatnonzero(np.any(mode != 0, axis=SPATIAL_AXES))
                initial = xp.asarray(mode[..., ids], dtype=dtype)
            else:
                selected_mode = rng.choice(len(preparation), p=prep_probability)
                _fill(initial, 0.0)
                initial[..., center] = xp.asarray(preparation[selected_mode], dtype=dtype)
        elif thermal_k:
            sampled_k = rng.normal(scale=thermal_k, size=3)
            if _DEBUG_K and trajectory == 0:
                print('[dbg] thermal_k=%.4f /um  sampled_k=%s /um'
                      % (float(thermal_k), np.round(np.asarray(sampled_k), 3)))
            initial *= xp.asarray(np.exp(1j * _dot_grid(sampled_k, coordinates)),
                                  dtype=dtype)[..., None]
            if trajectory_k is not None:
                trajectory_k[trajectory] = np.asarray(sampled_k, dtype=float)
        if compact:
            set_columns(center.start + ids)
            block_steps = ()
        active_before = None
        record(physical(initial, 0.0), 0, trajectory, initial)
        if fast:
            change_gauge(initial, inverse=True)
        psi_k = fft(initial, axes=SPATIAL_AXES)
        completed = 0
        trajectory_final = None
        for lo, hi, count, sample in intervals:
            step_dt = (hi - lo) / count
            # Reuse propagators for equal step sizes despite float subtraction.
            propagator_dt = float(format(step_dt, '.14g'))
            for step in range(count):
                check_cancel()
                boundary = hi if step + 1 == count else lo + (step + 1) * step_dt
                tv = lo + (step + 0.5) * step_dt
                envs = tuple(1.0 if wf is None else float(np.asarray(wf(np.array([tv]))).flat[0])
                             for wf in waveforms)
                # A Gaussian envelope never reaches zero, so without a floor every
                # step of a long field-free flight counts as driven and misses the
                # cached uniform propagator. Treat relative values below ENV_FLOOR
                # as exactly zero: the neglected drive is bounded by ENV_FLOOR of
                # the peak coupling, and it also lets the reachability blocks and
                # the step plan see the flight as genuinely field-free.
                if ENV_FLOOR > 0.0:
                    envs = tuple(0.0 if abs(value) < ENV_FLOOR else value for value in envs)
                driven = any(envs)
                if compact:
                    active = tuple(i for i, value in enumerate(envs) if value)
                    if active != active_before:
                        if active:
                            psi_k = activate(psi_k, active)
                        else:
                            block_steps = ()
                    active_before = active
                    driven = bool(active and block_steps)
                    position_step = not fast or spatial_blocks or absorb is not None
                else:
                    position_step = not fast or absorb is not None or any(
                        value and profile is not None for value, profile in zip(envs, profiles))
                kick = half_kick(propagator_dt)
                t_phase = _time.perf_counter() if _DEBUG_TIMING else 0.0
                psi_k *= kick
                if not driven:
                    psi_k *= internal_phase(propagator_dt)
                    if _DEBUG_TIMING:
                        t_phase = mark('kick+phase', t_phase)
                    if absorb is not None:
                        # No field is active, so the step never leaves k space and
                        # the layer would be skipped otherwise.
                        absorb_count[0] += 1
                        if absorb_count[0] % absorb_every == 0:
                            psi_k = apply_absorb(psi_k, propagator_dt * absorb_every)
                            if _DEBUG_TIMING:
                                t_phase = mark('absorb', t_phase)
                elif position_step:
                    psi_x = ifft(psi_k, axes=SPATIAL_AXES)
                    if not fast:
                        change_gauge(psi_x, inverse=True)
                    psi_x = propagate_local(psi_x, envs, propagator_dt)
                    if absorb is not None:
                        # driven step: the layer must act here too, otherwise the
                        # escape rate would depend on whether a field is on.
                        absorb_count[0] += 1
                        if absorb_count[0] % absorb_every == 0:
                            damp = absorb_step(propagator_dt * absorb_every)
                            lost = xp.sum(xp.abs(psi_x) ** 2 * (1.0 - xp.abs(damp) ** 2)) * dv
                            absorbed_norm[0] = absorbed_norm[0] + lost
                            psi_x *= damp
                        if _DEBUG_TIMING:
                            t_phase = mark('absorb', t_phase)
                    if not fast:
                        change_gauge(psi_x)
                    psi_k = fft(psi_x, axes=SPATIAL_AXES)
                else:
                    psi_k = propagate_local(psi_k, envs, propagator_dt)
                if ext.get('debug_pop') and compact:
                    columns_probe = np.asarray(ext['debug_pop'], dtype=int)
                    norms = xp.sum(xp.abs(psi_k) ** 2, axis=SPATIAL_AXES)
                    print('[debug_pop] t=%.1f tv=%.1f ns  envs=%s  %s'
                          % (boundary, tv, [round(float(v), 5) for v in envs],
                             [round(float(norms[i]), 8) for i in columns_probe]),
                          flush=True)
                psi_k *= kick
                del kick
                is_sample = sample is not None and step + 1 == count
                if is_sample or channels:
                    psi_x = ifft(psi_k, axes=SPATIAL_AXES)
                    if fast:
                        change_gauge(psi_x)
                    amp = physical(psi_x, boundary)
                    if channels:
                        scale, projected, target, recoil2 = dissipate(amp, boundary, step_dt)
                        n_jumps += int(scale is None)
                        if recoil_var is not None:
                            recoil_var[trajectory] += recoil2
                        if scale is not None:
                            apply_decay(psi_k, scale)
                            if is_sample:
                                # The same scale multiplies every Sambe contribution
                                # to a given physical internal state.
                                amp *= scale[physical_ids] if compact else scale
                        elif target is None:
                            loss_count[np.searchsorted(t, boundary):] += 1
                            psi_k = None
                            break
                        elif compact:
                            set_columns(np.array([center.start + target]))
                            psi_x = projected[..., None]
                            block_steps = ()
                            active_before = None
                        else:
                            _fill(psi_x, 0.0)
                            psi_x[..., center.start + target] = projected
                    if is_sample:
                        if channels and scale is None:
                            amp = physical(psi_x, boundary)
                        if _DEBUG_TIMING:
                            print('[timing] traj %d  steps=%d  %s'
                                  % (trajectory, len(t),
                                     {k: round(v, 3) for k, v in prof.items()}),
                                  flush=True)
                        trajectory_final = record(amp, sample, trajectory, psi_x)
                    if channels and scale is None:
                        if fast:
                            change_gauge(psi_x, inverse=True)
                        psi_k = fft(psi_x, axes=SPATIAL_AXES)
                    del amp
                completed += 1
                if progress_arr is not None and len(progress_arr) > 1:
                    progress_arr[0] = (trajectory + completed / n_steps) / n_traj
            if psi_k is None:
                break
        if progress_arr is not None and len(progress_arr) > 1:
            progress_arr[0] = (trajectory + 1) / n_traj
        if fluorescence is not None:
            fluorescence.finish_trajectory()
        if keep_final:
            if trajectory_final is None:
                trajectory_final = np.zeros((n, *shape), dtype=np.dtype(dtype))
            psi_final = trajectory_final
            if psi_all is not None:
                psi_all.append(trajectory_final)

    pops = pops_sum / n_traj
    mean = mean_sum / n_traj
    pops_err = np.sqrt(np.maximum(pops_sq / n_traj - pops ** 2, 0.0) / n_traj)
    external_view = None
    if views:
        frames = list(range(len(t)))
        keys = dict(slice='sl', slice_yz='sl_yz', slice_xy='sl_xy',
                    kperp='kperp', rho_z='rz', rho_x='rx', rho_y='ry',
                    kz_marg='kz_marg', z2='z2', x2='x2', y2='y2',
                    kz_m='kz_m', kx_m='kx_m', ky_m='ky_m',
                    kz_v='kz_v', kx_v='kx_v', ky_v='ky_v')
        external_view = {out: np.asarray([views[i][key] if i in views
                                          else np.zeros_like(views[0][key])
                                          for i in frames]) / n_traj
                         for out, key in keys.items()}
        external_view.update(frame_index=np.asarray(frames),
                             kperp_edges=diagnostics.kperp_edges,
                             axes=dict(x=x, y=y, z=z, kx=g['kx'], ky=g['ky'],
                                       kz=np.fft.fftshift(g['kz'])),
                             note='位置切片为沿第三轴积分的密度投影')
    if max_norm_error > 1e-3:
        warnings.append('[grid] 重构物理态的最大范数误差 %.3g；请检查光子阶数、网格和时间步收敛'
                        % max_norm_error)
    dt_report = max((hi - lo) / steps for lo, hi, steps, _ in intervals)
    log('[grid] 3D %dx%dx%d P=%d dim=%d M=%s dt<=%.4g ns 轨迹=%d 跳跃=%d %.3fs'
        % (nx, ny, nz, P, dim, geo['Ms'], dt_report, n_traj, n_jumps,
           time.perf_counter() - start))
    trap_result = {}
    if prep_energies is not None:
        trap_result.update(preparation_energies_mhz=prep_energies,
                           preparation_probabilities=prep_probability)
    if phase_space_samples is not None:
        trap_result.update(
            recapture_probability=float(phase_space_samples.mean()),
            recapture_stderr=(float(phase_space_samples.std(ddof=1) / np.sqrt(n_traj))
                              if n_traj > 1 else None),
            recapture_energies_mhz=None,
            recapture_time_ns=float(t[-1]),
            recapture_phase_space=dict(
                # plain floats: the result has to survive a JSON-ish transport
                depth_mhz=[float(v) for v in np.atleast_1d(phase_space.depth_mhz)],
                temperature_K=float(phase_space.temperature_K),
                sigma_v_m_per_s=float(phase_space.sigma_v),
                method='phase_space'))
        # No separate "ensemble" estimate: it re-derived the free-flight external
        # evolution from the mean spread instead of reading the state, and it could
        # not represent target occupations or a per-state potential.  The
        # per-trajectory value above is a functional of psi, so that is the number.
        # Mean lab momentum of the ensemble: used for the drift check and to
        # verify the momentum channel against an analytic photon recoil.
        trap_result.update(recapture_mean_k_per_um=[
            float(v) for v in phase_space_k.mean(axis=0)])
        # Norm removed by the absorbing layer: an open domain means this is
        # escaped population, and it must not be silently missing from the books.
        trap_result.update(recapture_sigma_v_um_per_ns=[
            float(v) for v in (np.sqrt(np.maximum(phase_space_k.var(axis=0), 0.0))
                               * (HBAR / g['mass_kg']) * 1e3)])
    # Escaped norm, reported regardless of the readout choice: an open domain
    # means this is real loss and must not be silently missing from the books.
    _lost = absorbed_norm[0]
    if hasattr(_lost, 'get'):
        _lost = _lost.get()
    trap_result.update(absorbed_fraction=float(_lost))
    if _DEBUG_PS and phase_space_debug:
        trap_result.update(recapture_phase_space_debug=phase_space_debug)
    if recapture_samples is not None:
        trap_result.update(recapture_probability=float(recapture_samples.mean()),
                           recapture_stderr=float(recapture_samples.std(ddof=1) / np.sqrt(n_traj))
                           if n_traj > 1 else None,
                           recapture_energies_mhz=recapture_energies,
                           recapture_time_ns=float(t[-1]))
        if projector is not None:
            trap_result['recapture_projection'] = projector.report(
                trap_result['recapture_probability'], recapture_bounds, recapture_order_scan)
    if detector is not None:
        detection = detected_sum / n_traj
        variance = np.maximum(detected_sq / n_traj - detection ** 2, 0.0)
        trap_result['detector'] = dict(
            probability=detection,
            stderr=np.sqrt(variance / (n_traj - 1)) if n_traj > 1 else None)
    if fluorescence is not None:
        trap_result['fluorescence'] = fluorescence.result()
    if calibrated_readout is not None:
        if calibrated_readout.source == 'recapture':
            probability = trap_result['recapture_probability']
            stderr = trap_result['recapture_stderr']
        else:
            probability = trap_result['detector']['probability']
            stderr = trap_result['detector']['stderr']
        trap_result['calibrated_readout'] = calibrated_readout.evaluate(probability, stderr)
    return dict(t=t, pops=pops, states=states, method='grid', backend='grid-3d-sambe',
                loss=loss_count / n_traj, psi_phys=psi_final, psi_all=psi_all,
                **trap_result,
                external_view=external_view, warnings=warnings, pops_err=pops_err,
                observables=dict(z_mean_um=mean[:, 0], k_mean_per_um=mean[:, 1],
                                 k_var_per_um2=mean[:, 2], k2_mean_per_um2=mean[:, 3],
                                 k_ens_mean_per_um=momentum_means.mean(axis=0),
                                 k_ens_var_per_um2=momentum_means.var(axis=0),
                                 internal_norm=pops.sum(axis=1)),
                error_report=dict(dim=dim, n_xyz=list(shape), n_blocks=P,
                                  Ms=geo['Ms'], n_waves=len(waveforms), dt_ns=dt_report,
                                  n_steps=n_steps, n_traj=n_traj, n_jumps=n_jumps,
                                  profile_bins=None, mass_kg=g['mass_kg'],
                                  max_physical_norm_error=max_norm_error,
                                  gpu=use_gpu, momentum_gauge=fast,
                                  **(dict(torch=xp.report()) if torch_backend else {}),
                                  **(dict(eigh=dict(dtype=str(np.dtype(eigh_dtype)),
                                                    batch_max=batch_max,
                                                    batch_mb=float(batch_mb))
                                           ) if (eigh_option != 'complex128' or batch_max != 256
                                                 or float(batch_mb) != 8.0) else {}),
                                  **(dict(bound_readout=readout_reports) if readout_reports else {}),
                                  **(dict(subspace='exact', max_active_channels=max_channels,
                                          max_block_dim=max(1, max_block),
                                          layout_builds=layout_changes) if compact else {})))
