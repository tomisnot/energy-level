# -*- coding: utf-8 -*-
"""单原子三维外态。Sambe 光场、FFT 动能和逐轨迹辐射跳跃。"""
from functools import lru_cache, partial

import numpy as np
import scipy.sparse as sp
from scipy import fft as sfft
from scipy.constants import c, h, k

from .evolve_util import CONV, as_vector
from .sambe import _m_analytic, photon_geometry


SPATIAL_AXES = (0, 1, 2)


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
                x=x, y=y, z=z, kx=kx, ky=ky, kz=kz, kin3=kin3, kinetic_coefficient=kin, mass_kg=mass)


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


def _assemble_grid_fields(fields, energies, ext, g):
    groups_by_frequency = {}
    for field in fields:
        groups_by_frequency.setdefault(float(field['omega_L_mhz']), []).append(field)
    groups = [dict(omega_mhz=freq, As=[f.get('A_plus', f['A']) for f in members])
              for freq, members in groups_by_frequency.items()]
    order = ext.get('M')
    if order is None:
        order = _m_analytic(groups, 1e-6, energies)
    elif np.isscalar(order):
        order = [int(order)] * len(groups)
    else:
        order = [int(m) for m in order]
    if any(m < 1 for m in order):
        raise ValueError('dynamic.external.M 须至少为 1')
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
            plus = sp.kron(raising, 0.5 * field.get('A_plus', field['A'])).toarray()
            profile = field_profile(field, g, reference_k=reference_k)
            if np.ndim(profile) == 0:
                plus = plus * profile
                profile = None
            ops.append((field, plus.astype(complex), profile))
    return geo, np.repeat(block_shift, n, axis=0), ops


def _decay_channels(decays, states, temperature):
    def magnetic_projection(state):
        if state.get('mI') is not None:
            return float(state['mj']) + float(state['mI'])
        return float(state.get('m', 0.0))

    gamma = np.zeros(len(states))
    channels = []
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
            channels.append((source, target, rate, 0, 0.0))
            continue
        frequency = abs(float(states[source]['E_mhz']) - float(states[target]['E_mhz']))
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
        channels.append((source, target, emission, q, -recoil))
        if nb:
            absorption = rate * nb
            gamma[target] += absorption
            channels.append((target, source, absorption, -q, recoil))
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
    """Keep sample times and known envelope edges on step boundaries."""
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


def _trap_modes(spec, states, fields, external, grid, tv, initial, check_cancel, cache):
    from .grid_bound import bound_modes, laboratory_modes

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
    geo, shift, ops = _assemble_grid_fields(
        traps, energies - energies.min(), dict(M=order), grid)
    tolerance = float(spec.get('edge_tolerance', 0.01))
    if not np.isfinite(tolerance) or not 0.0 < tolerance < 1.0:
        raise ValueError('grid edge_tolerance 须在 (0,1) 内')
    amplitude = float(spec.get('amplitude', 1.0))
    center = geo['p_center'] * len(states)
    eigenvalues = []
    eigenvectors = []
    for idx in indices:
        max_modes = int(spec.get('max_modes', 64))
        key = (traps[0]['label'], idx, amplitude, max_modes, tolerance)
        if key not in cache:
            cache[key] = bound_modes(
                grid, geo, shift, ops, center + idx, amplitude,
                max_modes=max_modes, edge_tolerance=tolerance,
                check_cancel=check_cancel, fft_workers=external.get('fft_workers'))
        levels, modes = cache[key]
        eigenvalues.extend((energies[idx] - energies[indices[0]]) + levels)
        eigenvectors.append(modes)
    modes = laboratory_modes(np.concatenate(eigenvectors), geo, shift, grid, tv, len(states))
    return np.asarray(eigenvalues), modes


def evolve_grid(states, fields, psi0, t_grid, *,
                external=None, decays=None, progress_arr=None, log=None,
                cancel=None, **kw):
    """Evolve one atom with p²/2m, its internal Hamiltonian, and -d·E(R,t)."""
    import time

    log = log or (lambda *a: None)
    start = time.perf_counter()
    t = np.asarray(t_grid, float)
    if (t.ndim != 1 or len(t) < 2 or not np.all(np.isfinite(t))
            or t[0] != 0.0 or np.any(np.diff(t) <= 0.0)):
        raise ValueError('grid 时间点须从 0 开始、有限且严格递增（至少两点）')
    fields = list(fields or [])
    ext = dict(external or {})
    g = grid_from_spec(ext)
    nx, ny, nz = shape = tuple(g['n' + a] for a in 'xyz')
    x, y, z = coordinates = tuple(g[a] for a in 'xyz')
    dv = g['dv']
    n = len(states)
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
        active_fields, energies - energies.min(), propagation_options, g)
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

    xp = np
    if ext.get('gpu'):
        try:
            import cupy
            if cupy.cuda.runtime.getDeviceCount() == 0:
                raise RuntimeError('无 CUDA 设备')
            xp = cupy
        except Exception as exc:
            warnings.append('[grid] CUDA 不可用（%s），回落 CPU' % exc)
    use_gpu = xp is not np
    dtype = xp.complex64 if ext.get('single_precision', use_gpu) else xp.complex128
    fast = not ext.get('force_slow')
    host = xp.asnumpy if use_gpu else np.asarray
    workers = ext.get('fft_workers')
    fft = xp.fft.fftn if use_gpu else partial(sfft.fftn, workers=workers)
    ifft = xp.fft.ifftn if use_gpu else partial(sfft.ifftn, workers=workers)

    # In the momentum gauge each photon block has its own vector recoil.
    # Keep the spatial gauge separable to avoid an extra dense 4D array.
    gauge = [
        xp.asarray(np.exp(1j * axis[:, None] * shift[None, :, ai]), dtype=dtype)
        for ai, axis in enumerate(coordinates) if np.any(shift[:, ai])
    ]
    gauge_axes = [ai for ai in range(3) if np.any(shift[:, ai])]

    def change_gauge(psi, inverse=False):
        for ai, phase in zip(gauge_axes, gauge):
            if inverse:
                phase = phase.conj()
            dims = [1, 1, 1, dim]
            dims[ai] = shape[ai]
            psi *= phase.reshape(dims)
        return psi

    kinetic = g['kin3'][..., None]
    if fast:
        kinetic = g['kinetic_coefficient'] * sum(
            (g['k' + axis].reshape(dims) + shift[:, ai]) ** 2
            for ai, (axis, dims) in enumerate(zip('xyz', [
                (nx, 1, 1, 1), (1, ny, 1, 1), (1, 1, nz, 1)])))
    kinetic = xp.asarray(kinetic)
    matrix = xp.asarray(np.diag(geo['diag']), dtype=xp.complex128)
    waves = []
    for field, plus, profile in ops:
        flat_profile = None
        if profile is not None:
            flat_profile = xp.asarray(np.broadcast_to(profile, shape).ravel())
        plus = xp.asarray(plus)
        waves.append((field['waveform'], plus, plus.conj().T, flat_profile))

    @lru_cache(maxsize=2)
    def half_kick(dt):
        return xp.exp((-0.5j * CONV * dt) * kinetic).astype(dtype)

    @lru_cache(maxsize=2)
    def internal_phase(dt):
        return xp.asarray(np.exp(-1j * CONV * dt * geo['diag']), dtype=dtype)

    def local_unitary(H, dt):
        energy, vectors = xp.linalg.eigh(H)
        return ((vectors * xp.exp(-1j * CONV * dt * energy)[..., None, :])
                @ vectors.conj().swapaxes(-1, -2)).astype(dtype)

    @lru_cache(maxsize=8)
    def uniform_step(envs, dt):
        H = matrix.copy()
        for value, (_, plus, minus, profile) in zip(envs, waves):
            if value and profile is None:
                H += value * (plus + minus)
        return local_unitary(H, dt)

    previous_local_key = None
    cached_local = None
    # Keep at most one spatial propagator, and only for a repeated plateau.
    cache_bytes = np.prod(shape) * dim ** 2 * np.dtype(dtype).itemsize
    cache_spatial = cache_bytes <= 128 * 1024 ** 2

    def local_step(psi, envs, dt):
        nonlocal previous_local_key, cached_local
        local = [(value, plus, minus, profile)
                 for value, (_, plus, minus, profile) in zip(envs, waves)
                 if value and profile is not None]
        if not local:
            return psi @ uniform_step(envs, dt).T
        flat = xp.ascontiguousarray(psi).reshape(-1, dim)
        key = (envs, dt)
        repeated = key == previous_local_key
        previous_local_key = key
        if repeated and cached_local is not None:
            return (cached_local @ flat[..., None]).reshape((*shape, dim))
        cached_local = None
        if repeated and cache_spatial:
            available = xp.cuda.runtime.memGetInfo()[0] if use_gpu else 4 * cache_bytes
            if cache_bytes <= available // 4:
                cached_local = xp.empty((len(flat), dim, dim), dtype=dtype)
        H0 = matrix.copy()
        for value, (_, plus, minus, profile) in zip(envs, waves):
            if value and profile is None:
                H0 += value * (plus + minus)
        # Bound the temporary eigensystem arrays, independent of grid size.
        batch = max(1, min(256, (8 * 1024 ** 2) // (16 * dim * dim)))
        for lo in range(0, len(flat), batch):
            hi = min(lo + batch, len(flat))
            H = xp.broadcast_to(H0, (hi - lo, dim, dim)).copy()
            for value, plus, minus, profile in local:
                field = value * profile[lo:hi, None, None]
                H += field * plus + field.conj() * minus
            column = flat[lo:hi, :, None]
            if cached_local is not None:
                W = local_unitary(H, dt)
                cached_local[lo:hi] = W
                updated = W @ column
            else:
                energy, vectors = xp.linalg.eigh(H)
                phased = (vectors.conj().swapaxes(-1, -2) @ column)
                phased *= xp.exp(-1j * CONV * dt * energy)[..., None]
                updated = vectors @ phased
            flat[lo:hi] = updated[..., 0]
        return flat.reshape((*shape, dim))

    def physical(psi_x, tv):
        blocks = psi_x.reshape((*shape, P, n))
        if P == 1:
            return blocks[..., 0, :]
        # photon_geometry gives nphase in rad/ns already.
        phase = xp.asarray(np.exp(-1j * nphase * tv), dtype=dtype)
        return xp.einsum('p,xyzpi->xyzi', phase, blocks)

    def check_cancel():
        if ((cancel is not None and cancel.is_set())
                or (progress_arr is not None and len(progress_arr) > 1 and progress_arr[1])):
            raise RuntimeError('cancelled')

    dt_max = float(ext.get('dt_ns', 0.05))
    if not np.isfinite(dt_max) or dt_max <= 0.0:
        raise ValueError('dynamic.external.dt_ns 须为有限正数')
    n_traj = max(1, int(ext.get('n_traj') or 1))
    rng = np.random.default_rng(int(ext.get('seed') or 0))
    temperature = float(ext.get('bbr_temperature_K') or 0.0)
    if not np.isfinite(temperature) or temperature < 0.0:
        raise ValueError('bbr_temperature_K 须为有限非负数')
    gamma, channels = _decay_channels(decays or [], states, temperature)
    intervals = _time_segments(t, active_fields, dt_max, merge_free=not channels)
    n_steps = sum(item[2] for item in intervals)
    if len(gamma) and gamma.max() * dt_max * 1e-3 > 0.1:
        warnings.append('[grid] 最大 Γ dt > 0.1；每步只允许一次跳跃，请检查 dt 收敛')
    if any(abs(ch[4]) >= nyquist.min() for ch in channels):
        warnings.append('[grid] 自发/热辐射反冲可能超出 FFT Nyquist 范围')
    gamma_step = xp.asarray(gamma)
    sources = np.array([ch[0] for ch in channels], int)
    fractions = np.array([ch[2] / gamma[ch[0]] for ch in channels])
    max_norm_error = 0.0

    def dissipate(psi_x, tv, dt):
        nonlocal max_norm_error
        amp = physical(psi_x, tv)
        populations = host(xp.sum(xp.abs(amp) ** 2, axis=SPATIAL_AXES,
                                  dtype=xp.float64)) * dv
        norm = float(populations.sum())
        if not np.isfinite(norm) or norm <= 0.0:
            raise RuntimeError('grid 重构的物理波函数范数无效')
        max_norm_error = max(max_norm_error, abs(1.0 - norm))
        lost = populations * -np.expm1(-1e-3 * gamma * dt)
        weights = lost[sources] * fractions
        total = weights.sum()
        if rng.random() * norm >= total:
            survival = norm - total
            scale = xp.exp(-0.5e-3 * dt * gamma_step) / np.sqrt(survival)
            psi_x.reshape((*shape, P, n))[:] *= scale
            return psi_x, scale
        source, target, _, q, recoil = channels[rng.choice(len(channels), p=weights / total)]
        if target is None:
            return None, None
        # Apply the jump to the reconstructed physical state, discarding every
        # other component. The central photon sector has unit reconstruction phase.
        projected = amp[..., source].copy() / np.sqrt(populations[source])
        if recoil:
            vector = recoil * _recoil_direction(q, rng)
            projected *= xp.asarray(np.exp(1j * _dot_grid(vector, coordinates)), dtype=dtype)
        psi_x.fill(0.0)
        psi_x[..., center.start + target] = projected
        return psi_x, None

    internal_initial = as_vector(states, psi0)
    sigma = np.array([float(ext.get('sigma_' + a + '_um',
                                   ext.get('sigma_z_um', 1.0))) for a in 'xyz'])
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
    trap_cache = {}
    if prep_spec is not None:
        prep_energies, preparation = _trap_modes(
            prep_spec, states, fields, ext, g, 0.0, internal_initial, check_cancel, trap_cache)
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
    elif thermal:
        from scipy.constants import hbar
        thermal_k = np.sqrt(g['mass_kg'] * k * thermal) / hbar * 1e-6
        warnings.append('[grid] thermal_K 使用自由高斯包加热速度抽样，未制备光镊热态')
    recapture = None
    recapture_energies = None
    if ext.get('recapture') is not None:
        recapture_energies, recapture = _trap_modes(
            ext['recapture'], states, fields, ext, g, t[-1], internal_initial, check_cancel, trap_cache)
    trap_cache.clear()
    recapture_rows = None
    recapture_samples = None
    if recapture is not None:
        recapture_rows = recapture.reshape((len(recapture), np.prod(shape) * n)).conj()
        recapture_samples = np.zeros(n_traj)


    def _ext_view(rho, spec, kx, ky, kz, zz, dvv):
        """三维密度/谱 → 切片 + 三条空间边缘 + 动量边缘与二阶矩。

        切片沿 y 求和（等价于投影，图上要写"沿 y 积分"）；动量同理只留边缘。
        """
        rz = rho.sum(axis=(0, 1, 2)) * dvv          # (nz,)
        rx = rho.sum(axis=(0, 1, 3)) * dvv          # (nx,)
        ry = rho.sum(axis=(0, 2, 3)) * dvv          # (ny,)
        sl = rho.sum(axis=(0, 2)).T * dvv           # (nz, nx)：行=z，列=x（沿 y 求和）
        sl_yz = rho.sum(axis=(0, 1)).T * dvv        # (nz, ny)：沿 x 求和
        sl_xy = rho.sum(axis=(0, 3)).T * dvv        # (ny, nx)：沿 z 求和
        sz2 = float((rz * zz ** 2).sum())
        sx2 = float((rx * x ** 2).sum())
        sy2 = float((ry * y ** 2).sum())
        tot = max(float(spec.sum()), 1e-30)
        # fftfreq 的顺序是 0,+,…,−；时空图的行必须按 k 单调，所以移位一次
        kzm = np.fft.fftshift(spec.sum(axis=(0, 1)) / tot)   # (nkz,)：归一化分布
        kxm = spec.sum(axis=(1, 2)) / tot           # (nkx,)，同样归一化
        kym = spec.sum(axis=(0, 2)) / tot           # (nky,)
        kz = np.fft.fftshift(kz)
        kz0 = float((kzm * kz).sum())               # 边缘已归一化，不再除 tot
        kx0 = float((kxm * kx).sum())
        ky0 = float((kym * ky).sum())
        # 横向动量分布：把 (kx,ky) 平面按 |k⊥| 装桶（圆柱对称时的自然合并）
        rho_k = spec.sum(axis=2) / tot              # (nkx, nky)，归一化
        kp = np.sqrt(kx[:, None] ** 2 + ky[None, :] ** 2)
        edges = np.linspace(0.0, float(kp.max()) if kp.size else 1.0, 25)
        idx = np.clip(np.digitize(kp.ravel(), edges) - 1, 0, len(edges) - 2)
        kperp = np.bincount(idx, weights=rho_k.ravel(), minlength=len(edges) - 1)
        return dict(rz=rz, rx=rx, ry=ry, sl=sl, sl_yz=sl_yz, sl_xy=sl_xy, kz_marg=kzm,
                    z2=np.array(sz2), x2=np.array(sx2), y2=np.array(sy2),
                    kz_m=np.array(kz0), kx_m=np.array(kx0), ky_m=np.array(ky0),
                    kz_v=np.array(float((kzm * (kz - kz0) ** 2).sum())),
                    kx_v=np.array(float((kxm * (kx - kx0) ** 2).sum())),
                    ky_v=np.array(float((kym * (ky - ky0) ** 2).sum())),
                    kperp=kperp, kperp_edges=(edges[:-1] + edges[1:]) / 2.0)

    loss_count = np.zeros(len(t))
    pops_sum = np.zeros((len(t), n))
    pops_sq = np.zeros_like(pops_sum)
    mean_sum = np.zeros((len(t), 4))
    momentum_means = np.zeros((n_traj, len(t)))
    views = {}
    psi_final = None
    psi_all = [] if ext.get('keep_psi_all') else None
    keep_final = bool(ext.get('keep_psi')) or psi_all is not None
    n_jumps = 0
    k2 = sum(axis ** 2 for axis in np.ix_(g['kx'], g['ky'], g['kz']))
    momenta = (g['kx'], g['ky'], g['kz'])
    keep_view = bool(ext.get('external_view', True))

    def record(amp, sample, trajectory):
        nonlocal max_norm_error
        a = np.moveaxis(host(amp), -1, 0)
        rho = np.abs(a) ** 2
        pops = rho.sum(axis=(1, 2, 3)) * dv
        max_norm_error = max(max_norm_error, abs(1.0 - float(pops.sum())))
        pops_sum[sample] += pops
        pops_sq[sample] += pops ** 2
        transformed = sfft.fftn(a, axes=(1, 2, 3), workers=workers)
        spec = (np.abs(transformed) ** 2).sum(axis=0)
        marginal = spec.sum(axis=(0, 1))
        kz_mean = float(marginal @ g['kz'] / marginal.sum())
        kz_var = float(marginal @ (g['kz'] - kz_mean) ** 2 / marginal.sum())
        mean_sum[sample] += ((rho * z).sum() * dv, kz_mean, kz_var,
                             (spec * k2).sum() / spec.sum())
        momentum_means[trajectory, sample] = kz_mean
        if recapture_rows is not None and sample == len(t) - 1:
            coefficients = (recapture_rows @ np.moveaxis(a, 0, -1).ravel()) * dv
            recapture_samples[trajectory] = np.sum(np.abs(coefficients) ** 2) / pops.sum()
        if keep_view:
            current = _ext_view(rho, spec, *momenta, z, dv)
            if sample not in views:
                views[sample] = current
            else:
                for key in current.keys() - {'kperp_edges'}:
                    views[sample][key] += current[key]
        return a.copy() if keep_final and sample == len(t) - 1 else None

    for trajectory in range(n_traj):
        initial = psi_initial.copy()
        if preparation is not None:
            initial.fill(0.0)
            selected_mode = rng.choice(len(preparation), p=prep_probability)
            initial[..., center] = xp.asarray(preparation[selected_mode], dtype=dtype)
        elif thermal_k:
            sampled_k = rng.normal(scale=thermal_k, size=3)
            initial *= xp.asarray(np.exp(1j * _dot_grid(sampled_k, coordinates)),
                                  dtype=dtype)[..., None]
        record(physical(initial, 0.0), 0, trajectory)
        if fast:
            change_gauge(initial, inverse=True)
        psi_k = fft(initial, axes=SPATIAL_AXES)
        completed = 0
        trajectory_final = None
        for lo, hi, count, sample in intervals:
            step_dt = (hi - lo) / count
            # Reuse propagators for equal step sizes despite float subtraction.
            propagator_dt = float(format(step_dt, '.14g'))
            kick = half_kick(propagator_dt)
            for step in range(count):
                check_cancel()
                boundary = hi if step + 1 == count else lo + (step + 1) * step_dt
                tv = lo + (step + 0.5) * step_dt
                envs = tuple(1.0 if wf is None else float(np.asarray(wf(np.array([tv]))).flat[0])
                             for wf, *_ in waves)
                position_step = not fast or any(
                    value and wave[3] is not None for value, wave in zip(envs, waves))
                psi_k *= kick
                if not any(envs):
                    psi_k *= internal_phase(propagator_dt)
                elif position_step:
                    psi_x = ifft(psi_k, axes=SPATIAL_AXES)
                    if not fast:
                        change_gauge(psi_x, inverse=True)
                    psi_x = local_step(psi_x, envs, propagator_dt)
                    if not fast:
                        change_gauge(psi_x)
                    psi_k = fft(psi_x, axes=SPATIAL_AXES)
                else:
                    psi_k = psi_k @ uniform_step(envs, propagator_dt).T
                psi_k *= kick
                is_sample = sample is not None and step + 1 == count
                if is_sample or channels:
                    psi_x = ifft(psi_k, axes=SPATIAL_AXES)
                    if fast:
                        change_gauge(psi_x)
                    if channels:
                        psi_x, scale = dissipate(psi_x, boundary, step_dt)
                        n_jumps += int(scale is None)
                    if psi_x is None:
                        loss_count[np.searchsorted(t, boundary):] += 1
                        psi_k = None
                        break
                    if is_sample:
                        trajectory_final = record(physical(psi_x, boundary),
                                                  sample, trajectory)
                    if channels:
                        if scale is not None:
                            psi_k.reshape((*shape, P, n))[:] *= scale
                        else:
                            if fast:
                                change_gauge(psi_x, inverse=True)
                            psi_k = fft(psi_x, axes=SPATIAL_AXES)
                completed += 1
                if progress_arr is not None and len(progress_arr) > 1:
                    progress_arr[0] = (trajectory + completed / n_steps) / n_traj
            if psi_k is None:
                break
        if progress_arr is not None and len(progress_arr) > 1:
            progress_arr[0] = (trajectory + 1) / n_traj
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
                             kperp_edges=views[frames[0]]['kperp_edges'],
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
    if recapture_samples is not None:
        trap_result.update(recapture_probability=float(recapture_samples.mean()),
                           recapture_stderr=float(recapture_samples.std(ddof=1) / np.sqrt(n_traj))
                           if n_traj > 1 else None,
                           recapture_energies_mhz=recapture_energies,
                           recapture_time_ns=float(t[-1]))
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
                                  Ms=geo['Ms'], n_waves=len(waves), dt_ns=dt_report,
                                  n_steps=n_steps, n_traj=n_traj, n_jumps=n_jumps,
                                  profile_bins=None, mass_kg=g['mass_kg'],
                                  max_physical_norm_error=max_norm_error,
                                  gpu=use_gpu, momentum_gauge=fast))
