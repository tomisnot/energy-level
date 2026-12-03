"""三维网格的几何与场轮廓（从 grid 引擎抽出的纯函数）。

这里只放**不依赖引擎状态**的东西：网格构造、光束方向/相位参考、空间轮廓、
吸收层速率、时间分段。引擎本身在 `src/core/grid2/`（生产）与 `archive/`（历史）。
"""
from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.constants import c, hbar, k as kb

from .evolve_util import CONV

SPATIAL_AXES = (0, 1, 2)


def reject_retired_geometry(spec):
    retired = {'n_z', 'z_min_um', 'z_max_um', 'x_max_um', 'y_max_um', 'sigma_z_um',
               'sigma_y_um', 'sigma_x_um', 'x0_um', 'y0_um', 'z0_um', 'k0_per_um',
               'absorber_frac', 'absorber_optical_depth', 'absorber_ref_mm_s', 'local_dt_ns'}
    used = spec.keys() & retired
    if used:
        raise ValueError('已移除的空间配置：%s。请用均一或三轴的盒、波包和吸收层参数'
                         % ', '.join(sorted(used)))


def kinetic_axis(kinetic_coefficient, k, recoil):
    """Axis energy in MHz for the mode momentum plus a column's recoil."""
    return kinetic_coefficient * (k[:, None] + recoil[None, :])**2


def gravity_acceleration(value):
    """A signed laboratory acceleration vector, in m/s²."""
    if value is None:
        return np.zeros(3)
    acceleration = np.asarray(value, dtype=float)
    if acceleration.shape != (3,) or not np.all(np.isfinite(acceleration)):
        raise ValueError('dynamic.external.gravity_m_s2 须为有限的 [gx, gy, gz]')
    return acceleration


def frozen_unitary(hamiltonian, dt_ns):
    """Exponentiate one or more Hermitian local matrices in MHz."""
    import torch

    energy, vectors = torch.linalg.eigh(hamiltonian)
    phase = torch.exp(-1j * (CONV * dt_ns) * energy)
    vectors = vectors.to(phase.dtype)
    return (vectors * phase.unsqueeze(-2)) @ vectors.mH


def gaussian_ensemble(spec, count, mass_kg, temperature, *, widths=None):
    """Widths, centre and sampled mean momenta of a freely specified packet."""
    if widths is None:
        widths = spec.get('sigma_um', 1.)
    widths = np.asarray(widths, float)
    if widths.ndim == 0:
        widths = np.full(3, widths)
    centre = np.asarray(spec.get('center_um', [0., 0., 0.]), float)
    momentum = np.asarray(spec.get('k0_xyz_per_um', [0., 0., 0.]), float)
    if (widths.shape != (3,) or centre.shape != (3,) or momentum.shape != (3,)
            or not np.all(np.isfinite([widths, centre, momentum])) or np.any(widths <= 0.)):
        raise ValueError('高斯初态需要有限的三轴位置、正宽度和初动量')
    if not np.isfinite(temperature) or temperature < 0.:
        raise ValueError('thermal_K 须为有限非负数')
    momenta = np.tile(momentum, (count, 1))
    if temperature:
        sigma_k = np.sqrt(mass_kg * kb * temperature) / hbar * 1e-6
        rng = np.random.default_rng(int(spec.get('seed') or 0))
        momenta += rng.normal(scale=sigma_k, size=momenta.shape)
    return widths, centre, momenta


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

def _dot_grid(vector, coordinates):
    x, y, z = coordinates
    return (vector[0] * x[:, None, None] + vector[1] * y[None, :, None]
            + vector[2] * z[None, None, :])

def wave_k(w):
    """Carrier wave number in rad/µm for frequency in MHz."""
    return 2.0 * np.pi * float(w['omega_L_mhz']) / c

def grid_from_spec(spec, *, dense_kinetic=True):
    """三维 FFT 网格，坐标单位 µm。"""
    from scipy.constants import atomic_mass, h
    s = dict(spec or {})
    reject_retired_geometry(s)
    sizes = np.asarray(s.get('n_xyz', 64))
    if sizes.ndim == 0:
        sizes = np.full(3, sizes)
    if (sizes.shape != (3,) or sizes.dtype.kind not in 'iu'
            or np.any(sizes < 8) or np.any(sizes % 2)):
        raise ValueError('空间网格点数须为一个偶数或三个偶数，且每维至少 8 点')
    ns = [int(size) for size in sizes]
    nx, ny, nz = ns
    bounds = np.asarray(s.get('box_um', [-25., 25.]), float)
    if bounds.shape == (2,):
        bounds = np.tile(bounds, (3, 1))
    if (bounds.shape != (3, 2) or not np.all(np.isfinite(bounds))
            or np.any(bounds[:, 0] >= bounds[:, 1])):
        raise ValueError('external.box_um 须为 [min,max] 或分别给 x/y/z 三对边界')
    dx, dy, dz = steps = (bounds[:, 1] - bounds[:, 0]) / ns
    x, y, z = (lo + step * np.arange(n) for lo, step, n in zip(bounds[:, 0], steps, ns))
    kx = 2.0 * np.pi * np.fft.fftfreq(nx, d=dx)
    ky = 2.0 * np.pi * np.fft.fftfreq(ny, d=dy)
    kz = 2.0 * np.pi * np.fft.fftfreq(nz, d=dz)
    mass = float(s.get('mass_kg', 86.909180527 * atomic_mass))
    if not np.isfinite(mass) or mass <= 0.:
        raise ValueError('external.mass_kg 须为有限正数')
    kin = (hbar * 1e6) ** 2 / (2.0 * mass) / h / 1e6
    grid = dict(nx=nx, ny=ny, nz=nz, dx=dx, dy=dy, dz=dz, dv=dx * dy * dz,
                x=x, y=y, z=z, kx=kx, ky=ky, kz=kz, kinetic_coefficient=kin, mass_kg=mass)
    if dense_kinetic:
        grid['kin3'] = kin * (kx[:, None, None]**2 + ky[None, :, None]**2 + kz[None, None, :]**2)
    return grid

def absorber_axes(g, spec):
    """Three additive absorber rates (1/ns), or None.

    The FFT grid is periodic, so an atom that leaves the box comes back in on the
    other side and would be judged "still trapped".  A quadratic absorbing layer
    near each wall makes the domain open, which is what the experiment does.

    Each wall uses a layer of the specified fraction of the half-axis.
    The speed sets the amplitude e-folding for one constant-velocity crossing.
    """
    layer = (spec or {}).get('absorber')
    if layer is None:
        return None
    if not isinstance(layer, dict) or 'fraction' not in layer or layer.keys() - {'fraction', 'speed_mm_s'}:
        raise ValueError('external.absorber 须设 fraction，可另设 speed_mm_s')
    frac = float(layer['fraction'])
    speed = float(layer.get('speed_mm_s', 240.))
    if not 0.0 < frac < 1.0:
        raise ValueError('external.absorber.fraction 须在 (0,1)')
    if not np.isfinite(speed) or speed <= 0.:
        raise ValueError('external.absorber.speed_mm_s 须为有限正数')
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
        scale = 3.0 * speed * 1e-6 / max(width, 1e-12)  # mm/s -> µm/ns
        rate.append(np.where(dist > start,
                             scale * ((dist - start) / width) ** 2, 0.0))
    if any(not np.all(np.isfinite(axis)) or np.any(axis < 0.) for axis in rate):
        raise ValueError('吸收层速率须为有限非负数')
    return tuple(rate)


def absorber_layer(g, spec):
    """Dense representation of the sum of the three absorber rates."""
    rate = absorber_axes(g, spec)
    if rate is None:
        return None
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

@dataclass(frozen=True)
class SampledProfile:
    """Sample a smooth grid profile while keeping its plane-wave factors exact."""

    sample: Callable
    phase_factors: tuple


def field_profile(w, g, reference_k=None, *, structured=False):
    """Complex field in the momentum gauge, optionally as factors and grid samples."""
    space = w.get('space') or {}
    direction, origin, origin_phase = spatial_geometry(space)
    kk = wave_k(w)
    if not np.isfinite(kk) or kk <= 0.0:
        raise ValueError('grid 场载频须为正数')
    coordinates = tuple(g[a] for a in 'xyz')
    vector = kk * direction
    residual = vector if reference_k is None else vector - reference_k
    phase = origin_phase - vector @ origin
    kind = space.get('kind', 'uniform')
    if kind == 'uniform' and not np.any(residual):
        return np.exp(1j * phase)
    if kind not in ('uniform', 'gaussian'):
        raise ValueError('grid 场的空间分布须为 uniform 或 gaussian')
    if structured:
        varying = np.flatnonzero(residual)
        anchor = varying[0] if varying.size else 0
        factors = tuple(np.exp(1j * (k * axis + (phase if i == anchor else 0.)))
                        if k or (i == anchor and phase) else None
                        for i, (k, axis) in enumerate(zip(residual, coordinates)))
        if kind == 'uniform':
            return factors
    else:
        if np.any(residual):
            phase = phase + _dot_grid(residual, coordinates)
        phase = np.exp(1j * phase)
        if kind == 'uniform':
            return phase

    waist = float(space.get('w0_um') or 0.0)
    if not np.isfinite(waist) or waist <= 0.0:
        raise ValueError('gaussian 场需要有限的 space.w0_um > 0')
    x, y, z = (axis - center for axis, center in zip(coordinates, origin))
    waist2 = waist * waist
    rayleigh = kk * waist2 / 2.0

    def sample(i, j, k):
        rx, ry, rz = x[i], y[j], z[k]
        axial = direction[0] * rx + direction[1] * ry + direction[2] * rz
        rho2 = np.maximum(rx**2 + ry**2 + rz**2 - axial**2, 0.)
        q = 1. + 1j * axial / rayleigh
        return np.exp(-rho2 / (waist2 * q)) / q

    if structured:
        return SampledProfile(sample, factors)
    return phase * sample(*np.ix_(*(np.arange(len(axis)) for axis in coordinates)))

DEFAULT_SPATIAL_DT_NS = 0.05


def _time_segments(t, fields, dt, *, merge_free=False, include_samples=True):
    """Keep sample times and known envelope edges on step boundaries.

    ``dt`` may be a fixed limit or a function of the interval endpoints.
    ``merge_free`` collapses a field-free segment into ONE step, which is exact
    for the pure kinetic kick.  It is NOT exact once an absorbing layer is
    active (that term is position dependent), so the caller must disable the
    merge whenever the absorber is on -- otherwise the escape rate depends
    on the output sample count.
    """
    cuts = set(t) if include_samples else {t[0], t[-1]}
    for field in fields:
        cuts.update(edge for edge in field.get('edges_ns', ()) if t[0] < edge < t[-1])
    intervals = []
    output = {tv: i for i, tv in enumerate(t)}
    ordered = sorted(cuts)
    for lo, hi in zip(ordered[:-1], ordered[1:]):
        limit = dt(lo, hi) if callable(dt) else dt
        steps = (1 if merge_free and not fields
                 else max(1, int(np.ceil((hi - lo) / limit - 1e-12))))
        intervals.append((lo, hi, steps, output.get(hi)))
    return intervals
