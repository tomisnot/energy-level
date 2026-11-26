"""三维网格的几何与场轮廓（从 grid 引擎抽出的纯函数）。

这里只放**不依赖引擎状态**的东西：网格构造、光束方向/相位参考、空间轮廓、
吸收层速率、时间分段。引擎本身在 `src/core/grid2/`（生产）与 `archive/`（历史）。
"""
import numpy as np
from scipy.constants import c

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

def _dot_grid(vector, coordinates):
    x, y, z = coordinates
    return (vector[0] * x[:, None, None] + vector[1] * y[None, :, None]
            + vector[2] * z[None, None, :])

def wave_k(w):
    """Carrier wave number in rad/µm for frequency in MHz."""
    return 2.0 * np.pi * float(w['omega_L_mhz']) / c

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
