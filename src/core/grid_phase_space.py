"""Classical phase-space capture readout, one potential per target state.

The reference model evaluates ``E = 1/2 m v^2 + U(r) < 0`` per atom.  The grid has
no per-atom (r, v), so the same inequality is evaluated as an expectation over
each trajectory's density:

    P_traj = sum_s sum_r |psi_s(r)|^2 dv * P(|v| < v_th_s(r))
    v_th_s(r) = sqrt(-2 U_s(r) / m)

``U_s(r)`` is **per internal state**: the eigenvalue of the local operator

    H_local = diag + amplitude * profile(r) * raising

adiabatically connected to that state's own bare level.  This matters because a
given light field shifts different internal states differently — some are
trapped, some are anti-trapped — so sharing one state's potential across all
targets would silently count untrappable atoms as captured.  The light shift is
also nonlinear in the field, so the shift is tabulated as a function of the
profile and interpolated on the grid.
"""
from functools import cached_property, lru_cache

import numpy as np
from scipy.constants import c
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.special import gammainc

HBAR = 1.054571817e-34
KB = 1.380649e-23


def build_capture_field(cache, states, trap):
    """Compile an independently specified capture beam with the run's atom."""
    from .field_build import build_fields_exact
    from .waveforms import POLS, SquareEnv, Wave

    if 'intensity' in trap or not {'intensity_mwcm2', 'wavelength_nm'} <= trap.keys():
        raise ValueError('recapture.trap 需要 intensity_mwcm2 与 wavelength_nm')
    intensity, wavelength, waist = map(float, (trap['intensity_mwcm2'], trap['wavelength_nm'],
                                               trap.get('waist_um', 1.)))
    if not np.all(np.isfinite([intensity, wavelength, waist])) or min(intensity, wavelength, waist) <= 0.:
        raise ValueError('recapture.trap 的光强、波长和腰斑须为有限正数')
    pol = trap.get('pol', '椭圆偏')
    if pol not in POLS:
        raise ValueError('recapture.trap.pol 须为 %s 之一' % ', '.join(POLS))
    space = dict(kind='gaussian', w0_um=waist)
    for key in ('direction', 'origin_um', 'phase_rad'):
        if key in trap:
            space[key] = trap[key]
    wave = Wave('trap', c * 1e3 / wavelength, SquareEnv(-1e12, 0., fall_start_ns=1e12),
                pol=pol, intensity_mwcm2=intensity,
                elliptical=trap.get('elliptical'), space=space)
    compiled = build_fields_exact(cache, states, [wave])
    if not compiled:
        raise ValueError('重捕获阱在当前基组中没有偶极耦合')
    return compiled[0]


def capture_field(states, fields, spec):
    """Select the named or independently compiled Gaussian beam."""
    if '_compiled_trap' in spec:
        return spec['_compiled_trap']
    if spec.get('trap') is not None:
        from .protocol import make_cache

        trap = spec['trap']
        return build_capture_field(make_cache(trap.get('atom', 'Rubidium87')), states, trap)
    matches = [field for field in fields if field.get('label') == spec.get('field')]
    if len(matches) != 1 or (matches[0].get('space') or {}).get('kind') != 'gaussian':
        raise ValueError('recapture.field 须唯一指向一束高斯阱光')
    return matches[0]


def _trap_components(coupling):
    interaction = coupling + coupling.getH()
    interaction.eliminate_zeros()
    _, groups = connected_components(interaction.astype(bool), directed=False)
    return interaction, groups


def _solve_shift_tables(diagonal, coupling, targets, table):
    """Track all target branches using one eigensystem per connected block."""
    interaction, groups = _trap_components(coupling)
    targets = np.asarray(targets, dtype=int)
    target_groups = groups[targets]
    shifts = np.zeros((len(targets), len(table)))
    for group in np.unique(target_groups):
        columns = np.flatnonzero(groups == group)
        rows = np.flatnonzero(target_groups == group)
        local = columns.searchsorted(targets[rows])
        block = interaction[columns][:, columns].toarray()
        if not np.any(block.imag):
            block = block.real
        bare = np.diag(diagonal[columns])
        for i, value in enumerate(table):
            if value != 0.:
                energies, vectors = np.linalg.eigh(bare + float(value) * block)
                branches = np.argmax(np.abs(vectors[local]) ** 2, axis=1)
                shifts[rows, i] = energies[branches] - diagonal[targets[rows]]
    return shifts


@lru_cache(maxsize=8)
def _cached_shift_tables(diagonal, row, col, data, targets, table):
    diagonal = np.frombuffer(diagonal, dtype=np.float64)
    coupling = csr_matrix((np.frombuffer(data, dtype=np.complex128),
                           np.frombuffer(col, dtype=np.int32), np.frombuffer(row, dtype=np.int32)),
                          shape=(len(diagonal), len(diagonal)))
    return _solve_shift_tables(diagonal, coupling, targets, table)


def _shift_tables(diagonal, coupling, targets, table):
    """Reuse the trap spectrum when its Hamiltonian and sample amplitudes match."""
    coupling = csr_matrix(coupling, dtype=np.complex128)
    key_bytes = (diagonal.nbytes + coupling.indptr.nbytes + coupling.indices.nbytes
                 + coupling.data.nbytes + 8 * (1 + len(targets)) * len(table))
    if key_bytes > 4 * 1024**2:
        return _solve_shift_tables(diagonal, coupling, targets, table)
    return _cached_shift_tables(
        diagonal.tobytes(), coupling.indptr.astype(np.int32, copy=False).tobytes(),
        coupling.indices.astype(np.int32, copy=False).tobytes(), coupling.data.tobytes(),
        tuple(targets), tuple(table)).copy()


def _shift_table(diagonal, coupling, target, table):
    return _shift_tables(diagonal, coupling, [target], table)[0]


def derive_depth_mhz(diagonal, raising, target):
    """Depth at full field: one eigh of the local operator at profile = 1."""
    diagonal = np.asarray(diagonal, dtype=float)
    shift = _shift_table(diagonal, raising, target, [1.0])[0]
    return float(-shift)


class TrapShiftTables:
    """Compute central-column shifts lazily using their full trap components."""

    def __init__(self, diagonal, raising, targets, samples):
        self.diagonal = np.asarray(diagonal, dtype=float)
        self.raising = csr_matrix(raising, dtype=np.complex128)
        self.targets = np.asarray(targets, dtype=int)
        self.amplitudes = np.linspace(0., 1., max(int(samples), 8))
        _, self.groups = _trap_components(self.raising)
        self.target_groups = self.groups[self.targets]
        self._shifts = {}

    def depth(self, state, profile):
        if state not in self._shifts:
            group = self.target_groups[state]
            columns = np.flatnonzero(self.groups == group)
            states = np.flatnonzero(self.target_groups == group)
            shifts = _shift_tables(
                self.diagonal[columns], self.raising[columns][:, columns],
                columns.searchsorted(self.targets[states]), self.amplitudes)
            self._shifts.update(zip(states, shifts))
        curve = self._shifts[state]
        focus = float(max(-curve[-1], 0.))
        if np.all(curve >= 0.):
            return focus, None
        return focus, _depth_on_grid(profile, self.amplitudes, curve)


def _depth_on_grid(profile, amplitudes, shifts):
    depth = np.interp(profile, amplitudes, shifts)
    np.negative(depth, out=depth)
    return np.maximum(depth, 0., out=depth)


def thermal_acceptance(depth_mhz, temperature_K):
    if not temperature_K:
        return (depth_mhz > 0.).astype(float)
    depth_j = depth_mhz * 6.62607015e-34 * 1e6
    return gammainc(1.5, depth_j / (KB * temperature_K))


class PhaseSpaceReadout:
    def __init__(self, grid, diagonal, raising, targets, profile, *,
                 temperature_K, mass_kg, samples=96):
        diagonal = np.asarray(diagonal, dtype=float)
        if np.shape(raising) != (len(diagonal), len(diagonal)):
            raise ValueError('grid phase_space 需要通道数与对角元一致')
        temperature = float(temperature_K)
        if not np.isfinite(temperature) or temperature < 0.0:
            raise ValueError('grid recapture.phase_space 需要非负温度')
        self.targets = [int(t) for t in np.atleast_1d(targets)]
        if not self.targets:
            raise ValueError('grid recapture.phase_space 至少需要一个目标态')

        table = np.linspace(0.0, 1.0, max(int(samples), 8))
        self.profile_table = table
        self.shift_tables = _shift_tables(diagonal, raising, self.targets, table)
        # depth_mhz: value at the focus, per target state (negative shift -> positive depth)
        self.depth_mhz = np.maximum(-self.shift_tables[:, -1], 0.0)
        if not np.any(self.depth_mhz > 0.0):
            raise ValueError('grid recapture.phase_space 未能从哈密顿量导出正的阱深')

        # The light shift depends on |E|^2, so take the magnitude: casting the
        # complex profile to real would discard its phase and make the potential
        # depend on an arbitrary carrier phase.
        profile_mag = np.abs(np.asarray(profile, dtype=complex))
        # Per-state, per-point depth in MHz: same units as kinetic_coefficient*k^2.
        # Trailing state axis so it broadcasts against per-state densities.
        self.depth_per_point_mhz = np.empty((*profile_mag.shape, len(self.targets)))
        for i, shifts in enumerate(self.shift_tables):
            self.depth_per_point_mhz[..., i] = _depth_on_grid(profile_mag, table, shifts)
        self.sigma_v = np.sqrt(KB * temperature / float(mass_kg))
        self.temperature_K = temperature

    @cached_property
    def acceptance(self):
        """Thermal response used by the acceptance criterion."""
        return thermal_acceptance(self.depth_per_point_mhz, self.temperature_K)

    def estimate(self, densities, dv, velocity_k_per_um=None, kinetic_coefficient=None):
        """Capture fraction.

        ``densities`` has a trailing internal-state axis aligned with ``targets``.
        With ``velocity_k_per_um`` the test is the reference model's sharp one:
        this trajectory has that velocity, so a point counts when
        ``k^2 * kc <= depth_s(r)``.  Without it the thermal acceptance is used
        (ensemble, not per trajectory) — that assumes r and v are independent,
        which free flight violates, so prefer the sharp form.
        """
        densities = np.asarray(densities)
        if densities.shape[-1] != self.depth_per_point_mhz.shape[-1]:
            raise ValueError('grid phase_space 的密度列数与目标态数不一致')
        if velocity_k_per_um is not None:
            if kinetic_coefficient is None:
                raise ValueError('grid phase_space 锐判据需要 kinetic_coefficient')
            k2 = float(np.sum(np.square(np.asarray(velocity_k_per_um, dtype=float))))
            energy = k2 * float(kinetic_coefficient)
            # strict: a point with K = 0 and U = 0 is unbound, so require K < depth
            mask = energy < self.depth_per_point_mhz
            return float(np.sum(densities * mask) * dv)
        mask = self.acceptance
        return float(np.sum(densities * mask) * dv)


def ensemble_capture(*, depth_mhz, waist_um, wavelength_nm, sigma0_um, sigma_v_um_per_ns,
                     time_ns, mass_kg, samples=20000, seed=0):
    """Low-noise RR from the ensemble's moments, not from a handful of trajectories.

    The external state of a single atom after free flight is a Gaussian in phase
    space: positions r0 ~ N(0, sigma0) and velocities v ~ N(0, sigma_v) are
    independent, so r = r0 + v*t is correlated with v.  Evaluating the capture
    test on a few thousand (r0, v) pairs resolves the few-percent tail that eight
    quantum trajectories cannot (they carry a ~0.05 statistical floor).

    Returns (probability, standard_error).
    """
    depth_j = float(depth_mhz) * 6.62607015e-34 * 1e6
    if not np.isfinite(depth_j) or depth_j <= 0.0:
        raise ValueError('ensemble_capture 需要正的阱深')
    waist = float(waist_um)
    zr = np.pi * (waist * 1e-6) ** 2 / (float(wavelength_nm) * 1e-9) * 1e6   # um
    sigma0 = np.asarray(sigma0_um, dtype=float)
    sigma_v = np.asarray(sigma_v_um_per_ns, dtype=float)
    mass = float(mass_kg)
    if np.any(sigma0 <= 0) or np.any(sigma_v < 0):
        raise ValueError('ensemble_capture 需要正的初始宽度')

    rng = np.random.default_rng(int(seed))
    n = int(samples)
    r0 = rng.normal(scale=sigma0, size=(n, 3))
    v = rng.normal(scale=sigma_v, size=(n, 3))
    r = r0 + v * float(time_ns)
    x, y, z = r[:, 0], r[:, 1], r[:, 2]
    q = 1.0 + (z / zr) ** 2
    # um/ns -> m/s: 1 um/ns = 1e3 m/s
    kinetic = 0.5 * mass * (v * 1e3) ** 2
    potential = -depth_j / q * np.exp(-2.0 * (x * x + y * y) / (waist ** 2 * q))
    bound = (kinetic.sum(axis=1) + potential) < 0.0
    p = float(bound.mean())
    return p, float(np.sqrt(max(p * (1.0 - p), 0.0) / n))
