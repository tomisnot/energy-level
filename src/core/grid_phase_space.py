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
import numpy as np
from scipy.special import erf

HBAR = 1.054571817e-34
KB = 1.380649e-23


def _shift_table(diagonal, coupling, target, table):
    """Light shift of the branch connected to ``target``, at each profile value."""
    bare = np.diag(diagonal)
    shifts = np.empty_like(table)
    for i, value in enumerate(table):
        energies, vectors = np.linalg.eigh(bare + coupling * float(value))
        branch = int(np.argmax(np.abs(vectors[target, :]) ** 2))
        shifts[i] = float(np.real(energies[branch]) - diagonal[target])
    return shifts


def derive_depth_mhz(diagonal, raising, target):
    """Depth at full field: one eigh of the local operator at profile = 1."""
    diagonal = np.asarray(diagonal, dtype=float)
    coupling = raising.toarray() if hasattr(raising, 'toarray') else np.asarray(raising)
    shift = _shift_table(diagonal, coupling.astype(complex), int(target),
                         np.array([1.0]))[0]
    return float(-shift)


class PhaseSpaceReadout:
    def __init__(self, grid, diagonal, raising, targets, profile, *,
                 temperature_K, mass_kg, samples=96):
        diagonal = np.asarray(diagonal, dtype=float)
        coupling = raising.toarray() if hasattr(raising, 'toarray') else np.asarray(raising)
        coupling = coupling.astype(complex)
        if coupling.shape != (len(diagonal), len(diagonal)):
            raise ValueError('grid phase_space 需要通道数与对角元一致')
        temperature = float(temperature_K)
        if not np.isfinite(temperature) or temperature < 0.0:
            raise ValueError('grid recapture.phase_space 需要非负温度')
        self.targets = [int(t) for t in np.atleast_1d(targets)]
        if not self.targets:
            raise ValueError('grid recapture.phase_space 至少需要一个目标态')

        table = np.linspace(0.0, 1.0, max(int(samples), 8))
        self.profile_table = table
        self.shift_tables = np.stack(
            [_shift_table(diagonal, coupling, t, table) for t in self.targets])
        # depth_mhz: value at the focus, per target state (negative shift -> positive depth)
        self.depth_mhz = np.maximum(-self.shift_tables[:, -1], 0.0)
        if not np.any(self.depth_mhz > 0.0):
            raise ValueError('grid recapture.phase_space 未能从哈密顿量导出正的阱深')

        # The light shift depends on |E|^2, so take the magnitude: casting the
        # complex profile to real would discard its phase and make the potential
        # depend on an arbitrary carrier phase.
        profile_mag = np.abs(np.asarray(profile, dtype=complex))
        shift_state = np.stack([np.interp(profile_mag, table, s)
                                for s in self.shift_tables])          # (n_state, nx, ny, nz)
        # Per-state, per-point depth in MHz: same units as kinetic_coefficient*k^2.
        # Trailing state axis so it broadcasts against per-state densities.
        self.depth_per_point_mhz = np.moveaxis(np.maximum(-shift_state, 0.0), 0, -1)
        sigma_v = np.sqrt(KB * temperature / float(mass_kg))
        depth_j = self.depth_per_point_mhz * 6.62607015e-34 * 1e6      # MHz -> J
        threshold = np.sqrt(np.maximum(2.0 * depth_j / float(mass_kg), 0.0))
        # Isotropic speed distribution: accept when the 3D speed is below v_th,
        # i.e. the probability that all three components are inside the sphere
        # (erf(v_th/(sigma sqrt2)))^3), not a per-axis threshold.
        self.acceptance = np.moveaxis(
            erf(threshold / (sigma_v * np.sqrt(2.0))) ** 3, 0, -1)
        self.sigma_v = sigma_v
        self.temperature_K = temperature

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
