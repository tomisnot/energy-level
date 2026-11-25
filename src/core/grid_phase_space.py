"""Classical phase-space capture readout, potential derived from the Hamiltonian.

The reference model evaluates  E = 1/2 m v^2 + U(r) < 0  per atom.  The grid has
no per-atom (r, v), so the same inequality is evaluated as an expectation over
the trajectory density:

    P_traj = sum_r  |psi(r)|^2 dv * P_thermal(|v| < v_th(r))
    v_th(r) = sqrt(-2 U(r) / m)

``U(r)`` is **not** an input.  It is the eigenvalue of the local operator

    H_local = diag + amplitude * profile(r) * raising

adiabatically connected to the bare target level, minus that bare level.  Because
the light shift is nonlinear in the field (Omega^2/Delta, not proportional to the
intensity profile), the shift is tabulated once as a function of the profile and
interpolated on the grid.  The tabulated focus value reproduces EL's static
Floquet number in 实验参数.md to 5e-4 MHz, which is the acceptance test.
"""
import numpy as np
from scipy.special import erf


def derive_depth_mhz(diagonal, raising, target):
    """Depth at full field: one eigh of the local operator at profile = 1."""
    diagonal = np.asarray(diagonal, dtype=float)
    coupling = raising.toarray() if hasattr(raising, 'toarray') else np.asarray(raising)
    energies, vectors = np.linalg.eigh(np.diag(diagonal) + coupling.astype(complex))
    branch = int(np.argmax(np.abs(vectors[target, :]) ** 2))
    return float(-(np.real(energies[branch]) - diagonal[target]))


class PhaseSpaceReadout:
    def __init__(self, grid, diagonal, raising, target, profile, *,
                 temperature_K, mass_kg, samples=96):
        diagonal = np.asarray(diagonal, dtype=float)
        coupling = raising.toarray() if hasattr(raising, 'toarray') else np.asarray(raising)
        coupling = coupling.astype(complex)
        if coupling.shape != (len(diagonal), len(diagonal)):
            raise ValueError('grid phase_space 需要通道数与对角元一致')
        temperature = float(temperature_K)
        if not np.isfinite(temperature) or temperature < 0.0:
            raise ValueError('grid recapture.phase_space 需要非负温度')

        # Light shift as a function of the field profile, from one batched eigh.
        table = np.linspace(0.0, 1.0, max(int(samples), 8))
        shifts = np.empty_like(table)
        bare = np.diag(diagonal)
        for i, value in enumerate(table):
            local = bare + coupling * float(value)
            energies, vectors = np.linalg.eigh(local)
            branch = int(np.argmax(np.abs(vectors[target, :]) ** 2))
            shifts[i] = float(np.real(energies[branch]) - diagonal[target])
        self.shift_table = shifts
        self.profile_table = table
        self.depth_mhz = float(-shifts[-1])          # value at the focus
        if not np.isfinite(self.depth_mhz) or self.depth_mhz <= 0.0:
            raise ValueError('grid recapture.phase_space 未能从哈密顿量导出正的阱深')

        shift_mhz = np.interp(np.asarray(profile, dtype=float), table, shifts)
        depth_j = -shift_mhz * 6.62607015e-34 * 1e6   # MHz -> J, U <= 0
        sigma_v = np.sqrt(1.380649e-23 * temperature / float(mass_kg))
        threshold = np.sqrt(np.maximum(2.0 * depth_j / float(mass_kg), 0.0))
        # Same units as ``kinetic_coefficient * k^2`` (MHz), not joules: comparing
        # MHz against J silently made the mask false everywhere.
        self.depth_per_point_mhz = np.maximum(-shift_mhz, 0.0)
        self.acceptance = erf(threshold / (sigma_v * np.sqrt(2.0))) ** 3
        self.sigma_v = sigma_v
        self.temperature_K = temperature

    def estimate(self, density, dv, velocity_k_per_um=None, kinetic_coefficient=None):
        """Capture fraction.

        With ``velocity_k_per_um`` the test is the reference model's sharp one:
        this trajectory has that velocity, so a point r counts when
        ``k^2 < -U(r)/kinetic_coefficient``.  Averaging the sharp test over
        trajectories reproduces the thermal distribution; using the thermal
        factor per trajectory instead would count the velocity spread twice.
        Without a velocity the thermal factor is used (ensemble, not per
        trajectory) — that assumes r and v are independent, which free flight
        violates, so prefer the sharp form.
        """
        if velocity_k_per_um is not None:
            if kinetic_coefficient is None:
                raise ValueError('grid phase_space 锐判据需要 kinetic_coefficient')
            k2 = float(np.sum(np.square(np.asarray(velocity_k_per_um, dtype=float))))
            mask = k2 * float(kinetic_coefficient) <= self.depth_per_point_mhz
            return float(np.sum(np.asarray(density) * mask) * dv)
        return float(np.sum(np.asarray(density) * self.acceptance) * dv)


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
    import numpy as np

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
