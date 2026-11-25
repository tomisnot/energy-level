"""Harmonic (analytic) trap initial state.

The prepared state is the trap's thermal Gibbs state.  Solving it as a bound-mode
problem is exact but costs a shift-invert eigensolve per run.  Near the focus the
Gaussian beam is very close to a harmonic well (hbar*omega << k_B T here), so the
same state can be written analytically:

    omega_perp = sqrt(4 U0 / (m w0^2))        transverse
    omega_z    = sqrt(2 U0 / (m zR^2))        axial (Gaussian-beam divergence)
    sigma_a    = sqrt(hbar/(2 m omega_a)) * sqrt(2<nbar>+1)

This is an APPROXIMATION and EL requires it to be declared: the caller must emit
a warning and record the choice, so nobody mistakes it for an exact preparation.
"""
import numpy as np

HBAR = 1.054571817e-34
KB = 1.380649e-23
H = 6.62607015e-34


def trap_harmonic_state(*, depth_mhz, waist_um, wavelength_nm, mass_kg, temperature_K):
    """Return (sigma_um per axis, nbar per axis, omega_hz per axis)."""
    depth = float(depth_mhz)
    if not np.isfinite(depth) or depth <= 0.0:
        raise ValueError('grid 谐波初态需要正的阱深')
    waist = float(waist_um) * 1e-6
    wl = float(wavelength_nm) * 1e-9
    temperature = float(temperature_K)
    if not np.isfinite(temperature) or temperature < 0.0:
        raise ValueError('grid 谐波初态需要非负温度')
    u0 = depth * H * 1e6                     # MHz -> J
    zr = np.pi * waist ** 2 / wl
    omega_perp = np.sqrt(4.0 * u0 / (float(mass_kg) * waist ** 2))
    omega_z = np.sqrt(2.0 * u0 / (float(mass_kg) * zr ** 2))
    omega = np.array([omega_perp, omega_perp, omega_z])
    nbar = 1.0 / np.expm1(HBAR * omega / (KB * temperature)) if temperature > 0 else 0.0
    nbar = np.broadcast_to(nbar, (3,)).astype(float)
    sigma = np.sqrt(HBAR / (2.0 * float(mass_kg) * omega)) * np.sqrt(2.0 * nbar + 1.0)
    return sigma * 1e6, nbar, omega
