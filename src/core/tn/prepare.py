"""Rank-one initial wave packets and TN's separable thermal preparation."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
from scipy.constants import h, hbar, k as kb
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import nnls
from scipy.special import ndtri
from scipy.stats import qmc

from src.core.grid_geometry import gaussian_ensemble, grid_from_spec, spatial_geometry

from . import tn


@dataclass(frozen=True)
class Preparation:
    sigma: np.ndarray
    center: np.ndarray
    momentum: np.ndarray
    report: dict

    def __len__(self):
        return len(self.sigma)

    def cores(self, section, axes, internal):
        """Build a batch in the central Sambe block."""
        device = axes[0].device
        result = []
        for i, x in enumerate(axes):
            sigma = torch.as_tensor(self.sigma[section, i], device=device)
            center = torch.as_tensor(self.center[section, i], device=device)
            momentum = torch.as_tensor(self.momentum[section, i], device=device)
            exponent = -0.25 * ((x - center[:, None]) / sigma[:, None]).square()
            envelope = torch.exp(exponent - exponent.amax(dim=1, keepdim=True))
            wave = envelope * torch.exp(1j * momentum[:, None] * x)
            wave = wave / torch.linalg.vector_norm(wave, dim=1, keepdim=True)
            result.append(wave[:, None, :, None])
        c = torch.as_tensor(internal, dtype=tn.COMPLEX, device=device)
        result.append(c[None, None, :, None].expand(result[0].shape[0], 1, -1, 1))
        return tn.fft(result)


def grid_and_temperature(ext, n_xyz):
    """Resolve the explicit or temperature-derived spatial grid."""
    temperature = float(ext.get('thermal_K', 0.))
    if not np.isfinite(temperature) or temperature < 0.:
        raise ValueError('tn 制备温度须有限且非负')
    if n_xyz is not None:
        return grid_from_spec(dict(ext, n_xyz=n_xyz), dense_kinetic=False), temperature, {}
    if temperature == 0.:
        return grid_from_spec(ext, dense_kinetic=False), temperature, {}
    coarse = grid_from_spec(dict(ext, n_xyz=8), dense_kinetic=False)
    sigma_k = np.sqrt(coarse['mass_kg'] * kb * temperature) / hbar * 1e-6
    nyquist_sigma = float(ext.get('nyquist_sigma', 3.))
    if not np.isfinite(nyquist_sigma) or nyquist_sigma <= 0.:
        raise ValueError('tn nyquist_sigma 须有限且为正')
    step = np.pi / (nyquist_sigma * sigma_k)
    points = [max(8, 2 * int(np.ceil(4 * coarse['d' + a] / step))) for a in 'xyz']
    grid = grid_from_spec(dict(ext, n_xyz=points), dense_kinetic=False)
    return grid, temperature, dict(n_xyz=dict(value=points, sigma_k_per_um=float(sigma_k)))


def _thermal_axis(half, kinetic_coefficient, axial, depth, waist, rayleigh, temperature):
    """Thermal density on a one-dimensional cut of the specified Gaussian trap."""
    x = np.linspace(-2.5 * half, 2.5 * half, 4096)
    dx = x[1] - x[0]
    if axial:
        potential = -depth / (1. + (x / rayleigh)**2)
    else:
        potential = -depth * np.exp(-2 * (x / waist)**2)
    kinetic = kinetic_coefficient / dx**2
    diagonal = potential + 2 * kinetic
    off_diagonal = np.full(len(x) - 1, -kinetic)
    energies, eigenvectors = eigh_tridiagonal(
        diagonal, off_diagonal, select='v', select_range=(-depth - kinetic, 0.))
    bound = energies < 0.
    if not np.any(bound):
        raise ValueError('tn 制备阱的%s切片无束缚模' % ('轴向' if axial else '径向'))
    energies = energies[bound]
    weights = (np.exp(-(energies - energies[0]) * (h * 1e6 / (kb * temperature)))
               if temperature > 0. else np.equal(energies, energies[0]).astype(float))
    density = (eigenvectors[:, bound]**2) @ (weights / weights.sum()) / dx
    inside = np.abs(x) <= half
    mass = float(np.sum(density[inside]) * dx)
    return x, np.where(inside, density / mass, 0.), int(bound.sum()), max(0., 1. - mass)


def _fit_axis(x, density, tolerance):
    """Greedily fit a positive Gaussian mixture against the normalized density."""
    dx = x[1] - x[0]
    sigma = np.sqrt(np.dot(x*x, density) * dx)
    widths = np.repeat(sigma * np.linspace(0.45, 2.2, 9), 81)
    centers = np.tile(np.linspace(-3.2 * sigma, 3.2 * sigma, 81), 9)
    dictionary = np.exp(-0.5 * ((x[:, None] - centers) / widths)**2)
    dictionary /= dictionary.sum(axis=0) * dx
    gram = dictionary.T @ dictionary
    overlap = dictionary.T @ density
    selected, coefficients = [], np.empty(0)
    best = None
    for _ in range(64):
        score = overlap - gram[:, selected] @ coefficients
        score[selected] = -np.inf
        selected.append(int(np.argmax(score)))
        coefficients, _ = nnls(dictionary[:, selected], density)
        weights = coefficients / coefficients.sum()
        residual = float(np.abs(dictionary[:, selected] @ weights - density).sum() * dx)
        if best is None or residual < best[0]:
            best = residual, centers[selected].copy(), widths[selected].copy(), weights.copy()
        if residual <= tolerance:
            break
    error, center, width, weights = best
    keep = weights > 0.
    return center[keep], width[keep], weights[keep], error


@lru_cache(maxsize=32)
def _axis_mixture(half, kinetic, axial, depth, waist, rayleigh, temperature, tolerance):
    """Reuse only the deterministic fit. Trajectory draws belong to the preparation."""
    x, density, bound, tail = _thermal_axis(half, kinetic, axial, depth, waist, rayleigh, temperature)
    return (*_fit_axis(x, density, tolerance), bound, tail)


def resolve(ext, spec, grid, temperature):
    """Build Gaussian parameters once, keeping the same trajectories on both devices."""
    count = ext.get('n_traj', 1 if spec is None else 800)
    sigma_k = np.sqrt(grid['mass_kg'] * kb * temperature) / hbar * 1e-6
    if spec is None:
        widths, centre, momentum = gaussian_ensemble(ext, count, grid['mass_kg'], temperature)
        return Preparation(np.tile(widths, (count, 1)), np.tile(centre, (count, 1)), momentum,
                           dict(stage='prepare', kind='gaussian', sigma_um=widths.tolist(),
                                temperature_K=temperature))

    tolerance = float(spec.get('tol', 1e-3))
    if not 0. < tolerance < 1.:
        raise ValueError('tn prepare.tol 须在 (0,1) 内')
    depth = float(spec['depth_uk']) * kb / h * 1e-12
    waist = float(spec.get('waist_um', 1.))
    wavelength = float(spec.get('wavelength_nm', 840.))
    if not np.all(np.isfinite([depth, waist, wavelength])) or min(depth, waist, wavelength) <= 0.:
        raise ValueError('tn 制备阱的深度、腰斑、波长须有限且为正')
    direction, _, _ = spatial_geometry(dict(direction=spec.get('direction', [0., 0., 1.])))
    beam_axis = 'xyz'[int(np.argmax(np.abs(direction)))]
    if np.count_nonzero(np.abs(direction) > 1e-12) != 1:
        raise ValueError('tn 的可分离热制备使用与网格坐标轴对齐的阱')
    rayleigh = np.pi * waist**2 / (wavelength * 1e-3)
    sampler = qmc.Halton(6, scramble=False)
    sampler.fast_forward(spec.get('halton_offset', 0) + 1)
    samples = sampler.random(count)
    pairs = np.arange(count) // 2
    normal = ndtri(np.clip(samples[pairs, 3:], 1e-9, 1. - 1e-9))
    normal[1::2] *= -1.
    centers, widths, momentum = (np.zeros((count, 3)) for _ in range(3))
    errors, axis_n, n_bound, tails, sigma_eff = [], [], [], [], []
    for i, a in enumerate('xyz'):
        half = 0.5 * grid['n' + a] * grid['d' + a]
        c, s, w, residual, bound, tail = _axis_mixture(
            half, grid['kinetic_coefficient'], a == beam_axis,
            depth, waist, rayleigh, temperature, tolerance)
        index = np.searchsorted(np.cumsum(w), samples[:, i]).clip(max=len(w) - 1)
        centers[:, i] = c[index]
        widths[:, i] = s[index]
        momentum[:, i] = normal[:, i] * np.sqrt(
            np.maximum(sigma_k**2 - 0.25 / widths[:, i]**2, 0.))
        errors.append(residual)
        axis_n.append(len(w))
        n_bound.append(bound)
        tails.append(tail)
        sigma_eff.append(float(np.sqrt(max(w @ (s*s + c*c) - (w @ c)**2, 0.))))
    report = dict(stage='prepare', kind='separable_axis_thermal',
                  depth_mhz=depth, waist_um=waist, wavelength_nm=wavelength,
                  temperature_K=temperature, tol=tolerance, axis_n=axis_n,
                  axis_l1=errors, axis_n_bound=n_bound, axis_tail=tails,
                  sigma_eff_um=sigma_eff, sigma_k_per_um=float(sigma_k), n_specs=count)
    return Preparation(widths, centers, momentum, report)
