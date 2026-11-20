"""Flux and gauge transformations for periodic lattice models.

The generic layer has one convention: a flux is represented by a Flux value
and a term carries an integer winding vector.  Research-specific conventions
and aggregation belong in adapters, not here.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .basis import basis_bits

try:  # scipy is optional for sparse Hamiltonians
    import scipy.sparse as sp
except Exception:  # pragma: no cover
    sp = None

__all__ = ['Flux', 'winding_phase', 'twist_hoppings',
           'boundary_to_uniform', 'twist_uniform_hamiltonian',
           'decompose_twisted_state']


@dataclass(frozen=True)
class Flux:
    """Two-dimensional flux angle and its winding sign."""

    theta: tuple[float, float]
    sign: int = -1

    def __post_init__(self):
        theta = tuple(float(v) for v in self.theta)
        if len(theta) != 2 or not np.all(np.isfinite(theta)):
            raise ValueError('Flux.theta 必须是两个有限数')
        if self.sign not in (-1, 1):
            raise ValueError('Flux.sign 只能是 -1 或 +1')
        object.__setattr__(self, 'theta', theta)

    def phase(self, winding):
        return winding_phase(winding, self.theta, sign=self.sign)


def winding_phase(winding, theta, *, sign=-1):
    """Return exp(sign * i * theta·winding), with sign=-1 as EL default."""
    w = np.asarray(winding, dtype=float).reshape(-1)
    th = np.asarray(theta, dtype=float).reshape(-1)
    if w.size != 2 or th.size != 2:
        raise ValueError('winding / theta 必须各为两个分量')
    if sign not in (-1, 1):
        raise ValueError('sign 只能是 -1 或 +1')
    return complex(np.exp(1j * float(sign) * float(np.dot(th, w))))


def twist_hoppings(pairs, flux, *, winding_key='twist_winding', hopping_key='J'):
    """Apply a Flux to records that carry an explicit integer winding.

    The input is not mutated.  No geometry inference or aggregation is done
    here; callers that need those should prepare explicit winding records.
    """
    if not isinstance(flux, Flux):
        raise TypeError('flux 必须是 Flux')
    out = []
    for raw in pairs:
        if winding_key not in raw:
            raise ValueError('pair 缺少 %s；请先写入显式绕行' % winding_key)
        if hopping_key not in raw:
            raise ValueError('pair 缺少 %s' % hopping_key)
        p = dict(raw)
        winding = np.asarray(p[winding_key], dtype=np.int64).reshape(-1)
        if winding.size != 2:
            raise ValueError('winding 必须是两个整数')
        p[hopping_key] = complex(p[hopping_key]) * flux.phase(winding)
        out.append(p)
    return out


def boundary_to_uniform(basis, frac, theta, inverse=False):
    """Return the diagonal D = exp(-i Q·theta), Q = bits @ frac."""
    basis = np.asarray(basis, dtype=np.int64)
    frac = np.asarray(frac, dtype=float)
    th = np.asarray(theta, dtype=float).reshape(-1)
    if frac.ndim != 2 or frac.shape[1] < 2 or frac.shape[0] == 0:
        raise ValueError('frac 必须形如 (n,2)')
    if th.size != 2:
        raise ValueError('theta 必须两个分量')
    bits = basis_bits(frac.shape[0], basis)
    q = bits.T.astype(float) @ frac[:, :2]
    phi = q @ th
    return (np.exp(+1j * phi) if inverse else np.exp(-1j * phi)), q


def twist_uniform_hamiltonian(H_boundary, basis, frac, theta):
    """Return H_U = D H_B D†; dense or scipy sparse."""
    D, _ = boundary_to_uniform(basis, frac, theta)
    Dc = D.conj()
    if sp is not None and sp.issparse(H_boundary):
        return (sp.diags(D) @ H_boundary @ sp.diags(Dc)).tocsr()
    return (D[:, None] * np.asarray(H_boundary, dtype=complex)) * Dc[None, :]


def decompose_twisted_state(sym, psi_boundary, frac, flux, n_states=None):
    """Transform a boundary-gauge state to uniform gauge and decompose it."""
    if not isinstance(flux, Flux):
        raise TypeError('flux 必须是 Flux')
    psi = np.asarray(psi_boundary, dtype=complex)
    D, _ = boundary_to_uniform(sym.basis, frac, flux.theta)
    if psi.ndim == 1:
        out = sym.decompose(D * psi, n_states=n_states)
    elif psi.ndim == 2:
        out = sym.decompose(D[:, None] * psi, n_states=n_states)
    else:
        raise ValueError('psi_boundary 必须一维或二维')
    out['gauge'] = 'uniform vector potential'
    return out
