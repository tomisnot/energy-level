"""Geometry and Hamiltonian projections for a finite cutoff of periodic images.

Only periodic vectors are listed; omitting a direction leaves it open.
Positions and vectors are in µm. Each image represents one undirected bond.
Its orientation is from i to the image of j. The exchange coefficient J is
the standard matrix element <r_i g_j|H|g_i r_j> (P_i M_j); both projections
create the Hermitian partner exactly once.
"""
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
from math import ceil, floor

import numpy as np

from .calib_build import _as_points


@dataclass(frozen=True)
class BondImage:
    i: int
    j: int
    shift: tuple[int, ...]
    displacement_um: tuple[float, float, float]
    distance_um: float

    @property
    def twist_winding(self):
        """Integer winding in the existing topology.twist_pairs convention."""
        return tuple(-value for value in self.shift)


@dataclass(frozen=True)
class WeightedBond:
    image: BondImage
    V: float = 0.0
    J: complex = 0.0j
    A: complex = 0.0j


def _axis(axis, rank):
    if (isinstance(axis, (bool, np.bool_)) or not isinstance(axis, (int, np.integer))
            or not 0 <= axis < rank):
        raise ValueError('infinite_axis must index one of the periodic vectors')
    return int(axis)


def periodic_bonds(positions, periods_um=(), *, cutoff_um, infinite_axis=None,
                   include_self_images=False):
    """Yield the image table without allocating a global array of translations.

    For i<j all integer shifts are tested. For i=j one of each ±shift
    is tested; the unshifted self bond never occurs. By default a self
    image contributes only if it connects different infinite-axis cells.
    Include folded self images explicitly with include_self_images=True.
    """
    pts = _as_points(positions)
    vectors = np.asarray(periods_um, dtype=float)
    if vectors.shape == (0,):
        vectors = vectors.reshape(0, 3)
    if (vectors.ndim != 2 or vectors.shape[1] != 3 or vectors.shape[0] > 3
            or not np.isfinite(vectors).all() or not np.isfinite(pts).all()):
        raise ValueError('positions and up to three periodic vectors must be finite 3D coordinates')
    rank = len(vectors)
    if infinite_axis is not None:
        infinite_axis = _axis(infinite_axis, rank)
    cutoff = float(cutoff_um)
    if not np.isfinite(cutoff) or cutoff <= 0:
        raise ValueError('cutoff_um must be finite and positive')
    if rank:
        u, singular, vh = np.linalg.svd(vectors, full_matrices=False)
        if singular[-1] <= singular[0] * max(vectors.shape) * np.finfo(float).eps:
            raise ValueError('periodic vectors must be linearly independent')
        radius = cutoff / singular[-1]
        if not np.isfinite(radius):
            raise ValueError('periodic image search radius is too large')
        inverse = (vh.T / singular) @ u.T
    ceiling = np.nextafter(cutoff, np.inf)
    include_self = rank and (include_self_images or infinite_axis is not None)
    for i, ri in enumerate(pts):
        for j in range(i if include_self else i + 1, len(pts)):
            delta = pts[j] - ri
            if rank:
                # The distance-minimizing real translation is the center of
                # the bounding box. sigma_min bounds every integer solution.
                center = -delta @ inverse
                ranges = [range(ceil(np.nextafter(x - radius, -np.inf)),
                                floor(np.nextafter(x + radius, np.inf)) + 1)
                          for x in center]
            else:
                ranges = []
            for shift in product(*ranges):
                if i == j:
                    if next((v for v in shift if v != 0), 0) <= 0:
                        continue
                    if not include_self_images and not shift[infinite_axis]:
                        continue
                displacement = delta + shift @ vectors if rank else delta
                distance = float(np.linalg.norm(displacement))
                if distance == 0.0:
                    raise ValueError(f'sites {i} and {j} coincide at image shift {shift}')
                if distance <= ceiling:
                    yield BondImage(i, j, shift, tuple(map(float, displacement)), distance)


def evaluate_bonds(atoms, bonds, coupling):
    """Freeze a direction-dependent kernel as numbers for reuse across twists.

    coupling(atom_i, atom_j, displacement_um) accepts the original ordered
    site records and returns J, a (V,J,A) triple or a mapping. A kernel may
    implement batch(atoms, images) to evaluate those records together.
    """
    images = tuple(bonds)
    if any(not (0 <= b.i < len(atoms) and 0 <= b.j < len(atoms)) for b in images):
        raise ValueError('bond site index out of range')
    batch = getattr(coupling, 'batch', None)
    values = (batch(atoms, images) if batch is not None else
              (coupling(atoms[b.i], atoms[b.j], b.displacement_um) for b in images))
    weighted = []
    for b, value in zip(images, values, strict=True):
        if isinstance(value, Mapping):
            value = tuple(value.get(key, 0.0) for key in ('V', 'J', 'A'))
        elif not np.isscalar(value):
            value = tuple(value)
        else:
            value = (0.0, value, 0.0)
        v, j, a = map(complex, value)
        if v.imag or not np.isfinite([v, j, a]).all():
            raise ValueError(f'bond {(b.i, b.j, b.shift)} requires real V and finite V/J/A')
        weighted.append(WeightedBond(b, v.real, j, a))
    return tuple(weighted)


def _aggregate(atoms, bonds, theta, infinite_axis, exchange_only, winding_axis=None):
    atoms = [dict(a) for a in atoms]
    sites = _as_points([a['pos'] for a in atoms])
    for i, (a, pos) in enumerate(zip(atoms, sites)):
        a.setdefault('id', i)
        a['pos'] = list(map(float, pos))
    bonds = tuple(bonds)
    angles = None if theta is None else np.asarray(theta, dtype=float)
    if angles is not None and (angles.ndim != 1 or not np.isfinite(angles).all()):
        raise ValueError('theta must contain one finite angle per periodic vector')
    if angles is not None and infinite_axis is not None:
        axis = _axis(infinite_axis, len(angles))
        if angles[axis]:
            raise ValueError('the infinite axis has no periodic boundary twist; use theta[axis]=0')
    twisted = angles is not None and np.any(angles)
    if ((twisted or winding_axis is not None) and not exchange_only
            and (any(b.A for b in bonds) or any(a.get('Omega_mhz') for a in atoms))):
        raise ValueError('twist requires number conservation; set exchange_only=True explicitly '
                         'to phase J while leaving A and Omega unchanged')

    pairs = {}
    for b in bonds:
        i, j, shift = b.image.i, b.image.j, b.image.shift
        if not (0 <= i < len(atoms) and 0 <= j < len(atoms)):
            raise ValueError('bond site index out of range')
        if angles is not None and len(angles) != len(shift):
            raise ValueError('theta must contain one finite angle per periodic vector')
        dx = 0 if infinite_axis is None else shift[_axis(infinite_axis, len(shift))]
        winding = 0 if winding_axis is None else shift[_axis(winding_axis, len(shift))]
        # Apply the phase before replacing the orientation or summing images.
        exchange = b.J * np.exp(1j * np.dot(shift, angles)) if twisted else b.J
        if dx < 0 or (dx == 0 and i > j):
            i, j, dx, exchange = j, i, -dx, exchange.conjugate()
            winding = -winding
        if dx == 0 and i == j:
            if winding and exchange:
                raise ValueError('flux path cannot represent folded self-exchange as a fixed onsite; '
                                 'exclude folded self images or construct each spec using infinite_spec')
            # Folded image of one hard-core site: N²=N, PM=N, PP=0.
            atoms[i]['delta_mhz'] = float(atoms[i].get('delta_mhz', 0.0)) + b.V + 2 * exchange.real
            continue
        key = (i, j, dx, winding)
        v, jc, a = pairs.get(key, (0.0, 0.0j, 0.0j))
        pairs[key] = v + b.V, jc + exchange, a + b.A
    return atoms, [dict(i=i, j=j, dx=dx, V=v, J=jc, A=a,
                        **({'winding': w} if winding_axis is not None else {}))
                   for (i, j, dx, w), (v, jc, a) in sorted(pairs.items())]


def finite_calib(atoms, weighted_bonds, *, theta=None, exchange_only=False):
    """Project images onto the finite site's labels and aggregate exchange phases."""
    bonds = tuple(weighted_bonds)
    atoms, pairs = _aggregate(atoms, bonds, theta, None, exchange_only)
    for p in pairs:
        del p['dx']
    # Hash image geometry independently of the projected coefficients or twist.
    digest = sha256()
    for a in atoms:
        digest.update(repr(tuple(a['pos'])).encode('ascii') + b'\n')
    for b in bonds:
        image = b.image
        digest.update(repr((image.i, image.j, image.shift, image.displacement_um,
                            image.distance_um)).encode('ascii') + b'\n')
    return dict(atoms=atoms, pairs=pairs, source='periodic_geometry',
                geometry_fingerprint=digest.hexdigest(), twist_theta=None if theta is None
                else list(map(float, theta)))


def infinite_spec(atoms, weighted_bonds, *, infinite_axis=0, theta=None, exchange_only=False):
    """Project images onto an infinite cylinder, keeping axial neighbors distinct.

    theta follows the full list of input vectors. Set its axial component to
    zero. Reuse the same weighted table for every point of a flux path. The
    original image table retains per-image shifts after aggregation into terms.
    """
    from .idmrg import from_rydberg_cell

    atoms, pairs = _aggregate(atoms, weighted_bonds, theta, infinite_axis, exchange_only)
    return from_rydberg_cell(atoms, pairs)


def infinite_flux_spec(atoms, weighted_bonds, *, infinite_axis=0, winding_axis=1,
                       exchange_only=False):
    """Compile an unphased cylinder with winding for a scalar flux path.

    Keep exchanges separate by their transverse integer shift; each term's
    coefficient is later multiplied by exp(+i winding phi). The signed
    shift follows the oriented operator even when the axial bond is reversed.
    Density and other operators carry no phase. The product pump requires
    particle conservation; exchange_only=True is for custom research use.
    """
    from .idmrg import from_rydberg_cell

    if infinite_axis == winding_axis or winding_axis is None or infinite_axis is None:
        raise ValueError('infinite_axis and winding_axis must be distinct periodic directions')
    atoms, pairs = _aggregate(atoms, weighted_bonds, None, infinite_axis, exchange_only,
                              winding_axis=winding_axis)
    return from_rydberg_cell(atoms, pairs)
