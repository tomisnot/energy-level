"""Project the same numerical image bonds onto a torus or an infinite cylinder."""
from math import gcd

import numpy as np

from .calib import coefficient, real_value
from .couplings import terms_from_pairs
from .periodic_geometry import BondImage, WeightedBond, finite_calib, infinite_spec


def period_vectors(value):
    vectors = np.asarray(value, float)
    if vectors.shape == (2,):
        if np.any(vectors <= 0):
            raise ValueError('periods_um 的矩形边长须为正数')
        vectors = np.diag(vectors)
    if (vectors.ndim != 2 or not 1 <= len(vectors) <= 2
            or vectors.shape[1] not in (2, 3) or not np.isfinite(vectors).all()):
        raise ValueError('periods_um 须为 [Lx,Ly] 或一至两个有限周期向量')
    if vectors.shape[1] == 2:
        vectors = np.pad(vectors, ((0, 0), (0, 1)))
    if np.linalg.matrix_rank(vectors) != len(vectors):
        raise ValueError('周期向量须线性独立')
    return vectors.tolist()


def twist_angles(value):
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) - {'theta1_rad', 'theta2_rad'}:
        raise ValueError('manybody.twist 须为 {theta1_rad,theta2_rad}')
    return tuple(real_value(value.get(key), 'manybody.twist.' + key)
                 for key in ('theta1_rad', 'theta2_rad'))


def detuned_atoms(atoms, value):
    if value is None:
        return atoms
    if isinstance(value, dict):
        labels = {a.get('sublattice') for a in atoms}
        if set(value) - labels:
            raise ValueError('manybody.delta_mhz 的键须是模型中的子晶格名')
        offsets = [value.get(a.get('sublattice'), 0.0) for a in atoms]
    elif isinstance(value, (list, tuple)):
        if len(value) != len(atoms):
            raise ValueError('manybody.delta_mhz 数组长度须等于原子数')
        offsets = value
    else:
        offsets = [value] * len(atoms)
    return [dict(a, delta_mhz=float(a.get('delta_mhz', 0.0))
                 + real_value(d, 'manybody.delta_mhz')) for a, d in zip(atoms, offsets)]


def _bare_atoms(calib):
    return [dict(a, delta_mhz=a.get('delta_mhz', 0.0) - a.get('image_delta_mhz', 0.0))
            for a in calib['atoms']]


def _bonds(calib):
    rank = len(calib['boundary']['vectors_um'])
    for p in calib['bond_images']:
        shift = tuple(p['shift'])
        if len(shift) != rank or any(type(x) is not int for x in shift):
            raise ValueError('bond_images.shift 须为每个周期向量提供一个整数')
        yield WeightedBond(BondImage(p['i'], p['j'], shift, tuple(p['displacement_um']), p['R_um']),
                           p['V'], p['J'], p['A'])


def project_torus(calib, theta=None):
    """Phase each image before merging parallel bonds and folding self images."""
    boundary = calib.get('boundary') or {}
    if 'bond_images' in calib:
        bare = _bare_atoms(calib)
        axes = boundary.get('axes', list(range(len(boundary['vectors_um']))))
        if theta is not None and any(theta[i] for i in set(range(2)) - set(axes)):
            raise ValueError('开放方向不能施加 twist')
        projected = finite_calib(bare, _bonds(calib),
                                 theta=None if theta is None else [theta[i] for i in axes])
        for site, atom in enumerate(projected['atoms']):
            atom['image_delta_mhz'] = atom['delta_mhz'] - bare[site]['delta_mhz']
        projected['source'] = calib['source']
        out = {**calib, **projected}
    elif theta is not None:
        from .matrix_free import check_number_conserving
        from .topology import twist_pairs

        check_number_conserving(calib, [a.get('Omega_mhz', 0.) for a in calib['atoms']])
        previous = twist_angles(calib.get('twist')) or (0., 0.)
        change = np.subtract(theta, previous)
        positions = [a['pos'] for a in calib['atoms']]
        lengths = boundary.get('periods_um')
        if lengths is not None and np.asarray(lengths).shape == (2,):
            pairs = twist_pairs(calib['pairs'], positions, lengths, theta=change)['pairs']
        elif boundary.get('vectors_um') and all('twist_winding' in p for p in calib['pairs']):
            pairs = twist_pairs(calib['pairs'], positions, [1., 1.], theta=change)['pairs']
        else:
            raise ValueError('twist 需要周期几何和绕周键。请从周期 build 装配或提供 twist_winding')
        out = {**calib, 'pairs': pairs}
    else:
        return calib
    out['terms'] = terms_from_pairs(out['pairs'])
    if theta is not None:
        out['twist'] = dict(theta1_rad=theta[0], theta2_rad=theta[1])
    return out


def cylinder_spec(calib, cylinder, delta=None):
    """Map image bonds to native iDMRG cell terms, retaining signed axial dx."""
    from .lattices import lattice_cell

    if not isinstance(cylinder, dict) or set(cylinder) - {'L_y', 'cell', 'periodic_dir', 'axis_cells'}:
        raise ValueError('manybody.cylinder 须为 {L_y,periodic_dir?,axis_cells?,cell?}')
    axis, ly = cylinder.get('periodic_dir', 1), cylinder.get('L_y')
    if type(axis) is not int or axis not in (0, 1) or type(ly) is not int or ly < 1:
        raise ValueError('cylinder 需要正整数 L_y 和方向 periodic_dir=0/1')
    boundary = calib.get('boundary') or {}
    vectors = boundary.get('vectors_um') or []
    if len(vectors) != 2 or 'bond_images' not in calib:
        raise ValueError('圆柱转换需要包含两个周期向量和逐像键的 calib')
    declared = cylinder.get('cell')
    lattice = boundary.get('lattice_vectors')
    if declared is not None and not np.array_equal(lattice_cell(declared), lattice):
        raise ValueError('cylinder.cell 与 calib 的周期几何不一致')
    def cells(vector):
        x, y = vector
        return gcd((x-y)//2, (x+y)//2)

    if lattice is not None and cells(lattice[axis]) != ly:
        raise ValueError('calib 的绕周向量与 cylinder.L_y 不一致')
    if cylinder.get('axis_cells') is not None and lattice is not None:
        length = cylinder['axis_cells']
        if type(length) is not int or length < 1 or cells(lattice[1-axis]) != length:
            raise ValueError('calib 的轴向向量与 cylinder.axis_cells 不一致')
    atoms = detuned_atoms(_bare_atoms(calib), delta)
    if any(a.get('gamma_mhz', 0.) for a in atoms):
        raise ValueError('iDMRG 要求 gamma=0 的厄米模型')
    bonds = tuple(_bonds(calib))
    spec = infinite_spec(atoms, bonds, infinite_axis=1-axis)
    for atom in spec['cell']:
        atom.pop('image_delta_mhz', None)
    receipt = dict(n_images=len(bonds), n_terms=len(spec['terms']), n_sites=len(atoms),
                   n_axial_images=sum(b.image.shift[1-axis] != 0 for b in bonds),
                   n_wrapped_images=sum(b.image.shift[axis] != 0 for b in bonds),
                   dropped=calib.get('dropped') or [], dropped_amp=calib.get('dropped_amp') or {},
                   infinite_axis=1-axis, periodic_dir=axis, L_y=ly, vectors_um=vectors)
    return dict(spec, cylinder_receipt=receipt)
