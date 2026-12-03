"""Declarative checkerboard geometries in projected square-lattice coordinates."""
import numpy as np

from .calib import coefficient, real_value, validate_calib


CHECKERBOARDS = ('checkerboard_coplanar', 'checkerboard_bilayer')


def lattice_cell(value):
    if not isinstance(value, dict) or set(value) != {'L1', 'L2'}:
        raise ValueError('torus 须提供整数向量 L1 和 L2')
    cell = np.asarray([value['L1'], value['L2']], float)
    if cell.shape != (2, 2) or not np.isfinite(cell).all() or np.any(cell != np.rint(cell)):
        raise ValueError('torus.L1/L2 须为投影格点单位的二元整数向量')
    if np.max(np.abs(cell)) > 128 or abs(np.linalg.det(cell)) < .5:
        raise ValueError('torus 的向量须线性独立且分量的绝对值至多为 128')
    cell = cell.astype(int)
    if np.any(cell.sum(axis=1) % 2):
        raise ValueError('棋盘周期向量的两个分量之和须为偶数，才能保持 A/B 子晶格')
    return cell


def _size(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 128:
        raise ValueError(f'{name} 须为 1..128 的整数')
    return value


def checkerboard(build):
    """Return the sites and ordered 3D period vectors used by ARC."""
    from .calib_build import lattice_positions
    from .translation_symmetry import supercell_representatives

    kind = build.get('lattice')
    if kind not in CHECKERBOARDS:
        raise ValueError(f'manybody.build.lattice 须为 {CHECKERBOARDS}')
    a = real_value(build.get('a_um'), 'a_um')
    ratio = real_value(build.get('h_over_a'), 'h_over_a')
    if a <= 0 or ratio < 0:
        raise ValueError('a_um 须为正数，h_over_a 须为非负数')
    h = a * ratio
    sub = build.get('sublattices')
    if not isinstance(sub, dict) or any(not isinstance(sub.get(k), dict) for k in ('A', 'B')):
        raise ValueError('sublattices 须提供 A 和 B 原子规格')
    torus = build.get('torus')
    periodic = build.get('periodic', [torus is not None] * 2)
    if (not isinstance(periodic, (list, tuple)) or len(periodic) != 2
            or any(type(value) is not bool for value in periodic)):
        raise ValueError('periodic 须为两个布尔值')
    if torus is not None:
        if not all(periodic):
            raise ValueError('torus 需要两个周期方向')
        cell = lattice_cell(torus)
        sites = supercell_representatives(cell)
    else:
        nx, ny = _size(build.get('nn'), 'nn'), _size(build.get('nm'), 'nm')
        sites = [(x, y) for x in range(nx) for y in range(ny)]
        cell = np.diag([nx, ny])
        if all(periodic):
            if nx % 2 and ny % 2:
                raise ValueError('双周期棋盘需要偶数站点或显式 torus')
            cell[0, 1] = nx % 2
            cell[1, 0] = ny % 2
            sites = supercell_representatives(cell)
        elif (periodic[0] and nx % 2) or (periodic[1] and ny % 2):
            raise ValueError('单周期棋盘的绕周方向需要偶数个站点')
    if torus is not None and 'nm' in build and 'nn' in build:
        if len(sites) != _size(build['nm'], 'nm') * _size(build['nn'], 'nn'):
            raise ValueError('torus 的站点数须与 nm×nn 一致')
    slope = h if kind == 'checkerboard_coplanar' else 0.0
    primitive = np.array([[a, 0, slope], [0, a, slope]])
    positions = lattice_positions(sites, *primitive)
    atoms = []
    for (x, y), p in zip(sites, positions, strict=True):
        label = 'B' if (x + y) % 2 else 'A'
        if kind == 'checkerboard_bilayer' and label == 'B':
            p[2] = h
        atoms.append({**sub[label], 'pos': p, 'sublattice': label,
                      'lattice_site': [int(x), int(y)]})
    axes = np.asarray(periodic, bool)
    return atoms, dict(vectors_um=(cell[axes] @ primitive).tolist(), axes=np.flatnonzero(axes).tolist(),
                       lattice_vectors=cell[axes].tolist(), lattice=kind, a_um=a,
                       h_over_a=ratio)


def cylinder_lattice(build, cylinder):
    """Use a checkerboard primitive along (1,-1) and circumference along (1,1)."""
    if build.get('source') != 'lattice':
        return build
    ly = _size(cylinder.get('L_y'), 'cylinder.L_y')
    length = _size(cylinder.get('axis_cells', 1), 'cylinder.axis_cells')
    axis = cylinder.get('periodic_dir', 1)
    if type(axis) is not int or axis not in (0, 1):
        raise ValueError('cylinder.periodic_dir 须为 0 或 1')
    vectors = [[length, -length], [ly, ly]]
    if axis == 0:
        vectors.reverse()
    cell = cylinder.get('cell', dict(zip(('L1', 'L2'), vectors)))
    return {**{k: v for k, v in build.items() if k not in ('nm', 'nn')},
            'periodic': [True, True], 'torus': cell}


def shell_calib(build, atoms, boundary):
    """Expand published or measured coefficients given per lattice displacement."""
    from .periodic_geometry import periodic_bonds
    from .periodic_models import project_torus

    rows = build['shells']
    if not isinstance(rows, list) or not rows:
        raise ValueError('manybody.build.shells 须为非空的耦合表')
    a, h = boundary['a_um'], boundary['h_over_a'] * boundary['a_um']
    table, distances = {}, []
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or row.keys() - {'from', 'to', 'step', 'V', 'J', 'A'}:
            raise ValueError(f'shells[{i}] 须为 {{from,to,step,V?,J?,A?}}')
        src, dst, step = row.get('from'), row.get('to'), row.get('step')
        if (src not in ('A', 'B') or dst not in ('A', 'B') or not isinstance(step, list)
                or len(step) != 2 or any(type(d) is not int for d in step) or not any(step)
                or sum(step) % 2 != int(src != dst)):
            raise ValueError(f'shells[{i}] 的 step 须为连接指定子晶格的非零整数位移')
        x, y = step
        key, reverse = (src, dst, x, y), (dst, src, -x, -y)
        if key in table or reverse in table:
            raise ValueError(f'shells[{i}] 重复声明了键或它的反向')
        v = real_value(row.get('V'), f'shells[{i}].V')
        j, pair_create = (coefficient(row.get(k), f'shells[{i}].{k}') for k in ('J', 'A'))
        table[key], table[reverse] = (v, j, pair_create), (v, j.conjugate(), pair_create)
        z = h * (x + y if boundary['lattice'].endswith('coplanar') else int(dst == 'B') - int(src == 'B'))
        distances.append(float(np.linalg.norm([a*x, a*y, z])))
    cutoff = max(distances) * (1. + 1e-12)
    atoms = [dict(atom, id=i) for i, atom in enumerate(atoms)]
    vectors = boundary['vectors_um']
    bonds = periodic_bonds([atom['pos'] for atom in atoms], vectors, cutoff_um=cutoff,
                           include_self_images=True)
    pairs = []
    for b in bonds:
        step = [round(d/a) for d in b.displacement_um[:2]]
        key = (atoms[b.i]['sublattice'], atoms[b.j]['sublattice'], *step)
        if key in table:
            v, j, pair_create = table[key]
            pairs.append(dict(i=b.i, j=b.j, V=v, J=j, A=pair_create, R_um=b.distance_um,
                              shift=list(b.shift), displacement_um=list(b.displacement_um)))
    calib = dict(atoms=atoms, pairs=pairs, source='lattice_shells')
    if vectors:
        calib.update(bond_images=pairs, boundary={**boundary, 'shell_radius_um': max(distances)})
        calib = project_torus(calib)
    return validate_calib(calib)
