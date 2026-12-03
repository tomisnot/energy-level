# -*- coding: utf-8 -*-
"""Construct finite many-body models from files, ARC, or numerical kernels.

本模块只做**通用**的三件事，不含任何具体物理模型：

1. ``lattice_positions``：任意 2D/3D 格子（给定基矢 + 胞内基元）→ 点云；
2. ``distance_pairs``：点云 → 两两距离与（可选的）周期像求和；
3. ``from_positions``：点云 + 耦合核 → 有限多体数值模型。

耦合核由调用方给：``coupling(r)`` 返回 ``J``（标量）或 ``{'V':…, 'J':…, 'A':…}``
或 ``(V, J, A)`` 三元组，单位 MHz，``r`` 单位 µm（与全库一致）。

⚠ 周期像这里是**显式小范围求和**（``images=n`` ⇒ (2n+1)² 个平移）。需要
解析尾部或大范围像求和的高精度模型，调用方自己算好耦合表再传 ``pairs``。
"""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path

import numpy as np

from .calib import DRIVE_KEYS, coefficient, real_value, validate_calib
from .couplings import PAIR_TERMS, terms_from_pairs
from .model import ManyBodyModel

__all__ = ['lattice_positions', 'distance_pairs', 'from_positions',
           'build_calib', 'build_calib_from_arc', 'build_calib_from_file']


def _as_points(positions):
    pts = np.asarray(positions, float)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError('positions 须是 (N,3) 的点云（µm），收到 %r' % (pts.shape,))
    if pts.shape[0] == 0:
        raise ValueError('positions 为空——calib 至少要有一个原子')
    return pts


def _coupling_triplet(value):
    """把耦合核的返回值规范成 (V, J, A)。"""
    if isinstance(value, dict):
        value = tuple(value.get(key) for _, key in PAIR_TERMS)
    elif not isinstance(value, (tuple, list)):
        value = (0.0, value, 0.0)
    if len(value) != 3:
        raise ValueError('耦合核返回的元组须是 (V,J,A)，收到 %r' % (value,))
    v, j, a = value
    return real_value(v, 'V'), coefficient(j, 'J'), coefficient(a, 'A')


def _v3(vec, what='向量'):
    """2D/3D 向量 → 3D（z 缺省补 0）。"""
    v = np.asarray(vec, float)
    if v.size == 2:
        return np.array([v[0], v[1], 0.0])
    if v.size == 3:
        return v
    raise ValueError('%s 须是 2 或 3 个数，收到 %r' % (what, vec))


def lattice_positions(cells, a1, a2, offsets=((0.0, 0.0, 0.0),), a3=None):
    """格子 → 点云：``pos = m*a1 + n*a2 (+ l*a3) + offset_sub``（单位 µm）。

    ``cells``：``(m,n)`` 或 ``(m,n,l)`` 的可迭代（顺序即原子下标顺序）；
    ``offsets``：胞内基元，可给 2 元或 3 元坐标（缺的 z 补 0）；
    ``a3``：三维格子才需要。
    """
    a1 = _v3(a1, 'a1')
    a2 = _v3(a2, 'a2')
    a3 = None if a3 is None else _v3(a3, 'a3')
    basis = [_v3(off, 'offsets 项') for off in offsets]
    out = []
    for cell in cells:
        cell = tuple(float(x) for x in cell)
        if len(cell) == 2:
            if a3 is not None:
                raise ValueError('给了 a3 但 cells 是 (m,n)：请用 (m,n,l)')
            origin = cell[0] * a1 + cell[1] * a2
        elif len(cell) == 3:
            if a3 is None:
                raise ValueError('cells 是 (m,n,l) 但没给 a3')
            origin = cell[0] * a1 + cell[1] * a2 + cell[2] * a3
        else:
            raise ValueError('cells 每项须是 (m,n) 或 (m,n,l)，收到 %r' % (cell,))
        for off in basis:
            p = origin + off
            out.append([float(p[0]), float(p[1]), float(p[2]) if p.size > 2 else 0.0])
    return out


def distance_pairs(positions, *, cutoff_um=None, periods_um=None, images=0):
    """点云 → ``[(i, j, r_eff, dx, dy, dz), …]``（i<j，周期像已求和）。

    ``periods_um=(Lx,Ly)`` + ``images=n`` 时，对每个原子对把 (2n+1)² 个平移的
    贡献都算进来；返回的 ``r_eff`` 是**最近像**的距离（仅作诊断），真正累加的是
    每个像各自的 1/r 依赖，由 ``from_positions`` 逐像调用耦合核完成。
    ↪ 若只需要距离列表（不走 calib），这个函数也直接可用。
    """
    pts = _as_points(positions)
    n = pts.shape[0]
    shifts = [(0.0, 0.0)]
    if periods_um is not None:
        periods = np.asarray(periods_um, float)
        if periods.shape != (2,) or np.any(periods <= 0):
            raise ValueError('periods_um 须是 (Lx,Ly) 两个正数')
        k = int(images)
        if k < 0:
            raise ValueError('images 不能为负')
        shifts = [(ix * periods[0], iy * periods[1])
                  for ix in range(-k, k + 1) for iy in range(-k, k + 1)]
    out = []
    for i in range(n):
        for j in range(i + 1, n):
            best = None
            for sx, sy in shifts:
                d = pts[j] - pts[i] + np.array([sx, sy, 0.0])
                r = float(np.linalg.norm(d))
                if cutoff_um is not None and r > float(cutoff_um):
                    continue
                if best is None or r < best[0]:
                    best = (r, d)
            if best is not None:
                out.append((i, j, best[0], float(best[1][0]), float(best[1][1]),
                            float(best[1][2])))
    return out


def from_positions(positions, coupling, *, terms=('I2',), cutoff_um=None,
                   periods_um=None, images=0, source='calib_build.from_positions'):
    """点云和耦合核生成数值 calib。JSON 存档使用 ``calib.encode_calib``。

    ``coupling(r)``：r（µm）→ J 标量，或 ``{'V','J','A'}`` / ``(V,J,A)``（MHz）。
    给了 ``periods_um`` 时对每个像分别调用一次耦合核并**累加** V/J/A（周期像求和），
    自像（同一原子、零平移）不计。
    """
    pts = _as_points(positions)
    n = pts.shape[0]
    shifts = [(0.0, 0.0)]
    if periods_um is not None:
        periods = np.asarray(periods_um, float)
        if periods.shape != (2,) or np.any(periods <= 0):
            raise ValueError('periods_um 须是 (Lx,Ly) 两个正数')
        k = int(images)
        if k < 0:
            raise ValueError('images 不能为负')
        shifts = [(ix * periods[0], iy * periods[1])
                  for ix in range(-k, k + 1) for iy in range(-k, k + 1)]
    cutoff = None if cutoff_um is None else float(cutoff_um)
    use = set(terms)
    if use.difference(name for name, _ in PAIR_TERMS):
        raise ValueError('terms 须为 I1/I2/I3 的子集')
    pairs, dropped = [], 0
    for i in range(n):
        for j in range(i + 1, n):
            acc = np.zeros(3, complex)
            touched = False
            for sx, sy in shifts:
                d = pts[j] - pts[i] + np.array([sx, sy, 0.0])
                r = float(np.linalg.norm(d))
                if r <= 0.0:
                    continue
                if cutoff is not None and r > cutoff:
                    dropped += 1
                    continue
                acc += _coupling_triplet(coupling(r))
                touched = True
            if touched:
                values = {key: coefficient(value, key) if name in use else 0.0
                          for (name, key), value in zip(PAIR_TERMS, acc)}
                pairs.append({'i': i, 'j': j, **values})
    return {'atoms': [{'id': i, 'pos': [float(x) for x in p]} for i, p in enumerate(pts)],
            'pairs': pairs, 'terms': terms_from_pairs(pairs), 'source': str(source),
            'dropped': [], 'dropped_amp': {},
            'notes': {'n_dropped_by_cutoff': dropped,
                      'periods_um': None if periods_um is None else list(map(float, periods_um)),
                      'images': int(0 if periods_um is None else images)}}


def calib_dir():
    root = os.environ.get('EL_CALIB_DIR')
    return (Path(root) if root else Path.cwd() / '.mecha-v2' / 'calib').resolve()


def load_calib_file(name):
    """Load a model file relative to the submission host's calibration directory."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError('el_build_calib(file=…)：文件名须是非空字符串')
    base = calib_dir()
    path = (base / name.strip()).resolve()
    if path != base and base not in path.parents:
        raise ValueError(f'el_build_calib(file=…)：文件必须位于 {base} 之内，收到 {path}')
    if not path.is_file():
        raise ValueError(f'el_build_calib(file=…)：文件不存在：{path}（目录 {base}）')
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        raise ValueError(f'el_build_calib(file=…)：无法读取 {path}（{exc}）') from exc
    if not isinstance(data, dict):
        raise ValueError('el_build_calib(file=…)：顶层须是对象（calib）')
    return data


def build_calib_from_file(name):
    return validate_calib(load_calib_file(name))


def normalize_build(build):
    """Normalize one construction request, regardless of which entry received it."""
    if not isinstance(build, dict):
        raise ValueError('manybody.build 须是对象')
    source = str(build.get('source') or '').strip().lower()
    if not source:
        source = 'file' if build.get('file') else 'arc' if build.get('atoms') else ''
    if source == 'file':
        file = build.get('file')
        if not isinstance(file, str) or not file.strip():
            raise ValueError('manybody.build 缺少文件名（source=file）')
        return {'source': 'file', 'file': file.strip()}
    if source == 'arc':
        atoms, arc = build.get('atoms'), build.get('arc')
        if not isinstance(atoms, (list, tuple)) or not atoms:
            raise ValueError('manybody.build.atoms 须是非空原子表（source=arc）')
        if arc is not None and not isinstance(arc, dict):
            raise ValueError('manybody.build.arc 须是对象')
        return {'source': 'arc', 'atoms': atoms, 'arc': {} if arc is None else arc}
    if source == 'lattice':
        arc = build.get('arc')
        if arc is not None and not isinstance(arc, dict):
            raise ValueError('manybody.build.arc 须是对象')
        if arc and 'shells' in build:
            raise ValueError('晶格耦合请选择 arc 标定或显式 shells')
        return {**build, 'source': 'lattice', 'arc': arc or {}}
    raise ValueError('manybody.build.source 须为 file、arc 或 lattice')


def model_from_arc_spec(spec):
    """Read geometry, levels, drives and the requested interaction channels."""
    request = normalize_build({**(spec or {}), 'source': 'arc'})
    arc = request['arc']
    terms = arc.get('terms')
    if terms is not None and not isinstance(terms, (list, tuple)):
        raise ValueError('manybody.build.arc.terms 须是 I1/I2/I3 的列表')
    model = ManyBodyModel(template='full', terms=terms,
                          B_gauss=arc.get('B_gauss', 0.0) or 0.0,
                          n_window=arc.get('n_window', 3), r_cut_um=arc.get('r_cut_um'),
                          periods_um=arc.get('periods_um'))
    for i, atom in enumerate(request['atoms']):
        try:
            model.add_atom(atom['g'], atom['r'], atom['pos'],
                           **{key: atom.get(key, 0.0) for key in DRIVE_KEYS})
            model.atoms[-1].update({key: atom[key] for key in ('sublattice', 'lattice_site')
                                    if key in atom})
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f'manybody.build.atoms[{i}] 不合法：{exc}') from exc
    return model


def calibrate_memo(cache, model, second_order=True, guard_mhz=1.0, *, cached_only=False,
                   boundary=None, azimuth_sign=1):
    """Reuse static couplings within the ARC cache that produced them."""
    memo = getattr(cache, '_manybody_calibrations', None)
    key = (model.template, tuple(model.terms), model.B_gauss, model.n_window,
           model.r_cut_um, model.periods_um, bool(second_order), float(guard_mhz),
           tuple((tuple(a['g']), tuple(a['r']), tuple(a['pos'])) for a in model.atoms),
           json.dumps(boundary, sort_keys=True), azimuth_sign)
    calibrated = None if memo is None else memo.get(key)
    if calibrated is None:
        if cached_only:
            return None
        from .assemble import calibrate
        calibrated = calibrate(cache, model, second_order=second_order, guard_mhz=guard_mhz,
                               **({'boundary': boundary} if boundary else {}),
                               **({'azimuth_sign': azimuth_sign} if azimuth_sign != 1 else {}))
        if memo is not None:
            if len(memo) >= 8:
                memo.pop(next(iter(memo)))
            memo[key] = calibrated
    # The cached table contains geometry and static couplings. Drives and any
    # edits a caller makes belong to this model instance.
    calib = deepcopy(calibrated)
    for atom, spec in zip(calib['atoms'], model.atoms):
        atom.update(id=spec['id'], **{k: spec.get(k, 0.0) for k in DRIVE_KEYS})
        atom['delta_mhz'] += atom.get('image_delta_mhz', 0.0)
        atom.update({key: spec[key] for key in ('sublattice', 'lattice_site') if key in spec})
    return validate_calib(calib)


def build_calib_from_arc(cache, spec, *, cached_only=False):
    from .lattices import checkerboard, shell_calib
    from .periodic_models import period_vectors

    arc = spec.get('arc') or {}
    boundary = None
    if spec.get('source') == 'lattice':
        atoms, boundary = checkerboard(spec)
        if 'shells' in spec:
            return shell_calib(spec, atoms, boundary)
    else:
        atoms = spec.get('atoms')
    settings = dict(arc)
    periods = settings.get('periods_um')
    if periods is not None:
        if boundary and boundary['vectors_um']:
            raise ValueError('晶格周期向量由 periodic/torus 指定，请只提供一套周期几何')
        # Preserve minimum-image semantics for the legacy rectangular input
        # without a cutoff. A cutoff defines an explicit periodization sum.
        if np.asarray(periods).shape != (2,) or settings.get('r_cut_um') is not None:
            boundary = {**(boundary or {}), 'vectors_um': period_vectors(periods)}
            boundary['axes'] = list(range(len(boundary['vectors_um'])))
            settings.pop('periods_um')
    model = model_from_arc_spec({'atoms': atoms, 'arc': settings})
    guard = float(arc.get('guard_mhz', 1.0))
    if not np.isfinite(guard) or guard < 0:
        raise ValueError('manybody.build.arc.guard_mhz 须为有限非负数')
    azimuth_sign = arc.get('azimuth_sign', 1)
    if type(azimuth_sign) is not int or azimuth_sign not in (-1, 1):
        raise ValueError('manybody.build.arc.azimuth_sign 须为 +1 或 -1')
    return calibrate_memo(cache, model, second_order=bool(arc.get('second_order', True)),
                          guard_mhz=guard, cached_only=cached_only, boundary=boundary,
                          azimuth_sign=azimuth_sign)


def build_calib(cache, build):
    """Construct a numerical calib from the same request used by el_build_calib."""
    spec = normalize_build(build)
    if spec['source'] == 'file':
        return build_calib_from_file(spec['file'])
    return build_calib_from_arc(cache, spec)


def infinite_spec_from_params(params):
    from .idmrg import validate_infinite_spec

    cylinder = params.get('manybody.cylinder')
    raw = params.get('manybody.idmrg')
    if cylinder is not None:
        from .periodic_models import cylinder_spec
        from .runspec_mb import select_distance
        if raw is not None and set(raw) & {'cell', 'terms', 'path'}:
            raise ValueError('manybody.cylinder 自动生成 cell/terms；原生 iDMRG 模型及 path 请单独提供')
        if params.get('manybody.calib') is None:
            raise ValueError('圆柱需要周期 manybody.calib 或 lattice build')
        if params.get('manybody.twist') is not None:
            raise ValueError('圆柱泵浦用 manybody.idmrg.path，有限环面用 manybody.twist')
        calib = select_distance(validate_calib(params['manybody.calib']),
                                params.get('manybody.distance_cutoff_um'), fold_images=False)
        return cylinder_spec(calib, cylinder, params.get('manybody.delta_mhz'))
    if params.get('manybody.calib') is not None:
        raise ValueError('iDMRG 使用 manybody.idmrg；不能同时给 manybody.calib')
    if not raw:
        raise ValueError('eq_backend=idmrg 需要 manybody.idmrg')
    spec = validate_infinite_spec(raw)
    if params.get('manybody.delta_mhz') is not None:
        from .periodic_models import detuned_atoms
        atoms = detuned_atoms([dict(a, delta_mhz=0.0) for a in spec['cell']], params['manybody.delta_mhz'])
        spec['terms'].extend(dict(kind='onsite', site=i, op='N', coeff=a['delta_mhz'])
                             for i, a in enumerate(atoms) if a['delta_mhz'])
    return spec


def resolve_model_input(cache, params, *, cached_arc=False, on_arc=None):
    """Select the model for a submission or query on the model-owning host.

    Returns a source and its data. A fast estimate can receive an unresolved
    ARC request with the atom list when the calibration is cold.
    """
    from ..run_model import is_many_kind, run_kind
    from .backends import equilibrium_backend_for

    kind = run_kind(params)
    if not is_many_kind(kind):
        return None, None
    if kind == 'many-eq':
        want = str(params.get('manybody.want')).strip().lower()
        if equilibrium_backend_for(params, want) == 'idmrg':
            cylinder = params.get('manybody.cylinder')
            if cylinder is None or params.get('manybody.calib') is not None:
                return 'idmrg', infinite_spec_from_params(params)
            from .lattices import cylinder_lattice
            build = params.get('manybody.build')
            if build is None:
                return 'idmrg', infinite_spec_from_params(params)
            source, calib = _resolve_build(cache, cylinder_lattice(normalize_build(build), cylinder),
                                           cached_arc=cached_arc, on_arc=on_arc)
            if source == 'pending':
                return source, calib
            spec = infinite_spec_from_params({**params, 'manybody.calib': calib})
            return 'cylinder', {**spec, 'calib': calib}
    explicit = params.get('manybody.calib')
    if explicit is not None:
        return 'calib', explicit
    build = params.get('manybody.build')
    if build is None:
        return None, None
    return _resolve_build(cache, normalize_build(build), cached_arc=cached_arc, on_arc=on_arc)


def _resolve_build(cache, build, *, cached_arc, on_arc):
    if build['source'] == 'file':
        return 'file', build_calib_from_file(build['file'])
    if on_arc is None:
        calib = build_calib_from_arc(cache, build, cached_only=cached_arc)
    else:
        calib = on_arc(build_calib_from_arc, cache, build, cached_only=cached_arc)
    if calib is None:
        if build['source'] == 'lattice':
            from .lattices import checkerboard
            atoms, _ = checkerboard(build)
            return 'pending', {**build, 'atoms': atoms}
        return 'pending', build
    return build['source'], calib
