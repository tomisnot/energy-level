"""The finite many-body model's numerical and JSON representations."""
import hashlib
import json
import math

from .couplings import terms_from_pairs


DRIVE_KEYS = ('Omega_mhz', 'Omega_phase_rad', 'delta_mhz', 'gamma_mhz')
COMPLEX_PAIR_KEYS = ('J', 'A', 'raw_J', 'raw_A')


def coefficient(value, field):
    """Read a finite coefficient from Python, a JSON pair, or an older snapshot."""
    try:
        if isinstance(value, dict) and set(value) == {'$el_complex'}:
            value = value['$el_complex']
        if isinstance(value, (list, tuple)):
            re, im = value
            number = complex(float(re), float(im))
        else:
            number = 0j if value is None else complex(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'{field} 须为数值或 [实部, 虚部]，收到 {value!r}') from exc
    if not math.isfinite(number.real) or not math.isfinite(number.imag):
        raise ValueError(f'{field} 须为有限数值')
    re, im = number.real + 0.0, number.imag + 0.0
    return complex(re, im) if im else re


def real_value(value, field):
    number = coefficient(value, field)
    if isinstance(number, complex):
        raise ValueError(f'{field} 须为实数，收到 {value!r}')
    return number


def _index(value, field):
    try:
        index = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'{field} 须为整数，收到 {value!r}') from exc
    if not isinstance(value, str) and index != value:
        raise ValueError(f'{field} 须为整数，收到 {value!r}')
    return index


def validate_calib(calib):
    """Normalize an inline model for numerical code without dropping metadata."""
    name = 'manybody.calib'
    if not isinstance(calib, dict):
        raise ValueError(f'{name} 须是映射，收到 {type(calib).__name__}')
    if 'file' in calib or 'arc' in calib:
        raise ValueError(f'{name} 接受行内模型 {{atoms, pairs}}；文件或 ARC 请用 manybody.build')
    raw_atoms = calib.get('atoms')
    if not isinstance(raw_atoms, (list, tuple)) or not raw_atoms:
        raise ValueError(f'{name}.atoms 为空——calib 至少要有一个原子')
    atoms = []
    for i, atom in enumerate(raw_atoms):
        field = f'{name}.atoms[{i}]'
        if not isinstance(atom, dict):
            raise ValueError(f'{field} 须是映射')
        pos = atom.get('pos')
        if not isinstance(pos, (list, tuple)) or len(pos) != 3 or any(v is None for v in pos):
            raise ValueError(f'{field}.pos 须是 (x,y,z) µm')
        atoms.append({**atom, 'id': _index(atom.get('id', i), field + '.id'),
                      'pos': [real_value(v, field + '.pos') for v in pos],
                      **{k: real_value(atom.get(k), field + '.' + k) for k in DRIVE_KEYS}})

    pairs = _normalize_pairs(calib.get('pairs'), len(atoms), name + '.pairs')
    terms = terms_from_pairs(pairs)
    given = calib.get('terms')
    if given is not None and (not isinstance(given, (tuple, list))
                              or sorted(map(str, given)) != sorted(terms)):
        # Older ARC exports put the requested channels here, including zero ones.
        legacy_arc = ('single_basis' in calib and isinstance(given, (tuple, list))
                      and all(t in ('I1', 'I2', 'I3') for t in given)
                      and set(terms).issubset(given))
        if not legacy_arc:
            raise ValueError(f'{name} 的 terms={given!r} 与数值推导 {terms} 不一致')
    out = {**calib, 'atoms': atoms, 'pairs': pairs, 'terms': terms,
           'source': str(calib.get('source') or 'explicit calib'),
           'dropped': list(calib.get('dropped') or []),
           'dropped_amp': dict(calib.get('dropped_amp') or {})}
    if 'bond_images' in calib:
        boundary = calib.get('boundary')
        if not isinstance(boundary, dict) or not boundary.get('vectors_um'):
            raise ValueError(f'{name}.bond_images 需要 boundary.vectors_um')
        out['bond_images'] = _normalize_pairs(calib['bond_images'], len(atoms),
                                               name + '.bond_images', images=True)
    return out


def _normalize_pairs(raw_pairs, n, name, *, images=False):
    if raw_pairs is not None and not isinstance(raw_pairs, (list, tuple)):
        raise ValueError(f'{name} 须是列表')
    pairs = []
    for k, pair in enumerate(raw_pairs or []):
        field = f'{name}[{k}]'
        if not isinstance(pair, dict):
            raise ValueError(f'{field} 须是映射')
        i, j = (_index(pair.get(key), field + '.' + key) for key in ('i', 'j'))
        if (i == j and not images) or not (0 <= i < n and 0 <= j < n):
            raise ValueError(f'{field} 的 (i,j)=({i},{j}) 越界或自耦合')
        normalized = {**pair, 'i': i, 'j': j,
                      'V': real_value(pair.get('V'), field + '.V'),
                      'J': coefficient(pair.get('J'), field + '.J'),
                      'A': coefficient(pair.get('A'), field + '.A')}
        for key in ('raw_V', 'raw_J', 'raw_A'):
            if key in pair:
                parse = real_value if key == 'raw_V' else coefficient
                normalized[key] = parse(pair[key], field + '.' + key)
        if isinstance(pair.get('info'), dict) and pair['info'].get('min_gap_mhz') == math.inf:
            normalized['info'] = {**pair['info'], 'min_gap_mhz': None}
        if images:
            d = pair.get('displacement_um')
            shift = pair.get('shift')
            if not isinstance(d, (list, tuple)) or len(d) != 3:
                raise ValueError(f'{field}.displacement_um 须为三元坐标')
            if not isinstance(shift, (list, tuple)) or not shift or any(type(x) is not int for x in shift):
                raise ValueError(f'{field}.shift 须为非空整数数组')
            if i == j and not any(shift):
                raise ValueError(f'{field} 须为非零自像')
            normalized.update(displacement_um=[real_value(x, field) for x in d],
                              R_um=real_value(pair.get('R_um'), field + '.R_um'), shift=list(shift))
            if normalized['R_um'] <= 0:
                raise ValueError(f'{field}.R_um 须为正数')
        pairs.append(normalized)
    return pairs


def _json_coefficient(value, *, all_complex_pairs=False):
    if isinstance(value, complex) or all_complex_pairs:
        return [float(value.real), float(value.imag)]
    return value


def encode_calib(calib, *, all_complex_pairs=False):
    """Write the numerical model in the JSON representation."""
    model = validate_calib(calib)
    for table in ('pairs', 'bond_images'):
        if table in model:
            model[table] = [{**pair, **{k: _json_coefficient(pair[k], all_complex_pairs=all_complex_pairs)
                                      for k in COMPLEX_PAIR_KEYS if k in pair}}
                            for pair in model[table]]
    if not all_complex_pairs:
        model.pop('terms')
    return model


def _encode_initial_model(psi0):
    if isinstance(psi0, dict):
        if psi0.get('kind') == 'ground_of' and psi0.get('calib') is not None:
            return {**psi0, 'calib': encode_calib(psi0['calib'])}
        if psi0.get('kind') == 'permutation_sector' and 'base' in psi0:
            return {**psi0, 'base': _encode_initial_model(psi0['base'])}
    return psi0


def encode_model_inputs(params):
    """Encode the finite model slots of a configuration or replay snapshot."""
    out = dict(params)
    if out.get('manybody.calib') is not None:
        out['manybody.calib'] = encode_calib(out['manybody.calib'])
    if 'manybody.psi0' in out:
        out['manybody.psi0'] = _encode_initial_model(out['manybody.psi0'])
    return out


def _fp_num(value):
    c = complex(value or 0.0)
    return round(c.real, 12) if c.imag == 0.0 else [round(c.real, 12), round(c.imag, 12)]


def calib_fingerprint(calib):
    """Fingerprint only the numerical model, in its existing field order."""
    payload = {
        'atoms': [[int(a['id']), [_fp_num(v) for v in a['pos']],
                   *(_fp_num(a.get(k)) for k in ('delta_mhz', 'Omega_mhz',
                                                'Omega_phase_rad', 'gamma_mhz'))]
                  for a in calib.get('atoms') or []],
        'pairs': [[int(p['i']), int(p['j']), *(_fp_num(coefficient(p.get(k), k)) for k in ('V', 'J', 'A'))]
                  for p in calib.get('pairs') or []],
    }
    boundary = calib.get('boundary') or {}
    if 'bond_images' in calib:
        payload['images'] = [[p['i'], p['j'], p['shift'],
                              *(_fp_num(coefficient(p.get(k), k)) for k in ('V', 'J', 'A'))]
                             for p in calib['bond_images']]
        payload['periods'] = boundary['vectors_um']
    elif boundary.get('periods_um') is not None:
        payload['periods'] = boundary['periods_um']
        payload['winding'] = [p.get('twist_winding') for p in calib['pairs']]
    blob = json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


def calib_summary(calib):
    pairs = calib.get('pairs') or []
    js = [abs(coefficient(p.get('J'), 'J')) for p in pairs]
    return {'n_atoms': len(calib.get('atoms') or []), 'n_pairs': len(pairs),
            'fingerprint': calib_fingerprint(calib), 'sum_abs_J': round(sum(js), 9),
            'max_abs_J': round(max(js, default=0.0), 9)}


def calib_receipt(calib, *, summary=None):
    boundary = calib.get('boundary') or {}
    tail = calib.get('tail_norm_bound', boundary.get('H_tail_norm_bound'))
    images = calib.get('bond_images')
    records = calib.get('pairs') or [] if images is None else images
    return {
        **(calib_summary(calib) if summary is None else summary),
        'n_dropped': len(calib.get('dropped') or []),
        'n_guarded': sum(int((p.get('info') or {}).get('n_guarded', 0))
                         for p in records),
        'n_images': len(records) if images is not None or boundary else 0,
        'n_wrapped_images': sum(any(p.get('shift') or p.get('twist_winding') or ()) for p in records),
        'boundary': boundary or None,
        'dropped': calib.get('dropped') or [],
        'dropped_amp': calib.get('dropped_amp') or {},
        'tail_norm_bound': None if tail is None else float(tail),
    }
