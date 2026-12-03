# -*- coding: utf-8 -*-
"""运行的**模型槽**（model）：与多体 calib 同槽位、同操作，内部 schema 按 kind 多态。

口径见 docs/运行统一-数据结构调查与提案-2026-11-21.md：

    kind in {'single','pair','many-time','many-eq'}      # 唯一的判别子
    model = "这次运行在模拟什么"，一个 dict，按 kind 有不同字段：
        many-*  : {kind, atoms, pairs, terms, source, dropped}      # 就是 calib + kind
        single  : {kind, levels, field, drives, decays, decay_index}
        pair    : 上面 + geometry{R_um, theta_deg, phi_deg}
    payload = 时间轴、初态与读出，或平衡态请求。

约束不是"字段一样"，而是**同一组操作可用**：
    validate_model / model_fingerprint / model_summary / model_receipt
四个操作对每种 kind 都有实现；多体分支直接委托 calib 的那四个（runspec_mb）。
"""
import hashlib
import json

import numpy as np

RUN_KINDS = ('single', 'pair', 'many-time', 'many-eq')
MANY_KINDS = ('many-time', 'many-eq')
EQ_WANTS = ('gs', 'thermal', 'dos', 'spectrum')
EXTERNAL_BOUNDARIES = (
    'initial_mI', 'thermal_K', 'prepare', 'recapture', 'detector',
    'fluorescence', 'calibrated_readout', 'thermal_rr',
    'sigma_um', 'center_um', 'k0_xyz_per_um',
)


# =====================================================================
# 1. 判别子
# =====================================================================
def run_kind(snapshot):
    """配置快照 → kind（**唯一产出点**）。

    向后兼容：只看 dynamic.mode（老存档一定有它），不要求新键存在。
    """
    p = snapshot or {}
    try:
        mode = int(p.get('dynamic.mode') or 0)
    except (TypeError, ValueError):
        mode = 0
    if mode == 1:
        return 'pair'
    if mode != 2:
        return 'single'
    want = str(p.get('manybody.want') or '').strip().lower()
    return 'many-eq' if want in EQ_WANTS else 'many-time'


def is_many_kind(kind):
    return str(kind) in MANY_KINDS


def nbody_of(kind):
    """kind → 引擎分派用的 nbody 串（_ENGINE_TABLE 的键）。"""
    kind = str(kind)
    if kind in MANY_KINDS:
        return 'many'
    return 'pair' if kind == 'pair' else 'single'


def kind_of_run(run):
    """RunSpec / 卡片视图 → kind。

    旧 pickle、旧卡片没有 kind：按 equilibrium → nbody → two_body 推，
    与 run_kind(snapshot) 同口径（这正是"旧数据也能读"的兼容口）。
    """
    if not isinstance(run, dict):
        return 'single'
    kind = run.get('kind')
    if kind in RUN_KINDS:
        return kind
    if run.get('equilibrium') or str(run.get('want') or '').lower() in EQ_WANTS:
        return 'many-eq'
    if str(run.get('nbody') or '') == 'many':
        return 'many-time'
    if run.get('two_body'):
        return 'pair'
    return 'single'


def kind_of_model(model):
    if isinstance(model, dict) and model.get('kind') in RUN_KINDS:
        return model['kind']
    return 'single'


# =====================================================================
# 2. 单体/两体的模型（elementary model）
# =====================================================================
def _level_row(s):
    row = {'n': int(s.get('n')), 'l': int(s.get('l')), 'j': float(s.get('j')),
           'kind': s.get('kind'), 'E_mhz': float(s['E_mhz']),
           'label': str(s.get('label'))}
    if s.get('kind') == 'F':
        row['F'] = s.get('F')
        row['mF'] = s.get('mF')
    else:
        row['m'] = None if s.get('m') is None else float(s.get('m'))
    if s.get('mI') is not None:
        row['mI'] = float(s['mI'])
    return row


def elementary_model(params, states, is_pair, *, atom=None):
    """Serializable physical inputs for the selected atomic basis."""
    p = params or {}
    external = p.get('dynamic.external') or {}
    mass = external.get('mass_kg', getattr(atom, 'mass', None))
    model = {
        'kind': 'pair' if is_pair else 'single',
        'levels': [_level_row(s) for s in (states or [])],
        'atom': {'species': type(atom).__name__ if atom is not None else None,
                 'mass_kg': float(mass) if mass is not None else None},
        'field': {'B_gauss': float(p.get('field.B_gauss') or 0.0),
                  'E_vpcm': float(p.get('field.E_vpcm') or 0.0)},
        'drives': {atom: list(p.get('dynamic.waves_%s' % atom) or [])
                   for atom in (('A', 'B') if is_pair else ('single',))},
        'decay_index': int(p.get('dynamic.decay_index') or 0),
        'decays': list(p.get('dynamic.decays') or []),
        'bbr_temperature_K': float(external.get('bbr_temperature_K') or 0.),
        'field_loss': p.get('dynamic.field_loss'),
        'source': 'snapshot',
    }
    if external.get('gravity_m_s2') is not None:
        from .grid_geometry import gravity_acceleration

        acceleration = gravity_acceleration(external['gravity_m_s2'])
        if acceleration.any():
            model['gravity_m_s2'] = acceleration.tolist()
    if is_pair:
        model['geometry'] = {'R_um': float(p.get('dynamic.pair.R_um') or 0.0),
                             'theta_deg': float(p.get('dynamic.pair.theta_deg') or 0.0),
                             'phi_deg': float(p.get('dynamic.pair.phi_deg') or 0.0)}
    return model


def validate_model(model):
    """规范化 + 拒绝面。返回**新** dict（不改入参）。"""
    if not isinstance(model, dict):
        raise ValueError('model 须是映射，收到 %s' % type(model).__name__)
    kind = model.get('kind')
    if kind in MANY_KINDS:
        from .manybody.runspec_mb import validate_calib
        return dict(validate_calib(model), kind=kind)
    if kind not in ('single', 'pair'):
        raise ValueError('model.kind 须为 %s 之一，收到 %r'
                         % ('/'.join(RUN_KINDS), kind))
    levels = model.get('levels')
    if not isinstance(levels, (list, tuple)) or not levels:
        raise ValueError('model.levels 为空——单体/两体模型至少一个能级')
    clean = dict(model)
    clean['levels'] = [_level_row(dict(lv)) for lv in levels]
    drives = model.get('drives') or {}
    if not isinstance(drives, dict):
        raise ValueError('model.drives 须是 {atom: [wave, ...]}')
    clean['drives'] = {str(k): list(v or []) for k, v in drives.items()}
    if kind == 'pair':
        geo = dict(model.get('geometry') or {})
        r = float(geo.get('R_um') or 0.0)
        if not (r > 0.0):
            raise ValueError('model.geometry.R_um 须 > 0（当前 %r）' % r)
        clean['geometry'] = {'R_um': r,
                             'theta_deg': float(geo.get('theta_deg') or 0.0),
                             'phi_deg': float(geo.get('phi_deg') or 0.0)}
    return clean


# =====================================================================
# 3. 指纹 / 摘要 / 回执
# =====================================================================
def _canonical(model):
    if is_many_kind(kind_of_model(model)):
        from .manybody.runspec_mb import calib_fingerprint
        return {'many': calib_fingerprint(model)}
    physical = ('kind', 'atom', 'levels', 'field', 'drives', 'decay_index', 'decays',
                'bbr_temperature_K', 'field_loss', 'geometry', 'gravity_m_s2')
    return {name: model[name] for name in physical if name in model}


def _json_number(value):
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    raise TypeError('%s 无法序列化为模型数据' % type(value).__name__)


def model_fingerprint(model):
    """Hash the physical description, including the full waveforms."""
    blob = json.dumps(_canonical(model), sort_keys=True,
                      separators=(',', ':'), ensure_ascii=True, default=_json_number).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


def model_summary(model):
    """卡片一句话用的事实（不含通道、不含数组）。"""
    kind = kind_of_model(model)
    if kind in MANY_KINDS:
        from .manybody.runspec_mb import calib_summary
        out = dict(calib_summary(model))
        out['kind'] = kind
        return out
    out = model_receipt(model)
    out.pop('drives_by_atom')
    return out

def model_receipt(model):
    """**现算**的事实（指纹、条数、几何、逐通道波数）——不存副本、不会漂。"""
    kind = kind_of_model(model)
    if kind in MANY_KINDS:
        from .manybody.runspec_mb import calib_receipt
        out = dict(calib_receipt(model))
        out['kind'] = kind
        return out
    drives = model.get('drives') or {}
    out = {'kind': kind,
           'fingerprint': model_fingerprint(model),
           'n_levels': len(model.get('levels') or []),
           'drives_by_atom': {str(k): len(v or []) for k, v in drives.items()},
           'n_waves': sum(len(v or []) for v in drives.values()),
           'n_decays': len(model.get('decays') or []),
           'decay_index': int(model.get('decay_index') or 0)}
    if kind == 'pair':
        out['geometry'] = dict(model.get('geometry') or {})
    if 'gravity_m_s2' in model:
        out['gravity_m_s2'] = list(model['gravity_m_s2'])
    return out


# =====================================================================
# 4. 装进 RunSpec / 卡片视图
# =====================================================================
def attach(run, params, states=None, is_pair=False, kind=None, *, atom=None):
    """给 RunSpec 补 kind / model / payload（就地，幂等）。返回 run。

    kind 可由调用方显式给：build_run 支持用 two_body 形参**覆盖**
    dynamic.mode（扫描/脚本会用），那种情况下快照推出来的 kind 不是真值。
    """
    kind = kind or run_kind(params)
    run['kind'] = kind
    run.setdefault('nbody', nbody_of(kind))
    if run.get('model') is None:
        if is_many_kind(kind):
            calib = run.get('calib')
            run['model'] = (dict(calib, kind=kind) if isinstance(calib, dict)
                            else {'kind': kind})
        else:
            run['model'] = elementary_model(params, states or run.get('states') or [],
                                            is_pair or kind == 'pair', atom=atom)
    if run.get('payload') is None:
        payload = {'psi0': run.get('psi0')}
        if kind == 'many-eq':
            payload.update(want=run.get('want'), betas=run.get('betas'),
                           backend=run.get('method'))
        else:
            payload['time_ns'] = (params or {}).get('dynamic.time_ns')
            if kind == 'pair':
                payload.update(psi0_A=run.get('psi0_A'),
                               psi0_B=run.get('psi0_B'),
                               psi0_pair=run.get('psi0_pair'))
            elif kind == 'single':
                external = (params or {}).get('dynamic.external') or {}
                boundaries = {key: external[key] for key in EXTERNAL_BOUNDARIES
                              if external.get(key) is not None}
                if boundaries:
                    payload['boundaries'] = boundaries
        run['payload'] = payload
    return run
