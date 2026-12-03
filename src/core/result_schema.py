# -*- coding: utf-8 -*-
"""结果层：**basis 语义与 data_schema 的唯一出口**。

口径（docs/运行统一-数据结构调查与提案-2026-11-21.md §3.4）：

    result = {
      run_kind,                       # 与 run.kind 同口径
      basis: {semantics, labels, dimension},
      quantities: {pops, loss, ...},  # 原名不动
      data_schema: {...},
    }

basis.semantics 把上一版靠 'index' in labels[0] 的**猜测**变成**声明**：
    level          单体：一列 = 一个原子能级
    configuration  两体（能级对 N²）或多体（集体位串 2^N）
    site           多体逐原子占据

data_schema 对多体由 engines 内的 describe_result 生成（在这里只补 basis）；
对单体/两体由本模块的 describe_elementary 生成（同一个 version=1 结构）。
"""
import numpy as np

from .run_model import kind_of_model, kind_of_run

LEVEL = 'level'
CONFIGURATION = 'configuration'
SITE = 'site'


def semantics_of(kind):
    if kind == 'single':
        return LEVEL
    if kind == 'pair':
        return CONFIGURATION
    return SITE


def _labels(result):
    out = []
    for i, item in enumerate(result.get('states') or []):
        if isinstance(item, dict):
            out.append(str(item.get('label', i)))
        else:
            out.append(str(item))
    return out


def _dimension(result, labels):
    pops = result.get('pops')
    if pops is not None:
        try:
            return int(np.asarray(pops).shape[1])
        except (TypeError, ValueError, IndexError):
            pass
    return len(labels) or int(result.get('n_atoms') or 0)


def semantics_of_result(kind, result):
    """这一列到底是什么（**声明**，不猜）。

    单体：能级；两体：能级对；多体含时：构型（或逐原子占据，由 pops_kind 定）；
    多体平衡态：没有 pops，列是**原子**（n_atom/corr 沿 site 轴）。
    """
    if kind in ('single', 'pair'):
        return semantics_of(kind)
    if kind == 'many-eq':
        return SITE
    return SITE if result.get('pops_kind') == 'site_occupation' else CONFIGURATION


def basis_of(kind, result):
    """结果 → {semantics, labels, dimension}（不猜：semantics 由 kind 决定）。"""
    labels = _labels(result)
    return {'semantics': semantics_of_result(kind, result),
            'labels': labels, 'dimension': _dimension(result, labels)}


def _append(descriptors, result, path, quantity, axes, unit='1', **extra):
    """按路径取值；空数组不声明（与 describe_result 的 add() 同语义）。"""
    node = result
    for key in str(path).split('.'):
        node = node.get(key) if isinstance(node, dict) else None
    if node is None:
        return
    try:
        array = np.asarray(node)
    except (TypeError, ValueError):
        return
    if array.size == 0:
        return
    descriptors[path] = dict(quantity=quantity, axes=list(axes), unit=unit, **extra)


def describe_elementary(result, model=None):
    """单体/两体的 data_schema（与多体 describe_result 同构，version=1）。"""
    kind = kind_of_model(model) if model else 'single'
    semantics = semantics_of(kind)
    basis = basis_of(kind, result)
    n = int(basis['dimension'] or 0)
    descriptors = {}
    _append(descriptors, result, 'pops',
            'level_population' if semantics == LEVEL else 'configuration_probability',
            ('time', semantics), summary=dict(mode='top', n=8, labels='states'))
    for key in ('loss', 'loss_A', 'loss_B'):
        quantity = 'modeled_probability_loss' if key == 'loss' and 'radiative_loss' in result else 'physical_loss'
        _append(descriptors, result, key, quantity, ('time',))
    _append(descriptors, result, 'radiative_loss', 'atomic_basis_exit_probability', ('time',))
    _append(descriptors, result, 'recapture_probability', 'bound_state_probability', ())
    _append(descriptors, result, 'recapture_stderr', 'standard_error', ())
    _append(descriptors, result, 'recapture_omitted_population', 'omitted_population', ())
    _append(descriptors, result, 'recapture_series.probability', 'bound_state_probability', ('time',))
    _append(descriptors, result, 'recapture_series.stderr', 'standard_error', ('time',))
    _append(descriptors, result, 'recapture_series.omitted_population', 'omitted_population', ('time',))
    _append(descriptors, result, 'recapture_probability_ensemble', 'bound_state_probability', ())
    _append(descriptors, result, 'recapture_stderr_ensemble', 'standard_error', ())
    _append(descriptors, result, 'recapture_sigma_v_um_per_ns', 'velocity_spread_um_per_ns', ())
    _append(descriptors, result, 'recapture_mean_k_per_um', 'mean_wave_vector_per_um', ())
    _append(descriptors, result, 'absorbed_fraction', 'escaped_norm_fraction', ())
    _append(descriptors, result, 'recapture_projection.lower', 'spectral_probability_lower_bound', ())
    _append(descriptors, result, 'recapture_projection.upper', 'spectral_probability_upper_bound', ())
    _append(descriptors, result, 'recapture_projection.absolute_error', 'spectral_probability_error', ())
    _append(descriptors, result, 'detector.probability', 'region_population', ('time',))
    _append(descriptors, result, 'detector.stderr', 'standard_error', ('time',))
    _append(descriptors, result, 'fluorescence.bright_probability', 'measurement_probability', ())
    _append(descriptors, result, 'fluorescence.bright_stderr', 'standard_error', ())
    _append(descriptors, result, 'fluorescence.mean_counts', 'photon_count', ())
    _append(descriptors, result, 'fluorescence.mean_counts_stderr', 'standard_error', ())
    _append(descriptors, result, 'fluorescence.count_variance', 'variance', ())
    _append(descriptors, result, 'fluorescence.unresolved_loss_probability', 'physical_loss', ())
    _append(descriptors, result, 'fluorescence.bright_upper_from_unresolved_loss',
            'measurement_probability_upper_bound', ())
    if 'calibrated_readout' in result:
        event = result['calibrated_readout']['event_probability']
        axes = ('time',) if np.ndim(event) else ()
        _append(descriptors, result, 'calibrated_readout.event_probability', 'event_probability', axes)
        _append(descriptors, result, 'calibrated_readout.bright_probability', 'measurement_probability', axes)
        _append(descriptors, result, 'calibrated_readout.bright_stderr', 'standard_error', axes)
    _append(descriptors, result, 'thermal_rr.probability', 'recapture_probability', ('time',))
    _append(descriptors, result, 'thermal_rr.sem', 'standard_error', ('time',))
    # 外态引擎（grid）把位置/动量写成 observables.*；不声明就会被卡片**静默丢掉**。
    for key, unit in (('z_mean_um', 'µm'), ('k_mean_per_um', '1/µm'),
                      ('k_var_per_um2', '1/µm²'), ('k2_mean_per_um2', '1/µm²'),
                      ('k_ens_var_per_um2', '1/µm²'), ('internal_norm', '1')):
        _append(descriptors, result, 'observables.' + key, 'observable', ('time',), unit)
    result['basis'] = basis
    result['data_schema'] = dict(
        version=1,
        quantities=descriptors,
        axes=dict(time=dict(field='t', unit='ns'),
                  level=dict(field='states', size=n),
                  configuration=dict(field='states', size=n)),
        approximation=None,
    )
    return result


def finalize_result(run, result):
    """引擎结果 → 补 run_kind / basis / data_schema（幂等；多体只补 basis）。"""
    if not isinstance(result, dict):
        return result
    kind = kind_of_run(run)
    result.setdefault('run_kind', kind)
    existing = result.get('basis')
    if isinstance(existing, dict):
        # 多体引擎已经用 basis 声明**计算基**（kind/bit_order/indices/dim）；
        # 这里补"列语义"，不覆盖它（indices/bit_order 仍被末端解码消费）。
        # labels 不补：多体的列标签可能有 2^N 个，卡片另有 states 字段。
        existing.setdefault('semantics', semantics_of_result(kind, result))
        existing.setdefault('dimension',
                            _dimension(result, _labels(result)))
    else:
        result['basis'] = basis_of(kind, result)
    if result.get('data_schema') is None and kind in ('single', 'pair'):
        describe_elementary(result, (run or {}).get('model') or {'kind': kind})
    return result
