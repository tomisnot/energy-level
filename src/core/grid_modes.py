"""束缚模初态的构造与分派（两个引擎共用的公共模块）。

`grid2`（生产引擎）与 `archive/evolve_grid_legacy.py`（历史归档）都从这里取，
所以**没有任何一方拥有它**：它是库的公共物理，不是旧引擎的私有实现。

这里只做"给定场与温度，产出初态（谐振 / 束缚模抽样 / 谱投影）"，
不含任何引擎状态。
"""
import numpy as np
import scipy.sparse as sp

from src.core.evolve_util import CONV, as_vector
from src.core.grid_fields import _assemble_grid_fields, _decay_channels
from src.core.grid_bound import bound_modes
from src.core.grid_bound_modes import TrapBasis
from src.core.grid_bound_projection import BoundSpectralProjector
from src.core.grid_geometry import (absorber_layer, field_profile, grid_from_spec,
                                    spatial_geometry, wave_k)
from src.core.grid_subspace import ReachableBlocks
from src.core.sambe import _m_analytic, photon_geometry

ENV_FLOOR = 1e-8


def _trap_modes(spec, states, fields, external, grid, tv, initial, check_cancel, cache,
                reports=None, stage=None):
    from src.core.grid_bound import bound_modes, laboratory_modes
    from src.core.grid_bound_modes import TrapBasis
    from src.core.grid_bound_projection import BoundSpectralProjector

    if not isinstance(spec, dict):
        raise ValueError('grid prepare / recapture 须为字典')
    traps = [f for f in fields if f.get('label') == spec.get('field')]
    if len(traps) != 1 or (traps[0].get('space') or {}).get('kind') != 'gaussian':
        raise ValueError('grid prepare / recapture.field 须唯一指向一束高斯阱光')
    labels = spec.get('state_labels')
    if labels is None:
        indices = list(np.flatnonzero(initial))
        if len(indices) != 1:
            raise ValueError('grid 叠加初态下须显式设置束缚态 state_labels')
    else:
        state_by_label = {s['label']: i for i, s in enumerate(states)}
        if (not isinstance(labels, (list, tuple)) or not labels
                or len(set(labels)) != len(labels)
                or any(label not in state_by_label for label in labels)):
            raise ValueError('grid state_labels 须为当前基组中的唯一态名列表')
        indices = [state_by_label[label] for label in labels]
    energies = np.array([float(s['E_mhz']) for s in states])
    order = external.get('M')
    if isinstance(order, (list, tuple)):
        frequencies = list(dict.fromkeys(f['omega_L_mhz'] for f in fields))
        order = order[frequencies.index(traps[0]['omega_L_mhz'])]
    reduction = spec.get('reduction')
    if reduction is not None and not isinstance(reduction, dict):
        raise ValueError('grid reduction 须为字典')
    projection = spec.get('projector')
    if projection is not None and (stage != 'recapture' or reduction is not None):
        raise ValueError('grid projector 需要单独配置于 recapture')
    compact = external.get('subspace') == 'exact' or reduction is not None or projection is not None
    geo, shift, ops = _assemble_grid_fields(
        traps, energies - energies.min(), dict(M=order), grid, compact=compact)
    graph = ReachableBlocks(ops, geo['dim'])
    projector = (BoundSpectralProjector(projection, geo, grid, tv, len(states), check_cancel,
                                        backend=external.get('projector_backend'))
                 if projection is not None else None)
    tolerance = float(spec.get('edge_tolerance', 0.01))
    if not np.isfinite(tolerance) or not 0.0 < tolerance < 1.0:
        raise ValueError('grid edge_tolerance 须在 (0,1) 内')
    amplitude = float(spec.get('amplitude', 1.0))
    center = geo['p_center'] * len(states)
    eigenvalues = []
    eigenvectors = []
    reduction_key = None if reduction is None else (
        float(reduction.get('tolerance', 0)), float(reduction.get('window_ns', 0)),
        bool(reduction.get('fallback_exact', True)))
    groups = {}
    components = graph.labels((0,))
    for idx in indices:
        groups.setdefault(components[center + idx], []).append(idx)
    if projector is not None:
        # A bound window is anchored at the lowest target of its group. Targets in
        # another hyperfine manifold (gigahertz apart while the trap depth is tens
        # of megahertz) would fall outside that window and silently project to
        # zero, and the projector cannot split them because its blocks must not
        # share columns. Refuse instead of returning a wrong zero.
        # Group by the quantum-number labels, not by an absolute energy bucket:
        # rounding E/1000 shifts with the overall energy zero point, so adding a
        # constant to every level would fake a cross-manifold error.  Fall back to
        # the RELATIVE energy span (which is translation invariant) for inputs
        # that carry no quantum numbers.
        def _manifold_key(i):
            s = states[i]
            if all(s.get(k) is not None for k in ('n', 'l', 'j')):
                return (int(s['n']), int(s['l']), float(s['j']), s.get('F'))
            return None

        keys = {_manifold_key(i) for i in indices}
        if None not in keys and len(keys) > 1:
            raise ValueError(
                'grid recapture.projector 的 state_labels 跨越了 %d 个超精细流形'
                '（能量相差 GHz 量级，而阱深只有几十 MHz）。投影读出只接受同一流形'
                '（同一束缚窗）的目标；请按流形分别给 state_labels，或改用显式束缚模'
                % len(keys))
        if None in keys:
            span = float(np.max(energies[indices]) - np.min(energies[indices]))
            if span > 1000.0:
                raise ValueError(
                    'grid recapture.projector 的 state_labels 相对能量跨度 %.6g MHz'
                    '（阱深只有几十 MHz），投影读出只接受同一束缚窗的目标'
                    % span)
    for group in groups.values():
        targets = tuple(sorted(group))
        idx = min(targets, key=energies.__getitem__)
        max_modes = 64 if projector is not None else int(spec.get('max_modes', 64))
        key = (traps[0]['label'], targets, amplitude, max_modes, tolerance, compact, reduction_key,
               projector is not None)
        if key not in cache:
            report = {}
            levels, modes = bound_modes(
                grid, geo, shift, ops, center + np.asarray(targets), amplitude,
                max_modes=max_modes, edge_tolerance=tolerance,
                check_cancel=check_cancel, fft_workers=external.get('fft_workers'),
                compact=compact, graph=graph, reduction=reduction, report=report,
                projector=projector is not None,
                # ``anchor`` may sit inside ``projector`` or at the ``recapture``
                # level; both must be honoured, otherwise the bound window falls
                # back to anchoring at the lowest target channel and the weight
                # collapses to ~0 (silent wrong answer, not an error).
                anchor=((projection.get('anchor') if projection is not None else None)
                        or (spec.get('anchor') if isinstance(spec, dict) else None)),
                inverse_mode=external.get('inverse_mode'),
                inverse_rtol=external.get('inverse_rtol'),
                far_split=external.get('far_split'),
                inverse_basis=external.get('inverse_basis'),
                inverse_backend=external.get('inverse_backend'),
                # The readout's own backend, never inferred from the propagation
                # backend: the bound operator is a SciPy LinearOperator, so a cupy
                # vector handed to it dies in ``np.asarray``.
                backend=external.get('projector_backend'))
            cache[key] = levels, modes, report
        levels, modes, report = cache[key]
        if reports is not None:
            target_labels = [states[i].get('label', str(i)) for i in targets]
            reports.append(dict(stage=stage, field=traps[0]['label'],
                                state=states[idx].get('label', str(idx)),
                                state_labels=target_labels, **report))
        if levels is not None:
            eigenvalues.extend((energies[idx] - energies[indices[0]]) + levels)
        eigenvectors.append(modes)
    if projector is not None:
        projector.install(eigenvectors)
        modes = projector
    elif compact:
        modes = TrapBasis(eigenvectors, geo, shift, grid, tv, len(states))
    else:
        modes = laboratory_modes(np.concatenate(eigenvectors), geo, shift, grid, tv, len(states))
    return np.asarray(eigenvalues), modes
