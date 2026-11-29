# -*- coding: utf-8 -*-
"""把 EL 的读出规格接到张量网络态上（**TN 形式**，不构造 (nx,ny,nz) 稠密数组）。

两个物理模型与 EL 原实现逐位一致，判据参数全部取自 EL 的原对象：

1. ``recapture.phase_space`` — 复用 ``src.core.grid_phase_space.PhaseSpaceReadout``：

       P = Σ_s Σ_r ρ_s(r) a_s(r) dv

   ``a_s`` 是 EL 的 ``acceptance = erf(v_th(r)/(σ_v√2))³``，即能量判据
   ``K+U_s(r) < 0`` 在热速度分布下的接受率（EL ``estimate`` 的系综分支）。
   TN 侧用 ``readout_tn.readout_acceptance``：把 ``a_s`` 做 TT 分解，
   与 MPS 做 ``⟨ψ|Â|ψ⟩`` 收缩，复杂度 O(N·χ²·r_A)，不再是 O(N³)。

2. ``recapture.projector`` / 显式束缚模 — 复用 ``grid_bound.bound_modes``
   给出的束缚模（``TrapBasis``），实验室帧含光子块规范相位：

       P = Σ_b |⟨b|ψ_phys⟩|²

   TN 侧用 ``readout_tn.readout_bound``（MPS-MPS 重叠）。

未接线（显式拒绝，不静默）：``detector`` / ``calibrated_readout`` /
``fluorescence`` 等另一套账目的读出。
"""
from __future__ import annotations

import numpy as np
import torch

from . import measure
from . import readout_tn as tnr
from .prepare import _field_options, _trap_field


# ----------------------------------------------------------------------
def _cores_of(mps):
    """MPS4（numpy，核为 3 维 ``(χl,d,χr)``）→ torch cores ``(B,χl,d,χr)``。

    ``readout_tn`` 一律按**批量**核做规范不变收缩，所以这里必须补上 batch 维；
    少了这一维会让 einsum 的 ``Buxa`` 对不上（历史 bug，CPU 读出一直报错）。
    """
    out = []
    for t in mps.tensors:
        a = np.asarray(t, complex)
        if a.ndim == 3:
            a = a[None]
        out.append(torch.as_tensor(a))
    return out


def build(states, fields, ext, g, *, t_max_ns=None):
    """→ 读出对象 dict 或 None；未接线的分支抛 NotImplementedError。"""
    spec = ext.get('recapture')
    if spec is None:
        return None

    if isinstance(spec, dict) and spec.get('phase_space') is not None:
        from src.core.grid_fields import _assemble_grid_fields
        from src.core.grid_phase_space import PhaseSpaceReadout
        ps = spec['phase_space'] if isinstance(spec['phase_space'], dict) else {}
        trap = _trap_field(fields, spec.get('field'), 'recapture.phase_space',
                           states=states, spec=spec)
        labels = spec.get('state_labels')
        wanted = [i for i, s in enumerate(states)
                  if labels is None or s.get('label') in labels]
        if not wanted:
            raise ValueError('recapture.phase_space.state_labels 未匹配任何态')
        energies = np.array([float(s['E_mhz']) for s in states])
        geo, _shift, ops = _assemble_grid_fields(
            [trap], energies - energies.min(), _field_options([trap], ext), g,
            compact=False)
        _f, raising, profile = ops[0]
        targets = [int(geo['p_center'] * len(states) + w) for w in wanted]
        temperature = ps.get('temperature_K', ext.get('thermal_K') or 1e-9)
        rd = PhaseSpaceReadout(
            g, geo['diag'], raising, targets, profile,
            temperature_K=temperature, mass_kg=g['mass_kg'],
            samples=int(ps.get('samples', 96)))
        # EL 的 ``grid_phase_space.acceptance`` 有一个轴序缺陷：``threshold`` 已
        # 经是 (nx,ny,nz,n_state)（``depth_per_point_mhz`` 也是这样），但
        # ``self.acceptance`` 又对它做了一次 ``moveaxis(...,0,-1)``，于是状态轴
        # 被转到倒数第二维（实测 (32,32,5,32) 而非 (32,32,32,5)）。这里**只做
        # 轴序归位**、不改数值，并在 report 里标注。
        acc = np.asarray(rd.acceptance)
        n_t = len(targets)
        axis_fix = None
        if acc.ndim == 4 and acc.shape[-1] != n_t:
            cand = [i for i, s in enumerate(acc.shape) if s == n_t]
            if len(cand) == 1:
                acc = np.moveaxis(acc, cand[0], -1)
                axis_fix = 'EL acceptance 轴序 %r -> 状态轴归位' % (acc.shape,)
        return dict(kind='phase_space', rd=rd,
                    columns=np.asarray(wanted, int),
                    acceptance=np.ascontiguousarray(acc),
                    depth_per_point=np.asarray(rd.depth_per_point_mhz),
                    criterion=str(ps.get('criterion', 'sharp')),
                    field=spec.get('field'),
                    report=dict(stage='recapture',
                                depth_mhz=[float(v) for v in
                                           np.atleast_1d(rd.depth_mhz)],
                                temperature_K=float(rd.temperature_K),
                                sigma_v_m_per_s=float(rd.sigma_v),
                                field=spec.get('field'),
                                states=[states[i]['label'] for i in wanted],
                                criterion=str(ps.get('criterion', 'sharp')),
                                acceptance_axis_fix=axis_fix,
                                representation='TN (TT of acceptance + MPS)'))

    proj = spec.get('projector') if isinstance(spec, dict) else None
    has_modes = isinstance(spec, dict) and (proj is not None
                                            or spec.get('max_modes') is not None)
    if has_modes:
        # 延迟到第一次 estimate（那时才知道读出时刻），构造与 grid2 完全相同的
        # 束缚模对象（TrapBasis / BoundSpectralProjector）。
        return dict(kind='bound', spec=dict(spec), states=states, fields=fields,
                    ext=ext, g=g, mode_cache=None,
                    report=dict(stage='recapture',
                                field=spec.get('field'),
                                criterion='bound_mode_projection',
                                representation='TN (MPS-MPS overlap)'))

    raise NotImplementedError(
        '[tn] recapture 只接线了 phase_space 与 projector/束缚模 两条分支；'
        'detector / calibrated_readout / fluorescence 属于另一套账目，尚未接线。'
        '拒绝静默换判据。')


# ----------------------------------------------------------------------
def _build_modes(rdo, t_ns):
    """按 grid2 的同一路径构造束缚模（``grid_bound.bound_modes``）。"""
    if rdo['mode_cache'] is not None:
        return rdo['mode_cache']
    from src.core.grid_bound import bound_modes
    from src.core.grid_modes import _trap_modes  # noqa: F401  (保持同一语义)
    spec, states, fields, ext, g = (rdo['spec'], rdo['states'], rdo['fields'],
                                    rdo['ext'], rdo['g'])
    trap = _trap_field(fields, spec.get('field'), 'recapture',
                       states=states, spec=spec)
    labels = spec.get('state_labels')
    if labels is None:
        raise ValueError('[tn] 束缚模读出须显式给 recapture.state_labels')
    by_label = {s['label']: i for i, s in enumerate(states)}
    missing = [l for l in labels if l not in by_label]
    if missing:
        raise ValueError('[tn] recapture.state_labels 未匹配：%r' % missing)
    indices = [by_label[l] for l in labels]
    energies = np.array([float(s['E_mhz']) for s in states])
    from src.core.grid_fields import _assemble_grid_fields
    order = ext.get('M')
    if isinstance(order, (list, tuple)):
        freqs = list(dict.fromkeys(f['omega_L_mhz'] for f in fields))
        order = order[freqs.index(trap['omega_L_mhz'])]
    compact = ext.get('subspace') == 'exact' or spec.get('projector') is not None
    geo, shift, ops = _assemble_grid_fields(
        [trap], energies - energies.min(), dict(M=order), g, compact=compact)
    center = geo['p_center'] * len(states)
    levels, modes = bound_modes(
        g, geo, shift, ops, center + np.asarray(indices),
        float(spec.get('amplitude', 1.0)),
        max_modes=int(spec.get('max_modes', 64)),
        edge_tolerance=float(spec.get('edge_tolerance', 0.01)),
        check_cancel=lambda: False, compact=compact,
        projector=spec.get('projector') is not None,
        anchor=spec.get('anchor'))
    rdo['mode_cache'] = (modes, np.asarray(indices, int), float(t_ns))
    return rdo['mode_cache']


def mode_list(modes, n_take=None):
    """把 TrapBasis 展开成 [(3-D 复场, 物理内态号)]，实验室帧。"""
    total = len(modes)
    take = total if n_take is None else min(int(n_take), total)
    out = []
    for m in range(take):
        ids, wave = modes.sample(m)
        for j, internal in enumerate(ids):
            out.append((wave[..., j], int(internal)))
    return out


# ----------------------------------------------------------------------
def estimate(rdo, mps, eng, t_ns, dv):
    """单条轨迹（MPS4）的读出概率。"""
    if rdo is None:
        return 0.0
    cores = _cores_of(mps)
    return float(estimate_cores(rdo, cores, eng, t_ns, dv)[0])


def estimate_cores(rdo, cores, eng, t_ns, dv):
    """批量（torch cores, (B,χ,d,χ)）读出概率，返回 (B,)。"""
    if rdo is None:
        return np.zeros(int(cores[0].shape[0]))
    if rdo['kind'] == 'phase_space':
        if rdo.get('criterion') == 'acceptance':
            return tnr.readout_acceptance(
                cores, eng, rdo['acceptance'], rdo['columns'], float(dv))
        # EL 生产路径的锐判据（1[k²·kc < depth_s(r)]）
        return tnr.readout_sharp(
            cores, eng, rdo['depth_per_point'], rdo['columns'], float(dv))
    # 束缚模
    modes, indices, tv = _build_modes(rdo, t_ns)
    pairs = mode_list(modes)
    waves = [w for w, _lv in pairs]
    lvls = [lv for _w, lv in pairs]
    return tnr.readout_bound(cores, eng, waves, lvls, float(dv), t_ns=float(t_ns))
