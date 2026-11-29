# -*- coding: utf-8 -*-
"""把 EL 的 ``external.prepare`` 解析成**逐轨迹的参数化初态**。

``tn`` 引擎的初态是解析高斯（中心 / 密度宽度 / 平均动量 / 内部态向量），
不是网格上的稠密波函数，所以这里只复用 EL **推导参数**的那部分代码：

* ``kind='harmonic'``      —— ``grid_harmonic.trap_harmonic_state``（场曲率→阱深→σ），
  与 grid2 用的是同一条标量链；温度带来的动量按 ``sigma_k = sqrt(m kT)/hbar``
  逐轨迹抽样（高斯的动量宽度，与 grid2 的 ``thermal_K`` 同口径），并在报告里
  声明这是**谐振近似**（EL 要求必须声明）。
* ``kind='gaussian_mixture'`` —— ``grid2.gaussian_mixture`` 的表格（中心/密度宽度/
  平均动量/权重），逐行一个纯高斯轨迹，行权重即轨迹权重。这是**精确**的混合
  态表示（每个分量是纯态）。
* ``kind='gibbs'``         —— 未接线：grid2 的 Gibbs 是"半玻尔兹曼 Lanczos 采样
  **网格波函数**"，输出是稠密张量而非参数化高斯；参数化的等价物请用
  ``gaussian_mixture`` 表（两者描述同一个 Gibbs 态，只是表示不同）。

返回的 ``specs`` 每项是 ``dict(sigma=(3,), centre=(3,), k0=(3,), psi0=向量或标签)``。
"""
from __future__ import annotations

import numpy as np


def _trap_field(fields, label, where, states=None, spec=None):
    """优先用 ``spec['trap']`` 独立构造；否则从 ``fields`` 里按 label 找。"""
    if isinstance(spec, dict) and spec.get('trap') is not None and states is not None:
        return trap_from_spec(states, spec['trap'], where)
    traps = [f for f in fields if f.get('label') == label]
    if len(traps) != 1 or (traps[0].get('space') or {}).get('kind') != 'gaussian':
        raise ValueError('%s 的 field=%r 须唯一指向一束高斯阱光'
                         '（或用 trap= 直接给物理参数）' % (where, label))
    return traps[0]


def _field_options(fields, ext):
    """与 grid2._field_options 同义：M 可以是按载频的列表。"""
    orders = ext.get('M')
    if not isinstance(orders, (list, tuple)):
        return ext
    carriers = list(dict.fromkeys(f['omega_L_mhz'] for f in fields))
    if len(carriers) != len(orders):
        raise ValueError('dynamic.external.M 列表须与光场载频数一致')
    by_carrier = dict(zip(carriers, orders))
    selected = dict.fromkeys(f['omega_L_mhz'] for f in fields)
    return dict(ext, M=[by_carrier[f] for f in selected])


def harmonic_sigma(states, fields, ext, g, spec):
    """阱深 → (sigma_um per axis, nbar, omega_hz, depth_mhz)。"""
    from src.core.grid_fields import _assemble_grid_fields
    from src.core.grid_harmonic import trap_harmonic_state
    from src.core.grid_phase_space import derive_depth_mhz
    trap = _trap_field(fields, spec.get('field'), 'prepare.kind=harmonic')
    labels = spec.get('state_labels')
    target = [i for i, s in enumerate(states)
              if labels is None or s.get('label') in labels]
    if not target:
        raise ValueError('prepare.kind=harmonic 的 state_labels 未匹配任何态')
    energies = np.array([float(s['E_mhz']) for s in states])
    geo, _shift, ops = _assemble_grid_fields(
        [trap], energies - energies.min(), _field_options([trap], ext), g,
        compact=False)
    _f, raising, _profile = ops[0]
    depth = derive_depth_mhz(geo['diag'], raising,
                             int(geo['p_center'] * len(states) + target[0]))
    space = trap['space']
    waist = float(space.get('w0_um') or space.get('w0') or 1.0)
    wavelength = 2.99792458e8 / (float(trap['omega_L_mhz']) * 1e6) * 1e9
    temperature = float(spec.get('temperature_K',
                                 ext.get('thermal_K') or 0.0))
    sigma, nbar, omega = trap_harmonic_state(
        depth_mhz=depth, waist_um=waist, wavelength_nm=wavelength,
        mass_kg=g['mass_kg'], temperature_K=temperature)
    return np.asarray(sigma, float), np.asarray(nbar, float), np.asarray(omega, float), float(depth)


def resolve(states, fields, ext, g):
    """→ dict(kind, n_traj, specs, weights, report, warnings)。"""
    spec = ext.get('prepare')
    warnings = []
    report = None
    sigma0 = np.array([float(ext.get('sigma_x_um') or 0.1),
                       float(ext.get('sigma_y_um') or 0.1),
                       float(ext.get('sigma_z_um') or 0.1)])
    k00 = np.asarray(ext.get('k0_xyz_per_um')
                     or [ext.get('k0_per_um', 0.0)] * 3, float)
    centre0 = np.zeros(3)

    if not isinstance(spec, dict) or not spec:
        return dict(kind=None, n_traj=max(1, int(ext.get('n_traj') or 1)),
                    specs=[dict(sigma=sigma0, centre=centre0, k0=k00,
                                psi0=None)] * max(1, int(ext.get('n_traj') or 1)),
                    weights=None, report=None, warnings=warnings)

    kind = str(spec.get('kind', ''))
    if kind == 'gaussian_mixture':
        raise NotImplementedError(
            '[tn] prepare.kind=gaussian_mixture 已从 TN 移除：外部高斯分量表是 '
            'grid2 的消费者表示（且其 el_table 有位置-动量关联缺陷）。'
            'TN 用 prepare.depth_uk/waist_um/wavelength_nm/temperature_K/tol 自动生成。')

    if kind == 'harmonic':
        raise NotImplementedError(
            '[tn] prepare.kind=harmonic 已由 prepare 的自动 Gibbs 头覆盖：'
            '谐波极限等价于 tol 下每轴 n=1，不需要单独的近似路径。')

    from . import head as _head
    t_K = spec.get('temperature_K', ext.get('thermal_K'))
    if t_K is None:
        raise ValueError('[tn] prepare 需要 temperature_K（或 external.thermal_K）')
    tol = float(spec.get('tol', 1e-3))
    if not (0.0 < tol < 1.0):
        raise ValueError('[tn] prepare.tol 须在 (0,1) 内，得到 %r' % (tol,))
    u0_mhz = spec.get('depth_mhz')
    if u0_mhz is None:
        d_uk = spec.get('depth_uk')
        if d_uk is None:
            raise ValueError(
                '[tn] prepare 需要人为给定阱：depth_mhz 或 depth_uk。\n'
                '  例：{"depth_uk": 42.4, "waist_um": 1.0, '
                '"wavelength_nm": 840.0, "temperature_K": 3.6968e-06, '
                '"tol": 1e-3}\n'
                '  不从场里自动选阱：同一批场里制备阱(42.4 uK)与读出阱'
                '(1.92 mK)差 45 倍，选错会得到量级错误的 sigma。')
        u0_mhz = float(d_uk) * 1e-6 * _head.KB / _head.H_PLANCK / 1e6
    beam = _head._hg.GaussianBeam(
        w0_um=float(spec.get('waist_um', 1.0)),
        lambda_nm=float(spec.get('wavelength_nm', 840.0)),
        U0_mhz=float(u0_mhz),
        axis=int(np.argmax(np.abs(np.asarray(
            spec.get('direction') or [0, 0, 1], float)))))
    box = []
    for nm in ('x', 'y', 'z'):
        lo = ext.get('%s_min_um' % nm)
        hi = ext.get('%s_max_um' % nm)
        lo = -4.0 if lo is None else float(lo)
        hi = 4.0 if hi is None else float(hi)
        box.append(0.5 * (hi - lo))
    tab = _head.build(beam, T_K=float(t_K), tol=tol, box_um=tuple(box))

    # 用准蒙特卡洛抽样展开成 specs：条数与每轴分量数解耦（笛卡尔积在 200^3
    # 网格上会到上万条）。每条 = 一个 chirped 纯高斯 ⇒ MPS 秩 1。
    n_req = spec.get('n_traj', ext.get('n_traj'))
    n_traj = int(n_req) if n_req else 800
    specs, weights = [], []
    for sig, cen, kk, w in tab.sample_params(n_traj=n_traj,
                                             seed=int(spec.get('seed', 0))):
        specs.append(dict(sigma=np.asarray(sig, float),
                          centre=np.asarray(cen, float),
                          k0=np.asarray(kk, float),
                          chirp=np.zeros(3), psi0=None))
        weights.append(w)
    weights = np.asarray(weights, float)
    weights = weights / weights.sum()
    cert = dict(tab.certificates)
    cert.pop('n_traj', None)
    cert.pop('axis_n', None)
    # 解析的系综宽度（与抽样条数无关）：sigma_eff^2 = sum_k w_k (s_k^2+d_k^2) - mean^2
    sig_eff = []
    for _a in range(3):
        _m = float(sum(c.w * c.d for c in tab.axes[_a]))
        _v = float(sum(c.w * (c.s ** 2 + c.d ** 2)
                       for c in tab.axes[_a])) - _m ** 2
        sig_eff.append(float(np.sqrt(max(_v, 0.0))))
    cert['sigma_eff_um'] = sig_eff
    report = dict(stage='prepare', kind='head', **cert,
                  depth_mhz=float(u0_mhz),
                  waist_um=float(beam.w0_um),
                  wavelength_nm=float(beam.lambda_nm),
                  n_specs=int(len(specs)),
                  axis_n=list(tab.n_axis))
    return dict(kind='head', n_traj=len(specs), specs=specs,
                weights=weights, report=report,
                warnings=['sigma 随解域对数发散（1/z^2 尾巴），已按 external 空间范围声明',
                          '张量积：不表示 sigma_r(z) 关联（见 TN深度实现方案 P3）'])




def trap_from_spec(states, spec, where):
    """从 ``recapture.trap`` / ``prepare.trap`` 的物理参数**独立构造**阱光。

    这样读出（或初态）用的阱不需要出现在演化的 ``fields`` 里。绿线就是这种
    情形：它的 ``waves`` 只有均匀的 420/1013 场，如果把 840 nm 阱光塞进去会
    多一个频率组，``P`` 从 9 变成 27、``eigh`` 直接崩。

    ``spec`` 需给 ``intensity_mwcm2`` / ``waist_um`` / ``wavelength_nm``
    （``pol`` 缺省圆偏振），与 ``dynamic.waves_single`` 同构。
    """
    import numpy as _np
    from src.core import protocol as _proto
    from src.core import waveforms as _wf
    from src.core.field_build import build_fields_exact
    lam = spec.get('wavelength_nm')
    inten = spec.get('intensity_mwcm2') or spec.get('intensity')
    waist = spec.get('waist_um', 1.0)
    if lam is None or inten is None:
        raise ValueError(
            '%s.trap 需要 wavelength_nm 与 intensity_mwcm2（或 intensity）；'
            '也可改用在 fields 里放一束 env 恒关的阱光' % where)
    wave = dict(name='trap', freq_mhz=2.99792458e8 / (float(lam) * 1e-9) / 1e6,
                intensity=float(inten),
                pol=spec.get('pol', '椭圆偏'),
                elliptical=spec.get('elliptical',
                                     dict(alpha_deg=0, theta_deg=0, eps_deg=0)),
                env=['square', -1e12, 0, 1, 1e12],
                space=dict(kind='gaussian', w0_um=float(waist),
                           direction=spec.get('direction') or [0, 0, 1]))
    cache = _proto.make_cache('Rubidium87')
    wobj = _wf.restore_waves([wave])[0]
    return build_fields_exact(cache, states, [wobj], spatial=True)[0]
