# -*- coding: utf-8 -*-
"""单体三维外态的张量网络（MPS）引擎：对外入口 ``evolve_tn``。

与 ``grid2``（torch 稠密批处理）并列；签名、装配与返回契约与 ``evolve_grid2``
对齐，装配直接复用 ``src.core.grid_fields._assemble_grid_fields`` /
``_decay_channels`` / ``grid_geometry``——两个引擎看到的是**同一个**哈密顿量与
同一套衰变通道，本引擎只替换传播器（MPS 低秩 + 可分离反冲踢）、初态与开系统。

初态与读出（本次接线）：

* ``prepare.kind='harmonic'``           —— 复用 ``trap_harmonic_state`` 的标量链
* ``prepare.kind='gaussian_mixture'``   —— 复用 EL 的表格，逐行一个纯高斯轨迹
* ``recapture.phase_space``             —— 复用 ``PhaseSpaceReadout`` 的**锐判据**
* ``prepare.kind='gibbs'`` / ``recapture`` 的 projector/basis/rows / ``detector``
  —— 尚未接线，**显式报错**，不静默换口径（见 ``prepare.py`` / ``readout.py``）

物理上与原引擎的已知差异（不静默适配，写在这里并进 error_report）：

1. 传播器不同：本引擎用 Strang 分裂（踢 | 局域精确指数 | 踢），均匀场下
   ``[T, H_loc] = 0``，动能分裂误差为零，dt 误差只来自包络变化；grid2 用它
   自身的步进方案。dt → 0 时两者收敛到同一结果，有限 dt 的差异是 O(dt) 数值差。
2. 相干读出必须带光子块规范相位 ``exp(-i nphase_b t)``（见 ``measure.physical_wave``）；
   ``pops`` 是对角量不受影响。
"""
from __future__ import annotations

import time

import numpy as np

from . import fast
from . import lr
from . import measure
from . import prepare
from . import readout as readout_mod
from .tte import TTEngine


# ----------------------------------------------------------------------
def _envs_at(eng, t_ns):
    """所有场的包络在 t_ns 的取值（无波形的场恒为 1）。"""
    vals = []
    for field, _plus, _profile in eng.ops:
        wf = (field or {}).get('waveform')
        if wf is None:
            vals.append(1.0)
        else:
            vals.append(float(np.real(np.atleast_1d(wf(np.array([float(t_ns)])))[0])))
    return vals



def _cancelled(cancel):
    """EL 传的是 threading.Event（.is_set()），也接受可调用对象。"""
    if cancel is None:
        return False
    if hasattr(cancel, 'is_set'):
        return bool(cancel.is_set())
    return bool(cancel())

def _refuse(ext, keys, where):
    bad = [k for k in keys
           if ext.get(k) not in (None, 0, 0.0, False, '', [], {})]
    if bad:
        raise NotImplementedError(
            '%s 尚未接线这些键 %s；拒绝静默忽略（物理口径会变）。'
            '请改用 grid2，或先在本引擎里实现对应分支。' % (where, bad))


def evolve_tn(states, fields, psi0, t_grid, *, external=None, decays=None,
              progress_arr=None, log=None, cancel=None, **kw):
    """张量网络引擎的一次演化（签名与 ``evolve_grid2`` 对齐）。"""
    t = np.asarray(t_grid, float)
    if (t.ndim != 1 or len(t) < 2 or not np.all(np.isfinite(t))
            or t[0] != 0.0 or np.any(np.diff(t) <= 0.0)):
        raise ValueError('tn 时间点须从 0 开始、有限且严格递增（至少两点）')
    if kw:
        raise TypeError('evolve_tn 不认识这些关键字参数：%s' % sorted(kw))
    ext = dict(external or {})
    log = log or (lambda *a: None)
    start = time.perf_counter()
    warnings = []

    _refuse(ext, ('detector', 'calibrated_readout', 'fluorescence', 'keep_psi'),
            'evolve_tn')

    n = len(states)
    if n == 0:
        raise ValueError('tn 需要至少一个能级')
    # 统一的键名：一个概念只有一个名字，不给别名。
    #   compact -> subspace ('off'|'exact')
    #   device  -> gpu (bool)
    _renamed = {'compact': 'subspace', 'device': 'gpu'}
    _bad = [k for k in _renamed if k in ext]
    if _bad:
        raise ValueError(
            '[tn] 键名已统一，不再接受 %s。\n'
            '  compact -> subspace: \'off\'（稠密全空间）/ \'exact\'（可达子空间，默认）\n'
            '  device  -> gpu: true/false\n'
            % '、'.join('%s（改用 external.%s）' % (k, _renamed[k])
                        for k in _bad))
    chi_max = int(ext.get('chi_max') or 64)
    truncerr = float(ext.get('truncerr') or 1e-10)
    seed = int(ext.get('seed') or 0)
    use_gpu = bool(ext.get('gpu'))
    spectrum = str(ext.get('subspace') or 'exact')
    if spectrum not in ('off', 'exact'):
        raise ValueError("[tn] external.subspace 只接受 'off' 或 'exact'，得到 %r"
                         % (spectrum,))

    # 裁零需要两件事：初态列（可达闭包的起点）与**全部衰变落点**
    # （否则跳跃后要用不存在的列）。两者这里都有。
    _psi0_states = set()
    try:
        _v = np.asarray(psi0, complex)
        for i in np.flatnonzero(np.abs(_v) > 0):
            _psi0_states.add(int(i))
    except Exception:
        pass
    for _s in (ext.get('prepare_specs') or []):
        _p0 = _s.get('psi0') if isinstance(_s, dict) else None
        if _p0 is not None:
            _psi0_states.add(int(_p0))
    _psi0_state = sorted(_psi0_states) or None
    _dtg = None
    if decays:
        _t = [int(c[1]) for c in decays if len(c) > 1 and c[1] is not None]
        _dtg = np.unique(np.asarray(_t, int)) if _t else np.zeros(0, int)
    # ---- 缺省即推导：可推导的量不让使用者试 ----------------------------
    # 这类量（网格密度）是 (温度, 盒子) 的**公式**结果，不该让用户给个数挨一次
    # 拒绝再改。给了值才校验——覆盖是知情决定，静默改写更糟。
    derived = {}
    _tK0 = None
    if isinstance(ext.get('prepare'), dict):
        _tK0 = ext['prepare'].get('temperature_K')
    if _tK0 is None:
        _tK0 = ext.get('thermal_K')
    if _tK0:
        from .head_general import sigma_k as _sk
        _sigk = float(_sk(float(_tK0)))                      # 1/µm
        # 「几个 sigma 内不混叠」是**容差**（和 tol 同级），不是定理：
        # Nyquist 本身是定理（k_Nyq = π/dx），但 2σ/3σ 是约定。
        _nsig = float(ext.get('nyquist_sigma') or 3.0)
        _dx_max = float(np.pi) / (_nsig * _sigk)             # µm
        _box = [float(ext.get('x_max_um') or 0.0),
                float(ext.get('y_max_um') or 0.0),
                abs(float(ext.get('z_max_um', 25.0))
                    - float(ext.get('z_min_um', -25.0))) / 2.0]
        _half = [_box[0] or _box[2], _box[1] or _box[2], _box[2]]
        if ext.get('n_xyz') is None:
            _n = [int(np.ceil(2.0 * _half[a] / _dx_max)) for a in range(3)]
            _n = [v + (v % 2) for v in _n]                   # 每维须偶数
            ext['n_xyz'] = _n
            derived['n_xyz'] = dict(
                value=_n,
                why='T=%.4g K -> sigma_k=%.2f/µm -> dx<=%.1f nm（容差 %.0fσ）'
                    % (float(_tK0), _sigk, _dx_max * 1e3, _nsig))
        else:
            n_in = ext['n_xyz']
            _nn = ([int(n_in)] * 3 if np.isscalar(n_in) else [int(v) for v in n_in])
            _dx = [2.0 * _half[a] / max(_nn[a], 1) for a in range(3)]
            if min(_dx) > _dx_max:
                _need = [int(np.ceil(2.0 * _half[a] / _dx_max)) for a in range(3)]
                _need = [v + (v % 2) for v in _need]
                raise ValueError(
                    '[tn] 显式给的 n_xyz 低于热动量 Nyquist：dx = %.1f nm > '
                    '上限 %.1f nm（T=%.4g K, sigma_k=%.2f/µm, 容差 %.0fσ）。\n'
                    '  由该盒子自动推导的值是 n_xyz = [%d, %d, %d]；'
                    '去掉 n_xyz 即自动采用。'
                    % (min(_dx) * 1e3, _dx_max * 1e3, float(_tK0), _sigk, _nsig,
                       _need[0], _need[1], _need[2]))

    eng = TTEngine(states, fields, ext, chi_max=chi_max, truncerr=truncerr,
                   use_ac=bool(ext.get('use_ac', True)),
                   ac_eps=float(ext.get('ac_eps', 0.3)),
                   subspace=spectrum,
                   psi0_state=_psi0_state, decay_targets=_dtg)
    g = eng.g

    # dt 缺省也推导：约束的是**耦合部分**的每步相位（Sanbe 对角部分由
    # eigh 精确处理、且相位先取模再指数化，不受 dt 限制）。
    # dt 不自动填（它不可干净推导：acize 把远失谐耦合清零并转成光移，
    # 于是"残余耦合"趋零，而真正的约束变成了**包络变化率**）。改为报数：
    # 估出「每步相位」并给告警，用户自己决定要不要改 dt_ns。
    from src.core.evolve_util import CONV as _CONV
    _tau = np.linspace(0.0, float(t[-1]), 401)
    _dstep = float(_tau[1] - _tau[0])
    _rate = 0.0
    _shifts = getattr(eng, 'ac_shifts', None) or []
    for _idx, (_f, _p, _pr) in enumerate(eng.ops):
        if _p is None:
            continue
        _amp = float(np.max(np.abs(getattr(_p, 'data', _p))))
        _wf = _f.get('waveform') if isinstance(_f, dict) else None
        _env, _denv = 1.0, 0.0
        if _wf is not None:
            try:
                _e = np.abs(np.asarray(_wf(_tau), float))
                _env = float(_e.max())
                _denv = float(np.max(np.abs(np.diff(_e))) / _dstep)
            except Exception:
                pass
        _rate = max(_rate, _amp * _env)          # 耦合项
        if _idx < len(_shifts):                  # 对角项：光移随包络变化
            _sh = float(np.max(np.abs(np.asarray(_shifts[_idx], float))))
            _rate = max(_rate, 2.0 * _CONV * _sh * _env * _denv)
    _dt_used_now = float(ext.get('dt_ns') or (t[-1] - t[0]))
    _ph_tol = float(ext.get('phase_per_step_rad') or 1.0)
    dt_est = dict(per_step_rad=float(_rate * _dt_used_now), tol=_ph_tol,
                  suggested_ns=(_ph_tol / _rate if _rate > 0.0 else None))
    if _rate > 0.0 and dt_est['per_step_rad'] > 2.0 * _ph_tol:
        warnings.append(
            'dt_ns=%.1f 时每步相位约 %.2f rad（容差 %.1f）——耦合/包络变化'
            '未被足够分辨，建议 dt_ns <= %.0f ns'
            % (_dt_used_now, dt_est['per_step_rad'], _ph_tol,
               dt_est['suggested_ns']))
    # ---- 初态 ---------------------------------------------------------
    mps_list = None
    weights = None
    prep_kind = None
    prep = None
    specs = None
    if isinstance(ext.get('prepare'), dict):
        prep = prepare.resolve(states, fields, ext, g)
        warnings.extend(prep['warnings'])
        specs = prep['specs']
        n_traj = int(prep['n_traj'])
        if n_traj != len(specs):
            raise ValueError('tn: 轨迹数与初态规格数不一致（%d vs %d）'
                             % (n_traj, len(specs)))
        weights = (np.ones(n_traj) / n_traj if prep['weights'] is None
                   else np.asarray(prep['weights'], float))
        prep_kind = prep['kind']
        prep = dict(prep)
    else:
        n_traj = max(1, int(ext.get('n_traj') or 1))
        weights = np.ones(n_traj) / n_traj
        specs = [None] * n_traj
        prep_kind = None

    rd = readout_mod.build(states, fields, ext, g)
    readout_reports = ([rd['report']] if rd is not None else [])
    if prep is not None and prep.get('report') is not None:
        readout_reports.insert(0, prep['report'])

    _sig_default = np.asarray([float(ext.get('sigma_%s_um' % a) or 0.25)
                               for a in 'xyz'], float)

    def _init_mps(spec):
        if spec is None:
            return eng.initial_rank1(_sig_default, psi0=psi0)
        p0 = spec['psi0'] if spec['psi0'] is not None else psi0
        return eng.initial_rank1(
            spec['sigma'], psi0=p0, k0=tuple(spec['k0']),
            centre_um=tuple(spec['centre']),
            chirp=(tuple(spec['chirp']) if spec.get('chirp') is not None
                   else (0.0, 0.0, 0.0)))

    dt_used = float(np.max(np.diff(t))) if len(t) > 1 else 0.0
    dv = float(g['dv'])
    pops_t, rec_t, rec_se, loss_t = [], [], [], []
    jumps = 0

    # GPU 快路径要求局域 H 与格点无关（均匀场）；空间剖面场走 CPU 逐轨迹。
    uniform = bool(lr.is_uniform(eng))

    def _all_off(tv):
        return not any(float(e) != 0.0 for e in _envs_at(eng, tv))

    flight_only = _all_off(float(t[0])) and (n_traj > 1 or use_gpu)
    use_gpu = bool(use_gpu or n_traj > 1) and (uniform or flight_only)
    if use_gpu and n_traj > 1 and not uniform and not flight_only:
        warnings.append('tn: 空间剖面场 + 多轨迹时 GPU 快路径不成立，已退回 CPU')

    backend = 'tn-mps-gpu' if use_gpu else 'tn-mps-cpu'

    if use_gpu:
        from . import gopen as gopen_mod
        go = gopen_mod.GpuOpen(eng, decays=(decays or []), chi_max=chi_max,
                               truncerr=truncerr, seed=seed)
        cores = go.ge.from_mps([_init_mps(sp) for sp in specs])
        alive = [True] * n_traj
        rngs = [np.random.default_rng(seed * 100003 + b) for b in range(n_traj)]
        njm = [0]

        def _measure_gpu(i):
            from . import tgpu as tgpu_mod
            pops = np.asarray(tgpu_mod.pops(cores, eng).detach().cpu().numpy(),
                              float).reshape(-1, n)
            if rd is None:
                return pops, (None, None)
            v = np.asarray(readout_mod.estimate_cores(
                rd, cores, eng, float(t[i - 1] if i > 0 else t[0]), dv),
                float).reshape(-1)
            mean = float(weights @ v)
            se = float(np.sqrt(max(float(np.sum(weights * (v - mean) ** 2)), 0.0))
                       / np.sqrt(max(len(v), 1)))
            return pops, (mean, se)

        pops, rec = _measure_gpu(0)
        pops_t.append(weights @ pops)
        loss_t.append(0.0)
        if rd is not None:
            rec_t.append(rec[0])
            rec_se.append(rec[1])
        if progress_arr is not None and len(progress_arr):
            progress_arr[0] = 1.0
        for i in range(1, len(t)):
            if _cancelled(cancel):
                warnings.append('用户取消：在 t=%.3f ns 停止' % t[i - 1])
                break
            dt = float(t[i] - t[i - 1])
            dt_cap = float(ext.get('dt_ns') or dt)
            n_sub = max(1, int(np.ceil(dt / max(dt_cap, 1e-12))))
            dt_sub = dt / n_sub
            dt_used = min(dt_used, dt_sub)
            envs = _envs_at(eng, t[i - 1])
            for _ in range(n_sub):
                cores, alive = go.step(cores, envs, dt_sub, alive, rngs,
                                       njumps=njm)
            pops, rec = _measure_gpu(i)
            pops_t.append(weights @ pops)
            loss_t.append(0.0)
            if rd is not None:
                rec_t.append(rec[0])
                rec_se.append(rec[1])
            if progress_arr is not None and i < len(progress_arr):
                progress_arr[i] = 1.0
        jumps = int(njm[0])
    else:
        # CPU：逐轨迹一条 MPS4，走 TTEngine 的稠密/低秩步进。
        pops_t = []
        for b in range(n_traj):
            psi = _init_mps(specs[b])
            _rng = np.random.default_rng(seed * 100003 + b)
            for i in range(len(t)):
                if _cancelled(cancel):
                    warnings.append('用户取消：在 t=%.3f ns 停止' % t[max(i - 1, 0)])
                    break
                if i > 0:
                    dt = float(t[i] - t[i - 1])
                    dt_cap = float(ext.get('dt_ns') or dt)
                    n_sub = max(1, int(np.ceil(dt / max(dt_cap, 1e-12))))
                    dt_sub = dt / n_sub
                    dt_used = min(dt_used, dt_sub)
                    envs = _envs_at(eng, t[i - 1])
                    for _ in range(n_sub):
                        eng.step(psi, envs, dt_sub)
                _p = eng._pops(psi)
                if b == 0:
                    pops_t.append(np.zeros(n))
                pops_t[i] = pops_t[i] + weights[b] * np.asarray(_p, float)
                if progress_arr is not None and i < len(progress_arr):
                    progress_arr[i] = 1.0
            if rd is not None:
                v = float(np.asarray(readout_mod.estimate(
                    rd, psi, eng, float(t[-1]), dv), float).reshape(-1)[0])
                rec_t.append(v)
                rec_se.append(0.0)

    pops_arr = np.asarray(pops_t, float)
    loss = np.asarray([1.0 - float(p.sum()) for p in pops_arr], float)
    elapsed = time.perf_counter() - start

    _ids = getattr(eng, 'ids', None)
    _orig = (np.arange(eng.K, dtype=int) if _ids is None
             else np.asarray(_ids, int))
    result = dict(
        t=t, pops=pops_arr, states=states, method='tn', backend=backend,
        loss=loss, warnings=warnings,
        error_report=dict(
            dim=int(eng.K), n_xyz=list(eng.shape), n_blocks=int(eng.P),
            n_waves=len(eng.ops),
            K_full=int(getattr(eng, 'K_full', eng.K)),
            K_reduced=int(eng.K),
            reduce_ratio=float(eng.K) / float(max(
                int(getattr(eng, 'K_full', eng.K)), 1)),
            n_states_used=int(len(np.unique(_orig % int(eng.n)))),
            subspace=str(getattr(eng, 'subspace', 'off')),
            dt_ns=float(dt_used),
            dt_out_ns=float(np.max(np.diff(t))) if len(t) > 1 else 0.0,
            n_steps=len(pops_arr) - 1, n_traj=int(n_traj), n_jumps=int(jumps),
            gpu=backend.endswith('gpu'),
            momentum_gauge=True,
            absorber='imaginary_diagonal',
            chi_max=int(chi_max), truncerr=float(truncerr),
            prepare_kind=prep_kind,
            readout=(rd['report'].get('criterion') if rd is not None else None),
            readout_field=(rd['report'].get('field') if rd is not None else None),
            prepare_cert=(prep.get('report') if isinstance(prep, dict) else None),
            derived=derived,
            dt_estimate=dt_est,
            loss_tracked=True,
            elapsed_s=float(elapsed),
            bound_readout=readout_reports),
    )
    if rd is not None:
        result['recapture_probability'] = np.asarray(rec_t)
        result['recapture_stderr'] = np.asarray(rec_se)
        result['recapture_time_ns'] = np.asarray(t[:len(rec_t)], float)
        result['recapture_report'] = rd['report']
    return result


def _cores_to_mps(cores, b, chi_max, truncerr):
    """GPU 批量 cores → 单条轨迹的 numpy MPS4（读出示用）。"""
    from .tn import MPS4
    return MPS4([cores[a][b].detach().cpu().numpy() for a in range(4)],
                chi_max, truncerr, normalize=False)
