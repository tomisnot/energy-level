"""Bounded, data-driven projection of engine results for the read-only Web UI.

Numerical results stay in artifacts. This projection keeps true coordinates,
site identities, complex components, missing values and explicit sampling notes.
"""
from __future__ import annotations

import numpy as np
from src.core.manybody.results import compact_diagnostics
from src.core import run_model as _run_model

FRAMES = 160
MAX_CELLS = 240_000
MAX_LINKS = 700
#: 能级行上限。旧值 64 会把 n=60 等 Rydberg 组截掉——它们往往正是主布居
#: （例如 60S 占 0.9996），不能在图上静默消失。512 仍给展示层一个硬边界。
MAX_LEVELS = 512

LABELS = {
    'pops':'态 / 构型概率',
    'pops_atom': '激发占据 ⟨nᵢ⟩', 'n_atom': '激发占据 ⟨nᵢ⟩',
    'occupations': '激发占据 ⟨nᵢ⟩', 'S': '纠缠熵 S', 'energy': '能量',
    'E': '内能 E', 'C': '热容 C', 'F': '自由能 F', 'rho': '态密度 ρ(E)',
    'corr': '连通占据关联 Cᵢⱼ', 'observables.xy_corr': '横向关联 ⟨σ⁺ᵢσ⁻ⱼ⟩',
    'observables.sx': '局部 σˣ', 'observables.sy': '局部 σʸ',
    'observables.sz': '局部 σᶻ', 'observables.sp': '局部 ⟨σ⁺⟩',
    'observables.sm': '局部 ⟨σ⁻⟩', 'observables.phase': '局部相干相位',
    'observables.link_corr': '链路关联 ⟨σ⁺ᵢσ⁻ⱼ⟩',
    'observables.loop_phase': '闭环关联相位', 'observables.loop_winding': '闭环绕数',
    'observables.loop_phase_series': '闭环关联相位',
    'observables.loop_winding_series': '闭环绕数',
    'observables.pauli_strings': 'Pauli 串期望',
    'observables.E_xy': '交换能 ⟨H_XY⟩', 'observables.P_z': '交错极化 P_z',
    'observables.n_exc': '激发数 Σ⟨nᵢ⟩', 'observables.S_ent': '中点纠缠熵 S',
    'loss': '总布居流出', 'loss_A': 'A 原子损失', 'loss_B': 'B 原子损失',
    'radiative_loss': '辐射流出内态基组', 'absorbed_fraction': '空间吸收概率',
    'pops_A': 'A 原子约化布居', 'pops_B': 'B 原子约化布居',
    'physical_loss': '物理损失', 'norm_drift': '数值范数漂移',
    'no_jump_weight_deficit': '无跳跃权重亏损', 'survival_weight': '无跳跃存活权重',
    'spins': '局部自旋向量', 'gaps': '能隙', 'ns': '平均激发密度',
    'Om_t': '驱动 Ω', 'de_t': '失谐 δ', 'evals': '本征能谱',
    'one_particle_energies': '单粒子能谱', 'jump_counts': '跳跃次数分布',
    'observables.z_mean_um':'平均位置 ⟨z⟩', 'observables.k_mean_per_um':'平均动量 ⟨k⟩',
    'observables.k_var_per_um2':'动量方差 Var(k)', 'observables.k2_mean_per_um2':'⟨k²⟩',
    'observables.k_ens_var_per_um2':'系综动量方差', 'observables.internal_norm':'内态总布居',
    'E0':'基态能量 E₀','gap':'能隙 Δ',
    'average_sign':'平均符号','samples':'统计样本数',
    'spectral':'源态谱 S(ω)','spectrum_weights':'谱权重','source_norm':'源态权重',
}


#: 诊断量的中文名与单位：只登记**有物理含义**的那几个，其余按原名显示。
DIAG_LABELS = {
    'dim': '内部维数', 'P': '光子块数', 'n_steps': '步数', 'n_traj': '轨迹数',
    'n_jumps': '跳跃次数', 'max_norm_dev': '最大范数漂移',
    'norm_drift_max': '最大范数漂移', 'nfev': '求值次数',
    'n_acc': '接受步', 'n_rej': '拒绝步', 'dt_min_hit': '触到最小步长',
    'n_waves': '波数', 'profile_bins': '分箱数', 'gpu': 'GPU',
    'result_bytes': '结果载荷', 'blocked': '被拦截',
    'radiative_loss_probability': '末时刻辐射流出内态基组',
}
DIAG_UNITS = {'result_bytes': 'B', 'max_norm_dev': '1', 'norm_drift_max': '1'}


def at(data, path):
    for key in path.split('.'):
        if not isinstance(data, dict):
            return None
        data = data.get(key)
    return data


def sampled_indices(length, limit=FRAMES):
    return np.unique(np.linspace(0, length-1, min(length, max(2,limit)), dtype=int)) if length else np.array([],int)


def numbers(array):
    """Strict JSON numbers; complex arrays are encoded explicitly elsewhere."""
    a = np.asarray(array, float)
    return np.where(np.isfinite(a), a, None).tolist()


def project_drives(run, config):
    """Sample authoritative input envelopes, never inventing missing waves."""
    times = run.get('t')
    if times is None or len(times) < 2:
        return []
    end = float(times[-1])
    t=np.linspace(0,end,160)
    traces=[]
    if _run_model.is_many_kind(_run_model.kind_of_run(run)):
        from src.core.manybody.runtime import describe_drive
        interp = (config or {}).get('manybody.drive_interp') or 'left'
        return describe_drive(run.get('segments'), run.get('Om'), run.get('delta'),
                              run.get('n_atoms', 0), end,
                              interp=interp)['traces']
    from src.core.waveforms import restore_waves
    # 只画**这次 RunSpec 真正用到的**通道：GUI 单原子模式不清 A/B 键，
    # 无条件遍历三代面板会把上一次两体配置残留的波形画进单体卡片。
    counts = (run or {}).get('n_waves') or {}
    for channel in ('single','A','B'):
        if counts and not int(counts.get(channel) or 0):
            continue
        for wave in restore_waves(config.get('dynamic.waves_'+channel) or []):
            # freq/pol 随曲线一起下发：前端按**频率**上色（与尺子同一套色），
            # 而不是按第几条曲线取色板——同一束光在两处必须同色。
            traces.append(dict(label=channel+' · '+wave.name, name=wave.name,
                channel=channel, freq_mhz=float(wave.freq_mhz),
                pol=getattr(wave, 'pol', None), x=numbers(t),
                values=numbers(wave.intensity_mwcm2*np.asarray(wave.waveform(t))),unit='mW/cm²'))
    return traces


#: Per-algorithm card fields: (label, source, key, unit).  Declarations live
#: here, not in the frontend, so a new backend only adds one row.
_ALGORITHM_CARD = {
    'tdvp-dense': (('步长', 'ek', 'max_step_ns', 'ns'),
                   ('χ', 'ek', 'chi_max', None),
                   ('截断', 'ek', 'truncerr', None),
                   ('Krylov', 'ek', 'krylov_dim', None)),
    'tdvp-cuda': (('步长', 'ek', 'max_step_ns', 'ns'),
                  ('χ', 'ek', 'chi_max', None),
                  ('截断', 'ek', 'truncerr', None),
                  ('dtype', 'ek', 'dtype', None),
                  ('SVD', 'ek', 'svd_device', None),
                  ('Krylov', 'ek', 'krylov_dim', None)),
    'tebd': (('步长', 'ek', 'max_step_ns', 'ns'),
             ('χ', 'ek', 'chi_max', None),
             ('截断', 'ek', 'truncerr', None),
             ('sweeps', 'ek', 'max_sweeps', None)),
    'tdvp': (('步长', 'ek', 'max_step_ns', 'ns'),
             ('χ', 'ek', 'chi_max', None),
             ('截断', 'ek', 'truncerr', None),
             ('Krylov', 'ek', 'krylov_dim', None)),
    'tdvp-single': (('步长', 'ek', 'max_step_ns', 'ns'),
                    ('χ', 'ek', 'chi_max', None),
                    ('截断', 'ek', 'truncerr', None)),
    'tdvp-adaptive': (('步长', 'ek', 'max_step_ns', 'ns'),
                      ('χ', 'ek', 'chi_max', None),
                      ('切单站点 χ', 'ek', 'adaptive_switch_chi', None),
                      ('截断', 'ek', 'truncerr', None)),
    'tdvp-mpo': (('步长', 'ek', 'max_step_ns', 'ns'),
                 ('χ', 'ek', 'chi_max', None),
                 ('截断', 'ek', 'truncerr', None),
                 ('Krylov', 'ek', 'krylov_dim', None)),
    'tdvp-trajectories': (('步长', 'ek', 'max_step_ns', 'ns'),
                          ('χ', 'ek', 'chi_max', None),
                          ('截断', 'ek', 'truncerr', None),
                          ('轨迹数', 'ek', 'n_trajectories', None)),
    'peps-real-time': (('步长', 'ek', 'max_step_ns', 'ns'),
                       ('χ', 'ek', 'chi_max', None),
                       ('截断', 'ek', 'truncerr', None)),
    'ed': (('ED 维度上限', 'ek', 'max_dim', None),
           ('记录态矢', 'ek', 'record_psi', None)),
    'classical-spin': (('步长', 'ek', 'max_step_ns', 'ns'),
                       ('阻尼', 'ek', 'damping', None)),
    'dmrg': (('χ', 'dmrg', 'chi_max', None),
             ('sweeps', 'dmrg', 'max_sweeps', None),
             ('截断', 'dmrg', 'truncerr', None),
             ('dtype', 'run', 'mps_dtype', None),
             ('激发态', 'dmrg', 'n_excited', None),
             ('χ 对照', 'dmrg', 'chi_sweep', None)),
    'idmrg': (('χ', 'run', 'chi_max', None),
              ('sweeps', 'run', 'max_sweeps', None),
              ('截断', 'run', 'truncerr', None),
              ('dtype', 'run', 'mps_dtype', None)),
}

_ALGORITHM_NAME = {
    'tdvp-dense': 'TDVP · CPU 稠密', 'tdvp-cuda': 'TDVP · CUDA',
    'tdvp': 'TDVP · TeNPy', 'tebd': 'TEBD · TeNPy',
    'tdvp-single': '单站点 TDVP', 'tdvp-adaptive': '自适应 TDVP',
    'tdvp-mpo': 'MPO-TDVP', 'tdvp-trajectories': '量子轨迹',
    'peps-real-time': 'PEPS 实时演化', 'ed': 'ED 精确传播',
    'dmrg': '有限 DMRG', 'idmrg': '无限 iDMRG',
    'classical-spin': '经典自旋',
    # 单体/两体：引擎是按"内态处理方式"分的，卡片上必须能读出是哪一种
    'mixed': '混合光子块 · DOP853', 'sambe': 'Sambe 光子块 · 免 RWA',
    'hard': '硬积分 · 逐对耦合', 'twofield': '双场解析',
    'reference': '参考解', 'grid': '三维外态 · 网格传播',
}


def _card_number(value):
    if isinstance(value, bool):
        return '开' if value else '关'
    if isinstance(value, (list, tuple)):
        return '[' + ', '.join(_card_number(x) for x in value) + ']'
    if isinstance(value, float):
        if value != 0.0 and (abs(value) < 1e-3 or abs(value) >= 1e5):
            return '%.2e' % value
        return '%g' % value
    return str(value)


def algorithm_view(run, config):
    """Declared key parameters of the algorithm that actually ran (card)."""
    run = run or {}
    method = str(run.get('method') or '')
    table = _ALGORITHM_CARD.get(method)
    if table is None and _run_model.kind_of_run(run) == 'many-time':
        table = _ALGORITHM_CARD['tdvp']
    if not table:
        return None
    ek = dict(run.get('engine_kwargs') or {})
    for key, value in (config or {}).items():
        if key.startswith('manybody.'):
            suffix = key.split('.', 1)[1]
            if suffix not in ek:
                ek[suffix] = value
    sources = {'ek': ek, 'dmrg': run.get('dmrg') or {}, 'run': run}
    from src.core.manybody.schema_mb import mb_get
    params = []
    for label, source, key, unit in table:
        value = (sources.get(source) or {}).get(key)
        if value is None:
            value = mb_get(config, 'manybody.' + key)
        if value is None:
            continue
        params.append(dict(label=label, value=_card_number(value), unit=unit))
    return dict(name=method, label=_ALGORITHM_NAME.get(method, method),
                params=params) if params else None


_ENV_TEXT = {'gauss': '高斯', 'square': '方波', 'file': '文件波形', 'arb': '任意波形'}


def _env_text(env):
    # 序列化包络 -> 一句人话（参数保留数值，不做二次换算）
    if not isinstance(env, (list, tuple)) or not env:
        return None
    kind = _ENV_TEXT.get(str(env[0]), str(env[0]))
    if str(env[0]) == 'gauss' and len(env) >= 4:
        return '%s · 中心 %g ns · σ %g ns · 峰值 %g' % (kind, env[1], env[2], env[3])
    if str(env[0]) == 'square' and len(env) >= 5:
        return '%s · %g→%g ns · 边沿 %g ns' % (kind, env[1], env[4], env[2])
    return kind


def elementary_algorithm_view(run, config):
    # 单体/两体的算法与数值口径卡：只列输入侧已声明的东西。
    # 多体的算法卡读 engine_kwargs/calib；单体的对应物是
    # dynamic.method / dynamic.external / dynamic.decays 这组间接参数——
    # 它们在 build 之前就定了，正是人看懂 / AI 复现需要的那几句。
    run = run or {}
    config = config or {}
    method = str(run.get('method') or config.get('dynamic.method') or '')
    params = []
    if method:
        params.append(dict(label='引擎', value=_ALGORITHM_NAME.get(method, method), unit=None))
    times = run.get('t')
    if times is not None and len(times):
        params.append(dict(label='时长', value=_card_number(float(times[-1])), unit='ns'))
        params.append(dict(label='采样点', value=len(times), unit=None))
    n_xyz = config.get('solve.N_XYZ')
    if n_xyz is not None:
        sizes = np.broadcast_to(n_xyz, (3,))
        params.append(dict(label='外态网格', value='×'.join(str(int(v)) for v in sizes), unit=None))
    dt = config.get('solve.DT_NS')
    if dt is not None:
        params.append(dict(label='步长上限', value=_card_number(float(dt)), unit='ns'))
    ext = config.get('dynamic.external') or {}
    if isinstance(ext, dict):
        if ext.get('box_um') is not None:
            lo, hi = np.broadcast_to(ext['box_um'], (3, 2)).T
            params.append(dict(label='盒长', value='×'.join('%g' % length for length in hi - lo), unit='µm'))
        if ext.get('sigma_um') is not None:
            widths = np.broadcast_to(ext['sigma_um'], (3,))
            params.append(dict(label='初态 σ', value='×'.join('%g' % width for width in widths), unit='µm'))
        if ext.get('n_traj') is not None:
            params.append(dict(label='轨迹', value=_card_number(int(ext['n_traj'])), unit=None))
        if ext.get('thermal_K') is not None:
            params.append(dict(label='初态温度', value=_card_number(1e6 * float(ext['thermal_K'])), unit='µK'))
        if ext.get('gpu'):
            params.append(dict(label='后端', value='GPU', unit=None))
        if ext.get('single_precision'):
            params.append(dict(label='精度', value='complex64', unit=None))
    decays = run.get('decays')
    if isinstance(decays, (list, tuple)):
        params.append(dict(label='衰变通道', value=_card_number(len(decays)), unit=None))
    if run.get('field_loss'):
        params.append(dict(label='场损失', value='开', unit=None))
    if str(run.get('kind') or '') == 'pair':
        a = len(run.get('decays_A') or []) if isinstance(run.get('decays_A'), (list, tuple)) else None
        b = len(run.get('decays_B') or []) if isinstance(run.get('decays_B'), (list, tuple)) else None
        if a is not None or b is not None:
            params.append(dict(label='A/B 衰变通道', value='%s / %s' % (a, b), unit=None))
    if not params:
        return None
    return dict(name=method or 'elementary',
                label=_ALGORITHM_NAME.get(method, method or '单体'), params=params)


def project_input_view(run, config):
    """Declared input view shared by the run card and MCP-side summaries.

    The effective drive comes from ``describe_drive`` (one definition for
    static/segments); the requested observables are counted, not dumped.
    """
    n = int((run or {}).get('n_atoms') or 0)
    from src.core.manybody.runtime import describe_drive
    if _run_model.is_many_kind(_run_model.kind_of_run(run)) and n:
        interp = ((run or {}).get('engine_kwargs') or {}).get('drive_interp')
        if interp is None:
            interp = (config or {}).get('manybody.drive_interp') or 'left'
        times = run.get('t')
        drive = describe_drive((run or {}).get('segments'),
                               (run or {}).get('Om'), (run or {}).get('delta'),
                               n, None if times is None else float(times[-1]), interp=interp)
    else:
        drive = None
    ek = (run or {}).get('engine_kwargs') or {}
    pauli = ek.get('pauli_strings')
    if pauli is None:
        pauli = (config or {}).get('manybody.pauli_strings')
    links = ek.get('link_pairs')
    loops = ek.get('loops')
    return {
        'drive': ({k: drive[k] for k in ('kind', 'n_segments', 'segments', 'interp')}
                  if drive is not None else None),
        'observables': {
            'pauli_count': len(pauli) if isinstance(pauli, (list, tuple)) else 0,
            'link_count': len(links) if isinstance(links, (list, tuple)) else 0,
            'loop_count': len(loops) if isinstance(loops, (list, tuple)) else 0,
        },
        'drives_preview': (drive['traces'] if drive is not None
                           else project_drives(run or {}, config or {})),
        'algorithm': (algorithm_view(run, config)
                      or (None if _run_model.is_many_kind(
                              _run_model.kind_of_run(run or {}))
                          else elementary_algorithm_view(run, config))),
    }


def _jtext(j):
    # j 显示成 1/2、3/2 这种（避免 0.5/1.5 与 m 混淆）
    try:
        v = float(j)
    except (TypeError, ValueError):
        return str(j)
    if abs(v * 2 - round(v * 2)) < 1e-9:
        return '%d/2' % int(round(v * 2))
    return ('%g' % v)


def _elementary_model_view(model):
    # 单体/两体的模型视图：能级行 + 驱动边（谁耦合谁）+ 静场/衰变/几何。
    # 与多体的 delta/omega/pairs 同槽位，但内容按单体的物理来：能级是第一等对象。
    kind = _run_model.kind_of_model(model)
    levels = list(model.get('levels') or [])
    rows, energies = [], []
    for lv in levels[:MAX_LEVELS]:
        try:
            energies.append(float(lv.get('E_mhz') or 0.0))
        except (TypeError, ValueError):
            energies.append(0.0)
    base = min(energies) if energies else 0.0
    for i, lv in enumerate(levels[:MAX_LEVELS]):
        # m 是能级图的**横轴**（静态页同一口径：F 态用 m_F，否则 m_J）——
        # 有了它，π 跃迁竖直、σ± 斜一格，选择定则直接变成几何。
        mval = lv.get('m')
        if mval is None:
            mval = lv.get('mF') if lv.get('kind') == 'F' else lv.get('m')
        rows.append(dict(i=i, label=str(lv.get('label', i)), E_mhz=energies[i],
                         E_rel_mhz=energies[i] - base,
                         m=None if mval is None else float(mval),
                         n=lv.get('n'), l=lv.get('l'), j=lv.get('j'),
                         group='%s / l=%s / j=%s' % (lv.get('n'), lv.get('l'),
                                                    _jtext(lv.get('j')))))
    try:
        from src.core.atomic_levels import find_state_index
    except Exception:                                   # noqa: BLE001 - 展示层不拖垮运行
        find_state_index = None
    edges = []
    for atom, waves in (model.get('drives') or {}).items():
        for w in (waves or []):
            if not isinstance(w, dict):
                continue
            dr = w.get('drive') or {}
            i = j = -1
            if find_state_index is not None and dr:
                try:
                    i = int(find_state_index(levels, dr.get('g')))
                    j = int(find_state_index(levels, dr.get('e')))
                except (TypeError, ValueError, KeyError):
                    i = j = -1
            edges.append(dict(atom=str(atom), name=str(w.get('name') or ''),
                              i=i, j=j,
                              freq_mhz=_num_or_none(w.get('freq_mhz')),
                              intensity=_num_or_none(w.get('intensity_mwcm2')),
                              pol=w.get('pol'), env=_env_text(w.get('env'))))
    return dict(kind=kind, n_levels=len(levels),
                levels=[[r['label'], _card_number(r['E_mhz'])] for r in rows],
                level_rows=rows, drive_edges=edges,
                field=dict(model.get('field') or {}),
                drives={str(k): len(v or []) for k, v in (model.get('drives') or {}).items()},
                n_decays=len(model.get('decays') or []),
                decay_index=model.get('decay_index'),
                geometry=model.get('geometry'))


def _num_or_none(value):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if np.isfinite(out) else None


def model_view(model):
    """模型槽 → 卡片要的小数组。**按 kind 分派**：每种运行都有自己的模型视图。

    多体：逐原子 δ/Ω + 成对 J/V（画阵列）；
    单/两体：能级表 + 逐通道波数 + 两体几何（R/θ/φ）。
    """
    if not isinstance(model, dict):
        return None
    if not _run_model.is_many_kind(_run_model.kind_of_model(model)):
        return _elementary_model_view(model)
    calib = model
    if not (calib.get('atoms') or []):
        return None
    atoms = calib.get('atoms') or []
    pairs = calib.get('pairs') or []
    return dict(
        n_atoms=len(atoms),
        delta=numbers(np.array([float(a.get('delta_mhz') or 0.0) for a in atoms])),
        omega=numbers(np.abs(np.array([complex(a.get('Omega_mhz') or 0.0)
                                       * np.exp(1j * float(a.get('Omega_phase_rad') or 0.0))
                                       for a in atoms]))),
        pairs=[[int(p['i']), int(p['j']),
                float(np.real(p.get('J') or 0.0)),
                float(np.real(p.get('V') or 0.0))]
               for p in pairs],
        terms=list(calib.get('terms') or []))


def project_result(run, result):
    result = result or {}
    sites = result.get('sites') or run.get('atoms') or (run.get('calib') or {}).get('atoms') or []
    sites = [dict(site_id=s.get('site_id',s.get('id',i)),
                  pos=numbers(s['pos']) if s.get('pos') is not None else None)
             for i,s in enumerate(sites)]
    schema = result.get('data_schema') or {}
    descriptors = dict(schema.get('quantities') or {})
    n = len(sites)
    # Compatibility for single/pair results and results produced before v1.
    if not descriptors:
        for key in ('pops_atom','n_atom','S','energy','E','C','F','rho','corr',
                    'spins','loss','loss_A','loss_B','radiative_loss','absorbed_fraction'):
            value = result.get(key)
            if value is None:
                continue
            a = np.asarray(value)
            axes = (['time','site'] if key in ('pops_atom','n_atom') and a.ndim==2 else
                    ['site'] if key=='n_atom' else ['site','site'] if key=='corr' else
                    ['time','site','component'] if key=='spins' else
                    ['beta'] if key in ('E','C','F') else ['energy'] if key=='rho' else
                    ['time'] if a.ndim else [])
            descriptors[key] = dict(axes=axes, unit='MHz' if key in ('E','F','energy') else '1')
    if result.get('pops') is not None and 'pops' not in descriptors:
        descriptors['pops'] = dict(axes=['time','basis'],unit='1')
    if result.get('one_particle_energies') is not None:
        descriptors['one_particle_energies'] = dict(axes=['eigenstate'],unit='MHz')
    for key in ('average_sign','samples'):
        if result.get(key) is not None and np.asarray(result[key]).ndim==1:
            descriptors[key]=dict(axes=['beta'],unit='1')
    axes = {'time': result.get('t'), 'beta': result.get('betas'),
            'energy': result.get('energies'), 'tau': result.get('taus')}
    datasets, scalars, notes, represented = [], [], [], set()
    remaining = MAX_CELLS
    semantics = (result.get('basis') or {}).get('semantics')

    def encode(a):
        nonlocal remaining
        if a.size * (2 if np.iscomplexobj(a) else 1) > remaining:
            return None
        remaining -= a.size * (2 if np.iscomplexobj(a) else 1)
        if np.iscomplexobj(a):
            return dict(values=numbers(a.real), imaginary=numbers(a.imag))
        return dict(values=numbers(a))

    # Prefer physical site data; compatibility aliases never create duplicate views.
    ordered = sorted(descriptors, key=lambda p: (0 if p in ('pops_atom','n_atom') else 1,p))
    for path in ordered:
        meta = descriptors[path]
        value = at(result,path)
        if value is None or meta.get('alias_of') or path in ('stderr','E_err'):
            continue
        try:
            a = np.asarray(value)
            if a.size == 0 or a.dtype.kind not in 'fciu':
                continue
            axis_names = meta.get('axes',[])
            label = LABELS.get(path,path)
            if path == 'pops' and semantics == 'level':
                label = '能级布居'   # 同一份数据：列语义是能级时就不是构型概率
            if a.ndim == 0:
                scalars.append(dict(id=path,label=label,value=numbers(a),unit=meta.get('unit','1')))
                represented.add(path)
                continue
            if path=='pops' and result.get('pops_kind')=='site_occupation' and 'pops_atom' in represented:
                represented.add(path)
                continue
            if path=='basis_probabilities' and result.get('pops_kind')=='basis_probability':
                represented.add(path)
                continue
            ds = dict(id=path,label=label,unit=meta.get('unit','1'),shape=list(a.shape))
            axis = axis_names[0] if axis_names and axis_names[0] in axes else None
            ids = None
            if axis:
                coordinate = np.asarray(axes.get(axis))
                if coordinate.ndim != 1 or len(coordinate)!=len(a) or not np.isfinite(coordinate).all():
                    notes.append(label+'：缺少匹配的真实坐标轴，未绘制')
                    continue
                per_frame = max(1,int(a.size/len(a)))
                ids = sampled_indices(len(a),min(FRAMES,max(2,remaining//max(1,per_frame*2))))
                ids=ids[np.argsort(coordinate[ids],kind='stable')]
                ds.update(axis=axis,x=numbers(coordinate[ids]),indices=ids.tolist(),original_frames=len(a))
                # 轴单位由**数据**声明（data_schema.axes[axis].unit）；前端的常量表只作兜底
                ds['axis_unit'] = ((schema.get('axes') or {}).get(axis) or {}).get('unit')
                if len(ids)<len(a):
                    ds['sampling'] = f'{len(a)} → {len(ids)} 个实际采样点，包含首尾'
                a = a[ids]
            else:
                ds['axis'] = None
            items_meta = (schema.get('quantities', {}).get(path) or {}).get('items')
            if items_meta and a.ndim == 2:
                labels = at(result, items_meta.get('labels')) or []
                if not isinstance(labels, (list, tuple)):
                    labels = list(labels)
                for q in range(a.shape[1]):
                    enc = encode(a[:, q])
                    if enc is None:
                        notes.append(label + '：逐项数据超出卡片预算，未绘制')
                        break
                    ds_q = dict(id='%s.%d' % (path, q),
                                label='%s · %s' % (label,
                                                   labels[q] if q < len(labels) else q),
                                unit=ds['unit'], shape=[len(a)], kind='curve',
                                axis=axis_names[0], x=ds.get('x'),
                                axis_unit=ds.get('axis_unit'), complex=True)
                    ds_q.update(enc)
                    datasets.append(ds_q)
                represented.add(path)
                continue
            if items_meta and a.ndim != 2:
                notes.append(label + '：逐项数据维度不匹配，未绘制')
                continue
            if axis_names == ['site','site']:
                if a.ndim!=2 or a.shape!=(n,n):
                    notes.append(label+'：矩阵与原子身份不匹配')
                    continue
                diagonal=encode(np.diag(a))
                if diagonal:
                    datasets.append(dict(id=path+'.diagonal',label='局部占据涨落 Cᵢᵢ' if path=='corr' else label+' · 对角元',
                        kind='sites',axis=None,unit=ds['unit'],complex=np.iscomplexobj(a),**diagonal))
                i,j=np.triu_indices(n,1)
                z=a[i,j]
                keep=np.flatnonzero(np.isfinite(z) & (abs(z)>1e-14))
                if len(keep)>MAX_LINKS:
                    keep=keep[np.argpartition(abs(z[keep]),-MAX_LINKS)[-MAX_LINKS:]]
                    ds['sampling']=f'显示 |值| 最强的 {MAX_LINKS} 条关联；其余边未显示'
                ds.update(kind='links',edges=np.column_stack([i[keep],j[keep]]).tolist(),
                          temporal=False,scope='末态关联',total_edges=int(len(z)))
                a=z[keep]
            elif path=='observables.link_corr':
                pairs=np.asarray((result.get('observables') or {}).get('link_pairs',[]),int)
                if pairs.shape!=(a.shape[-1],2):
                    notes.append(label+'：缺少匹配的链路身份，未绘制')
                    continue
                if len(pairs)>MAX_LINKS:
                    strength=np.max(np.where(np.isfinite(a),abs(a),0),axis=0)
                    keep=np.argsort(-strength,kind='stable')[:MAX_LINKS]
                    pairs=pairs[keep];a=a[:,keep]
                    ds['sampling']=f'显示全序列中 |值| 最强的 {MAX_LINKS} 条链路'
                ds.update(kind='links',edges=pairs.tolist(),temporal=bool(axis))
            elif 'loop' in axis_names:
                ds.update(kind='loops',loops=result.get('loops') or [])
                ds['label'] += ' · 含时' if axis else ' · 末态'
            elif path=='spins':
                ds['kind']='spins'
            elif 'site' in axis_names:
                if a.shape[-1]!=n or not n:
                    notes.append(label+'：缺少原子坐标或身份不匹配')
                    continue
                ds['kind']='sites'
                err=result.get('stderr') if path=='pops_atom' else None
                if err is not None and ids is not None and np.asarray(err).shape==np.asarray(value).shape:
                    ds['stderr']=numbers(np.asarray(err)[ids])
            elif {'basis', 'level', 'configuration'} & set(axis_names):
                if a.ndim!=2:
                    continue
                ranking=np.nanmax(np.abs(a),axis=0)
                chosen=np.argsort(-ranking,kind='stable')[:16]
                full_a = a
                basis=result.get('basis_states')
                labels=result.get('states') or []
                full_codes=[str(int(basis[i])) if basis is not None else str(int(i))
                            for i in range(len(ranking))]
                full_labels=[str(labels[i].get('label',i))
                             if i<len(labels) and isinstance(labels[i],dict) else str(i)
                             for i in range(len(ranking))]
                a=a[:,chosen]
                _unit = {'level': '能级', 'site': '原子'}.get(semantics, '构型')
                ds.update(kind='basis',codes=[str(int(basis[i])) if basis is not None else str(int(i)) for i in chosen],
                    labels=[str(labels[i].get('label',i)) if i<len(labels) and isinstance(labels[i],dict) else str(i) for i in chosen],
                    sampling=(f'主要 {len(chosen)} / {len(ranking)} 个{_unit}；不是完整分布'
                              if len(chosen)<len(ranking) else f'完整 {len(chosen)} 个{_unit}'))
                # 能级图的线宽/亮度需要**每个能级**的当前布居；pops 视图只保留前 16 个
                # 主要能级（否则图例爆炸），所以另给一份全量包。它不再参与候选视图，
                # 只供 drawLevels 读取：否则未进入 top16 的 n=60 等能级会被当成
                # "无数据"画成有厚度的线，看起来像有布居。
                if semantics == 'level' and len(chosen) < len(ranking):
                    enc=encode(full_a)
                    if enc is not None:
                        level_ds=dict(id='level_pops',kind='level_pops',
                            label='能级布居（全量）',unit=ds['unit'],
                            shape=list(full_a.shape),axis=ds.get('axis'),
                            x=ds.get('x'),indices=ds.get('indices'),
                            original_frames=ds.get('original_frames'),
                            axis_unit=ds.get('axis_unit'),
                            codes=full_codes,labels=full_labels,
                            sampling=f'完整 {len(full_codes)} 个能级（供能级图读取线宽）')
                        level_ds.update(enc)
                        datasets.append(level_ds)
            elif path=='jump_counts':
                unique,counts=np.unique(a[np.isfinite(a)],return_counts=True)
                if len(unique)<=40:
                    x=unique
                else:
                    counts,bins=np.histogram(a[np.isfinite(a)],bins=40)
                    x=(bins[:-1]+bins[1:])/2
                    ds['sampling']='合并为 40 个计数区间'
                a=counts; ds.update(kind='histogram',x=numbers(x))
            elif axis:
                ds['kind']='curve'
                if path=='E' and result.get('E_err') is not None:
                    ds['stderr']=numbers(np.asarray(result['E_err'])[ids])
            elif path in ('evals','one_particle_energies'):
                ds['kind']='spectrum'
                if len(a)>256:
                    ds['sampling']=f'显示前 256 / {len(a)} 个能级'
                a=a[:256]
                if path=='one_particle_energies':
                    ds['occupied']=[int(i) for i in result.get('occupied',[])]
            else:
                notes.append(label+'：未支持此数据形状；数值保留在完整运行存档')
                continue
            encoded=encode(a)
            if encoded is None:
                notes.append(label+'：超出浏览器数据预算；完整结果保留在运行存档')
                continue
            if 'stderr' in ds:
                uncertainty=encode(np.asarray(ds['stderr'],float))
                if uncertainty is None:
                    ds.pop('stderr')
                    notes.append(label+'：误差带超出浏览器预算，完整误差保留在运行存档')
                else:
                    ds['stderr']=uncertainty['values']
            ds.update(encoded)
            if np.iscomplexobj(a):
                ds['complex']=True
            datasets.append(ds); represented.add(path)
        except (ValueError,TypeError,IndexError) as exc:
            notes.append(path+'：无法映射（'+str(exc)[:120]+'）')

    # 单体/两体的分项量不进 data_schema：loss 已由上面的 1-D 白名单覆盖，
    # pops_A/pops_B（每原子约化布居，N 列）在这里逐列展开成曲线。标签取
    # **RunSpec 的单原子态名**（run['states']），不是 result['states'] 里的
    # N² 个 product 态名。
    t_axis = result.get('t')
    if t_axis is not None:
        t_arr = np.asarray(t_axis, float).reshape(-1)
        spec_states = (run or {}).get('states') or []
        atom_labels = [str(s.get('label', i)) if isinstance(s, dict) else str(i)
                       for i, s in enumerate(spec_states)]
        for key in ('pops_A', 'pops_B'):
            arr = result.get(key)
            if arr is None:
                continue
            a = np.asarray(arr, float)
            if a.ndim != 2 or a.shape[0] != t_arr.size or not a.size:
                continue
            tag = key[-1]
            chosen = np.argsort(-np.nanmax(np.abs(a), axis=0), kind='stable')[:6]
            ids = sampled_indices(a.shape[0],
                                  min(FRAMES, max(2, remaining // max(1, 2 * len(chosen)))))
            for q in chosen:
                enc = encode(a[ids, q])
                if enc is None:
                    notes.append(key + '：逐原子布居超出卡片预算，未绘制')
                    break
                q = int(q)
                datasets.append(dict(
                    id='%s.%d' % (key, q), kind='curve', unit='1',
                    label='%s · %s' % (tag, atom_labels[q] if q < len(atom_labels)
                                       else '#%d' % q),
                    shape=[len(ids)], axis='time', axis_unit=None,
                    x=numbers(t_arr[ids]), **enc))

    # Entropy belongs to a bipartition, never to individual atoms. Only show
    # groups when the solver supplies the actual cut and site ordering.
    entropy=next((d for d in datasets if d['id']=='S'),None)
    if entropy is None:
        scalar=next((s for s in scalars if s['id']=='S'),None)
        if scalar:
            entropy=dict(scalar,values=scalar['value'],axis=None)
    err=result.get('error_report') or {}
    cut=result.get('entropy_cut',err.get('entropy_cut'))
    order=result.get('order',err.get('mps_order',list(range(n))))
    if entropy and n and cut is not None and sorted(order)==list(range(n)) and 0<int(cut)<n and np.asarray(entropy['values']).size<=remaining:
        datasets.append(dict(entropy,id='entropy_partition',kind='partition',
            label='纠缠熵 · 子系统划分',part_a=list(order[:int(cut)]),
            sampling='两色仅表示实际 A/B 子系统；S 是整体二分纠缠熵'))
        remaining-=np.asarray(entropy['values']).size

    # Local quantum spin arrows combine actual expectation values; this is
    # not a classical approximation or a pure-state reconstruction.
    components=[next((d for d in datasets if d['id']=='observables.'+key),None)
                for key in ('sx','sy','sz')]
    if all(components):
        shared=sorted(set(components[0]['x']).intersection(components[1]['x'],components[2]['x']))
        if shared and len(shared)*n*3<=remaining:
            values=[np.stack([np.asarray(d['values'])[d['x'].index(x)] for d in components],axis=-1)
                    for x in shared]
            datasets.insert(1,dict(id='local_bloch',kind='spins',label='局部自旋 ⟨σ⟩',
                axis=components[0]['axis'],x=shared,values=numbers(values),unit='1',
                sampling='箭头来自 ⟨σˣ⟩、⟨σʸ⟩，节点颜色为 ⟨σᶻ⟩'))
            remaining-=len(shared)*n*3
    for key in ('chi','average_sign','samples'):
        value=result.get(key)
        if value is not None and np.asarray(value).ndim==0:
            diagnostics_value=numbers(value)
            scalars.append(dict(id=key,label={'chi':'键维 χ','average_sign':'平均符号','samples':'统计样本'}[key],value=diagnostics_value,unit='1'))
    # Optional native states are never serialized as opaque strings or huge tensors.
    state=result.get('state')
    state_info=None
    if isinstance(state,dict):
        state_info=dict(kind=state.get('kind'),backend=state.get('backend'),
                        order=state.get('order'),charge_sector=state.get('charge_sector'),
                        note='原生张量态保留在运行存档；此处仅展示元信息')
    for path in ('vec','psi_amp'):
        vec=result.get(path)
        if vec is None:
            continue
        vec=np.asarray(vec).reshape(-1)
        if remaining<48:
            notes.append('态振幅预览超出浏览器预算；原态保留在运行存档')
            continue
        chosen=np.argsort(-abs(vec)**2,kind='stable')[:16]
        basis=result.get('sector_idx')
        if basis is None:
            basis=result.get('basis_states')
        if basis is None:
            basis=(result.get('basis') or {}).get('indices')
        datasets.append(dict(id=path,kind='basis',label='末态振幅' if path=='psi_amp' else '基态振幅',
            axis=None,unit='1',values=numbers(abs(vec[chosen])**2),
            phases=numbers(np.angle(vec[chosen])),codes=[str(int(basis[i])) if basis is not None else str(int(i)) for i in chosen],
            labels=[],sampling=f'主要 {len(chosen)} / {len(vec)} 个构型；概率为 |振幅|²'))
        remaining-=len(chosen)*2
    # 单体/两体：能级图（结构）+ 逐能级布居曲线。
    # 多体**不**生成能级视图——不是数据结构不允许，而是多体的能级表没有物理意义：
    # 它的第一等对象是原子阵列/构型，单体才是能级。
    run_kind = _run_model.kind_of_run(run or {}) if isinstance(run, dict) else 'single'
    if run_kind in ('single', 'pair'):
        mview = (run or {}).get('model_view')
        if not isinstance(mview, dict):
            try:
                mview = model_view((run or {}).get('model'))
            except (TypeError, ValueError):
                mview = None
        if isinstance(mview, dict) and mview.get('level_rows'):
            datasets.append(dict(id='levels', kind='levels', label='能级与驱动', unit='MHz',
                                 axis=None, levels=mview['level_rows'],
                                 drives=mview['drive_edges'],
                                 sampling='能级相对最低态；箭头是驱动耦合（i→j）'))
        pops_raw = result.get('pops')
        if pops_raw is not None and t_axis is not None:
            a = np.asarray(pops_raw, float)
            if a.ndim == 2 and a.shape[0] == t_arr.size and a.size:
                labels = [str(s.get('label', i)) if isinstance(s, dict) else str(i)
                          for i, s in enumerate(result.get('states') or [])]
                chosen = np.argsort(-np.nanmax(np.abs(a), axis=0), kind='stable')[:8]
                ids = sampled_indices(a.shape[0], min(FRAMES, max(2, remaining // max(1, 2 * len(chosen)))))
                for q in chosen:
                    enc = encode(a[ids, int(q)])
                    if enc is None:
                        notes.append('布居曲线：超出卡片预算，未绘制')
                        break
                    datasets.append(dict(id='pops.curve.%d' % int(q), kind='curve', unit='1',
                        label='布居 · %s' % (labels[int(q)] if int(q) < len(labels) else '#%d' % int(q)),
                        shape=[len(ids)], axis='time', axis_unit=None,
                        x=numbers(t_arr[ids]), **enc))
    # ---- 外态：三维 → 切片 + 时空瀑布 + 边缘曲线 -----------------------------
    # 内态是离散的、外态是连续的，所以这里用**图像**而不是能级/柱状。
    ev = result.get('external_view') if isinstance(result, dict) else None
    if isinstance(ev, dict) and ev.get('slice') is not None:
        ax = ev.get('axes') or {}
        idx = np.asarray(ev.get('frame_index', []), int)
        tt = np.asarray(t_axis, float).reshape(-1)[idx] if t_axis is not None and idx.size else None
        xg = np.asarray(ax.get('x', []), float); zg = np.asarray(ax.get('z', []), float)
        kzg = np.asarray(ax.get('kz', []), float)
        def _map(id_, label, arr, rows, cols, rlabel, clabel, rr, cr, frame_axis,
                 unit='1/µm', plane=None):
            return dict(kind='map', id=id_, label=label, unit=unit, frame_axis=frame_axis,
                        plane=plane,
                        axis=('time' if frame_axis and tt is not None else None),
                        x=(numbers(tt) if frame_axis and tt is not None else None),
                        shape=[int(rows), int(cols)], values=numbers(np.asarray(arr, float)),
                        grid=dict(rows=int(rows), cols=int(cols), row_label=rlabel, col_label=clabel,
                                  rows_range=[float(rr[0]), float(rr[1])],
                                  cols_range=[float(cr[0]), float(cr[1])]),
                        note=ev.get('note'))
        sl = np.asarray(ev['slice'], float)          # (F, nz, nx)
        F = sl.shape[0]
        if F and sl.shape[1] and sl.shape[2]:
            yg = np.asarray(ax.get('y', []), float)
            planes = (('ext.slice.xz', '位置分布 · x–z（沿 y 积分）', sl,
                       'z / µm', 'x / µm', (zg[0], zg[-1]), (xg[0], xg[-1])),
                      ('ext.slice.yz', '位置分布 · y–z（沿 x 积分）',
                       np.asarray(ev.get('slice_yz', sl), float),
                       'z / µm', 'y / µm', (zg[0], zg[-1]), (yg[0], yg[-1])),
                      ('ext.slice.xy', '位置分布 · x–y（沿 z 积分）',
                       np.asarray(ev.get('slice_xy', sl), float),
                       'y / µm', 'x / µm', (yg[0], yg[-1]), (xg[0], xg[-1])))
            for pid, plabel, parr, rl, cl, rr, cr in planes:
                if parr.ndim == 3 and parr.shape[0] == F:
                    datasets.append(_map(pid, plabel, parr, parr.shape[1], parr.shape[2],
                                         rl, cl, rr, cr, True, plane=pid.rsplit('.', 1)[-1]))
        rz = np.asarray(ev['rho_z'], float)          # (F, nz) → 时空图 rows=nz, cols=F
        if rz.size:
            datasets.append(_map('ext.z_t', 'z–t 密度', rz.T[:, :, None].transpose(0, 1, 2).reshape(rz.shape[1], F),
                                 rz.shape[1], F, 'z / µm', 't / ns',
                                 (zg[0], zg[-1]), (float(tt[0]) if tt is not None else 0.0,
                                                   float(tt[-1]) if tt is not None else F - 1), False))
        kz = np.asarray(ev['kz_marg'], float)
        if kz.size:
            datasets.append(_map('ext.kz_t', 'k_z–t 动量分布', kz.T.reshape(kz.shape[1], F),
                                 kz.shape[1], F, 'k_z / µm⁻¹', 't / ns',
                                 (kzg[0], kzg[-1]), (float(tt[0]) if tt is not None else 0.0,
                                                     float(tt[-1]) if tt is not None else F - 1), False,
                                 unit='µm'))
        kp = np.asarray(ev.get('kperp', []), float)
        kpe = np.asarray(ev.get('kperp_edges', []), float)
        if kp.ndim == 2 and kp.shape[1] and kpe.size == kp.shape[1]:
            datasets.append(_map('ext.kperp_t', 'k⊥–t 动量分布', kp.T.reshape(kp.shape[1], F),
                                 kp.shape[1], F, 'k⊥ / µm⁻¹', 't / ns',
                                 (float(kpe[0]), float(kpe[-1])),
                                 (float(tt[0]) if tt is not None else 0.0,
                                  float(tt[-1]) if tt is not None else F - 1), False, unit='µm'))
        for key, lab, unit in (('z2', '⟨z²⟩', 'µm²'), ('x2', '⟨x²⟩', 'µm²'),
                               ('y2', '⟨y²⟩', 'µm²'), ('kz_v', 'Var(k_z)', '1/µm²'),
                               ('kx_v', 'Var(k_x)', '1/µm²'), ('ky_v', 'Var(k_y)', '1/µm²')):
            arr = ev.get(key)
            if arr is None or not np.asarray(arr).size or tt is None:
                continue
            v = np.asarray(arr, float).reshape(-1)
            ids = sampled_indices(v.size, FRAMES)
            datasets.append(dict(id='ext.' + key, kind='curve', unit=unit, label=lab,
                                 shape=[len(ids)], axis='time', axis_unit=None,
                                 x=numbers(tt[ids]), values=numbers(v[ids])))
    # 诊断量（误差报告里的数值）也做成标量：以前只塞进折叠的 details，
    # "结果可不可信"的关键量（norm_drift、n_jumps、吸收份额…）根本看不见。
    try:
        diag = compact_diagnostics(result) or {}
        for key, value in diag.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            if key in {s.get('id') for s in scalars}:
                continue
            scalars.append(dict(id='diag.' + str(key),
                                label=DIAG_LABELS.get(str(key), str(key)),
                                value=numbers(value), unit=DIAG_UNITS.get(str(key), '1')))
    except (TypeError, ValueError):
        pass
    diagnostics=compact_diagnostics(result)
    # 模型本身（哈密顿量）随结果一起下发：卡片要能**看见**它在算什么，
    # 而不只是"N 原子 · P 对"。只给渲染用得到的三个数组，不做展示加工。
    model = model_view(((run or {}).get('model') or (run or {}).get('calib'))
                       if isinstance(run, dict) else None)
    return dict(version=1,sites=sites,datasets=datasets,scalars=scalars,notes=notes,basis=semantics,
                state=state_info,diagnostics=diagnostics,playback_seconds=8,
                model=model,
                backend=result.get('backend') or result.get('method'),
                approximation=schema.get('approximation'),artifact_id=None)
