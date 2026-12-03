# -*- coding: utf-8 -*-
"""多体平衡态产品适配：登记册快照 → RunSpec → eq_route。

build_equilibrium 准备数值模型和基空间，run_equilibrium 消费 RunSpec，
提供公共进度/取消检查并合并配置警告。数值算法和任务路由
由 eq_route 维护，参数默认值从 schema_mb 读取。
"""
from importlib.util import find_spec

import numpy as np

from . import eq_route, runspec_mb as _mb
from .backends import ConfigConflict, EQ_FEATURES, equilibrium_backend_for
from .calib_build import infinite_spec_from_params
from .runtime import check_cancel, report_progress, progress_range

__all__ = ['build_equilibrium', 'run_equilibrium', 'solve_equilibrium']


def _dmrg_ok(calib, Om=None, delta=None, max_cross=12, min_legs=2):
    """该点云适合自动路由到 DMRG 吗？——看**跨过切割的最大键数**。

    自写 autoMPO 后 **任意几何都能 DMRG**（正确性与排序无关），本函数只为 `auto`
    把“DMRG 不划算”的情形挡掉：跨切割键数 → MPO 键维 → DMRG 代价。
    ❌ 不用“最大排程”做判据：蛇形排序下 2-leg 梯子的首个梯级键天然跳整条链
    （实测 2×4 排程=7），会误拒好的几何；而跳接的长程键反而排程短，会误接受。
    """
    try:
        from . import dmrg as _dm
        if find_spec('tenpy') is None:
            return False
        # 只数“跨切割键”，不编译 MPO/不建 TeNPy 模型：路由决策不需要数值模型。
        positions = [a.get('pos', (float(i), 0.0, 0.0))
                     for i, a in enumerate(calib.get('atoms') or [])]
        order, info = _dm.cylinder_order(positions)
        n = len(order)
        if n < 4 or info.get('n_legs', 0) < min_legs:
            return False
        pos = {int(a): k for k, a in enumerate(order)}
        bonds = set()
        for p in calib.get('pairs') or []:
            if not any(abs(complex(p.get(k, 0))) > 0.0 for k in ('V', 'J', 'A')):
                continue
            a, b = pos[int(p['i'])], pos[int(p['j'])]
            bonds.add((a, b) if a < b else (b, a))
        if not bonds:
            return True
        # 按**去重后的原子对**计：一个键会因 V / J+h.c. / A+h.c. 展开成多项。
        cross = max(sum(1 for (a, b) in bonds if a <= k < b)
                    for k in range(n - 1))
        return cross <= max_cross
    except Exception:
        return False


def build_equilibrium(cache, params, want='gs', method=None, betas=None,
                      num=None, nvec=None, seed=None):
    """Build an equilibrium RunSpec from the submitted model."""
    p = params or {}
    warnings = []
    backend = equilibrium_backend_for(p, want, method)
    n_eig = p.get('manybody.n_eig')
    if n_eig is not None:
        if type(n_eig) is not int or n_eig < 1:
            raise ValueError('manybody.n_eig 须为正整数')
        if want != 'gs' or backend not in ('auto', 'ed', 'lanczos'):
            raise ConfigConflict('manybody.n_eig 需要 ED/Lanczos 的基态低谱',
                                 keys=('manybody.n_eig', 'manybody.eq_backend', 'manybody.want'))
        if backend == 'auto':
            backend = 'ed'
    dmrg_diag = p.get('manybody.dmrg_diag_method')
    if dmrg_diag is not None:
        from .idmrg_local import validate_diag_method
        validate_diag_method(dmrg_diag)
        if backend not in ('dmrg', 'idmrg'):
            warnings.append(f'[平衡态] {backend} 忽略 manybody.dmrg_diag_method，请显式指定 dmrg 或 idmrg 启用')
            dmrg_diag = None
    # These settings only control the MPS representation. A real MPS
    # initial state or other physical constraint still goes through validation.
    if backend != 'auto':
        features = EQ_FEATURES.get(backend, ())
        ignored = [key for key, feature in (('mps_order', 'mps_order'),
                    ('mps_diagnostics', 'mps_analysis'), ('mps_dtype', 'mps_dtype'))
                   if feature not in features and p.get('manybody.' + key) is not None
                   and (key != 'mps_dtype' or backend != 'idmrg' and p['manybody.mps_dtype'] != 'auto')]
        if ignored:
            p = {**p, **{'manybody.' + key: None for key in ignored}}
            warnings.append('[平衡态] %s 忽略 %s' % (backend, ', '.join('manybody.' + key for key in ignored)))
    # 低激发态只对 DMRG 定义（逐级正交化），且只在 want=gs 时有意义；早失败，
    # 静默改路由会让"这个 E1 是谁算的"变得不可知。
    for key in ('manybody.psi0_checkpoint', 'manybody.checkpoint_out'):
        if p.get(key) and backend != 'idmrg':
            raise ConfigConflict(
                '%s 只用于含时演化或 iDMRG；其他平衡态请用 manybody.psi0（Python API 可传 '
                'kind=mps 的原生态），或改用含时路径' % key,
                keys=(key,))
    n_excited = int(_mb.mb_get(p, 'manybody.n_excited') or 0)
    chi_sweep = p.get('manybody.chi_sweep')
    if chi_sweep is not None and not (want == 'gs' and (backend == 'idmrg' or backend == 'dmrg' and n_excited > 0)):
        raise ConfigConflict(
            'manybody.chi_sweep 需要 iDMRG 或启用了 n_excited 的有限 DMRG',
            keys=('manybody.chi_sweep', 'manybody.n_excited', 'manybody.eq_backend'))
    if n_excited:
        if want != 'gs':
            raise ConfigConflict(
                'manybody.n_excited 只对 want="gs" 有意义（当前 want=%r）' % want,
                keys=('manybody.n_excited', 'manybody.want'))
        if backend != 'dmrg':
            raise ConfigConflict(
                'manybody.n_excited 需要 eq_backend="dmrg"（当前 %r）。'
                'ed/lanczos 的多本征值请用 manybody.n_eig' % backend,
                keys=('manybody.n_excited', 'manybody.eq_backend'))
    if backend == 'idmrg':
        from .idmrg import idmrg_solver_options
        if p.get('manybody.twist_grid') is not None:
            raise ValueError('manybody.twist_grid 用于有限周期 ED/Lanczos')
        spec = infinite_spec_from_params(p)
        raw = p.get('manybody.idmrg') or {}
        solver_options = idmrg_solver_options(raw.get('solver_options'))
        if dmrg_diag is not None:
            if solver_options.get('diag_method', dmrg_diag) != dmrg_diag:
                raise ConfigConflict('iDMRG 的两个 diag_method 设置不一致',
                                     keys=('manybody.dmrg_diag_method', 'manybody.idmrg'))
            solver_options['diag_method'] = dmrg_diag
        if p.get('manybody.device') is not None:
            solver_options.setdefault('device', p['manybody.device'])
        n = len(spec['cell'])
        psi0, checkpoint = p.get('manybody.psi0'), p.get('manybody.psi0_checkpoint')
        if psi0 is not None and checkpoint:
            raise ConfigConflict('manybody.psi0 与 manybody.psi0_checkpoint 互斥',
                                 keys=('manybody.psi0', 'manybody.psi0_checkpoint'))
        if p.get('manybody.checkpoint_every_ns'):
            raise ConfigConflict('iDMRG 没有时间轴，请使用 checkpoint_out 或泵浦路径检查点',
                                 keys=('manybody.checkpoint_every_ns',))
        path = raw.get('path')
        from .infinite_workflows import normalize_chi, normalize_density_scan
        chi_sweep = normalize_chi(chi_sweep)
        density = normalize_density_scan(p.get('manybody.density_scan'), n)
        if density is not None and any(value is not None for value in (
                p.get('manybody.charge_sector'), psi0, checkpoint, chi_sweep, path,
                p.get('manybody.checkpoint_out'))):
            raise ValueError('density_scan 会逐扇区独立求解，请清空单态初值、单点扇区、χ 序列和泵浦设置')
        if density and (raw.get('resume') or p.get('manybody.return_state')):
            raise ValueError('density_scan 返回各扇区能量和密度，请清空 resume/return_state')
        if path is not None and chi_sweep is not None:
            raise ValueError('iDMRG path 与 chi_sweep 须分别运行')
        if path is not None:
            allowed = {'phis', 'reverse', 'reverse_to', 'reverse_warm', 'adaptive',
                       'max_dq_step', 'min_step', 'max_halvings', 'fidelity_min',
                       'checkpoint_prefix', 'resume', 'cold_mixer'}
            if not isinstance(path, dict) or 'phis' not in path or path.keys() - allowed:
                raise ValueError('manybody.idmrg.path 需要 phis，可选字段：%s'
                                 % ', '.join(sorted(allowed - {'phis'})))
            if p.get('manybody.return_state') or p.get('manybody.checkpoint_out') or raw.get('resume'):
                raise ConfigConflict('泵浦路径用 path.checkpoint_prefix / path.resume 保存和恢复',
                                     keys=('manybody.idmrg', 'manybody.return_state',
                                           'manybody.checkpoint_out'))
            if p.get('manybody.charge_sector') is None:
                raise ValueError('泵浦路径需要显式的 manybody.charge_sector')
            for normalized, source in zip(spec['terms'], raw['terms']):
                normalized['winding'] = source.get('winding', source.get('w', 0))
        return {
            'version': 1, 'nbody': 'many', 'equilibrium': True,
            'two_body': False, 'want': 'gs', 'method': 'idmrg',
            'method_in': 'idmrg', 'idmrg': spec,
            'calib': p.get('manybody.calib'), 'build': p.get('manybody.build'),
            'cylinder': p.get('manybody.cylinder'),
            'cylinder_receipt': spec.get('cylinder_receipt'), 'chi_sweep': chi_sweep,
            'density_scan': density,
            'n_atoms': n, 'n_sites': None,
            'chi_max': int(_mb.mb_get(p, 'manybody.chi_max')),
            'truncerr': float(_mb.mb_get(p, 'manybody.truncerr')),
            'max_sweeps': int(_mb.mb_get(p, 'manybody.max_sweeps')),
            'mixer': raw.get('mixer', True),
            'idmrg_solver_options': solver_options,
            'dmrg_diag_method': solver_options.get('diag_method'),
            'device': solver_options.get('device', 'cuda'),
            'charge_sector': p.get('manybody.charge_sector'),
            'psi0': psi0, 'psi0_checkpoint': checkpoint,
            'return_state': bool(p.get('manybody.return_state')),
            'checkpoint_out': p.get('manybody.checkpoint_out'),
            'idmrg_cut': raw.get('cut', 0 if chi_sweep else None),
            'idmrg_resume': bool(raw.get('resume', False)),
            'idmrg_path': dict(path) if path is not None else None,
            'pauli_strings': _mb.validate_pauli_strings(
                p.get('manybody.pauli_strings'), n_atoms=n),
            'mps_dtype': _mb.mb_get(p, 'manybody.mps_dtype'),
            'memory_budget_mb': p.get('manybody.memory_budget_mb'),
            'dtype': p.get('manybody.dtype') or 'float64',
            'states': [{'label': 'cell_site%d' % i} for i in range(n)],
            'labels': ['cell_site%d' % i for i in range(n)],
            'warnings': warnings,
        }
    if p.get('manybody.density_scan') is not None:
        raise ValueError('manybody.density_scan 需要 eq_backend=idmrg')
    num = _mb.mb_get(p, 'manybody.kpm_num') if num is None else num
    nvec = _mb.mb_get(p, 'manybody.kpm_nvec') if nvec is None else nvec
    seed = _mb.mb_get(p, 'manybody.seed') if seed is None else seed
    ed_max_dim = int(_mb.mb_get(p, 'manybody.ed_max_dim'))
    plan, _ = _mb.prepare_finite_model(p, want=want, warnings=warnings)
    from .twist_scan import grid_request
    grid = grid_request(p.get('manybody.twist_grid'), plan, backend, want, n_eig)
    if grid and any(p.get(key) for key in ('manybody.return_state', 'manybody.pauli_strings')):
        raise ValueError('twist_grid 返回低谱和子空间诊断，请另做单点计算原态和局域观测')
    if grid:
        n_eig = grid['n_eig']
    calib, terms, n = plan['calib'], plan['terms'], plan['n_atoms']
    Om, delta, gamma = (np.asarray(plan[name]) for name in ('Om', 'delta', 'gamma'))
    pauli_specs = _mb.validate_pauli_strings(p.get('manybody.pauli_strings'), n_atoms=n)
    if betas is None:
        betas = _mb.mb_get(p, 'manybody.betas')
    if want == 'thermal' and betas is None:
        betas = [1.]
    states = [{'label': 'atom%d' % a['id'], 'atom_id': a['id']} for a in calib['atoms']]
    dmrg_ok = (backend == 'auto' and want == 'gs' and plan['charge_sector'] is None
               and not plan['projected'] and _dmrg_ok(calib))
    source = p.get('manybody.source')
    spectrum_options = p.get('manybody.spectrum')
    # 制备态初态（另一个模型的基态 / 置换扇区投影）：平衡态也要按后端落地。
    # DMRG 走 MPS 通道（原生 TeNPy 态，同 order/charge），其余走 ED 向量通道。
    psi0 = _mb.mb_get(p, 'manybody.psi0')
    if want == 'spectrum':
        # |0⟩ 默认取 manybody.psi0；source 未给时用 psi0 本身作源态。
        # 字符串/模式在这里物化成向量（ED/Lanczos 谱）；MPS 态明确拒绝。
        if isinstance(psi0, dict) and psi0.get('kind') == 'mps':
            from .state import mps_state_to_vector
            psi0 = mps_state_to_vector(psi0, n)
        if (psi0 is not None and not isinstance(psi0, (dict, np.ndarray))
                and psi0 != 'ground'):
            from .state import MAX_VECTOR_N, state_vector
            if n > MAX_VECTOR_N:
                raise ValueError('want=spectrum 的 psi0 物化上限为 N=%d' % MAX_VECTOR_N)
            psi0 = state_vector(psi0, n)
        if source is None:
            source = {'kind': 'psi0'}
    quench_meta = None
    if isinstance(psi0, dict) and psi0.get('kind') in _mb.PREPARE_KINDS:
        psi0, quench_meta = _mb.prepare_initial_state(
            psi0, n_sites=n, solver=('tdvp' if backend == 'dmrg' else 'ed'),
            warnings=warnings,
            mps_order=p.get('manybody.mps_order'),
            charge_sector=plan['charge_sector'],
            chi_max=int(_mb.mb_get(p, 'manybody.chi_max')),
            max_sweeps=int(_mb.mb_get(p, 'manybody.max_sweeps')),
            memory_budget_mb=p.get('manybody.memory_budget_mb'),
            calib=calib, terms=terms)
        warnings.append('[平衡态] 初态由制备流程给出：%s' % (quench_meta or {}))
    return {
        'version': 1, 'nbody': 'many', 'equilibrium': True, 'two_body': False,
        'want': want, 'method': backend, 'method_in': backend, 'betas': betas,
        **_mb.model_run_fields(p, plan),
        'twist_grid': grid,
        'n_eig': n_eig if n_eig is not None else 2 if want == 'gs' and backend in ('auto', 'ed', 'lanczos') else None,
        'source': source, 'spectrum': spectrum_options,
        'pauli_strings': pauli_specs,
        'charge_sector': plan['charge_sector'],
        'return_state': bool(p.get('manybody.return_state', False)),
        'psi0': psi0,
        'quench': quench_meta,
        'mps_order': _mb.mb_get(p, 'manybody.mps_order'),
        'mps_dtype': _mb.mb_get(p, 'manybody.mps_dtype'),
        'mps_diagnostics': _mb.mb_get(p, 'manybody.mps_diagnostics'),
        'memory_budget_mb': p.get('manybody.memory_budget_mb'),
        'dtype': p.get('manybody.dtype') or 'float64',
        'device': _mb.mb_get(p, 'manybody.device'),
        'dmrg_diag_method': dmrg_diag,
        'krylov_dim': _mb.mb_get(p, 'manybody.krylov_dim'),
        'Om': Om, 'delta': delta, 'gamma': gamma,
        'kpm': dict(num=num, nvec=nvec, seed=seed),
        'qmc': dict(sweeps=int(_mb.mb_get(p, 'manybody.qmc_sweeps')),
                    burn_in=int(_mb.mb_get(p, 'manybody.qmc_burn_in')),
                    measure_every=int(_mb.mb_get(p, 'manybody.qmc_measure_every')),
                    M=p.get('manybody.qmc_M'), seed=seed),
        'dmrg': dict(chi_max=int(_mb.mb_get(p, 'manybody.chi_max')),
                     truncerr=float(_mb.mb_get(p, 'manybody.truncerr')),
                     max_sweeps=int(_mb.mb_get(p, 'manybody.max_sweeps')),
                     n_excited=n_excited,
                     chi_sweep=([int(x) for x in chi_sweep] if chi_sweep else None)),
        'states': states, 'labels': [s['label'] for s in states],
        'warnings': warnings, 'ed_max_dim': ed_max_dim, 'dmrg_ok': dmrg_ok,
    }


def run_equilibrium(spec, log=None, progress_arr=None, cancel=None):
    """平衡态 RunSpec → 统一 Result（`evolve_run` 的 many+equilibrium 分支入口）。"""
    log = log or (lambda *a: None)
    want = spec.get('want', 'gs')
    if spec.get('twist_grid') is not None:
        from .twist_scan import solve_twist_grid
        return solve_twist_grid(spec, progress_arr=progress_arr, cancel=cancel)
    if spec.get('idmrg') is not None:
        from .idmrg import idmrg_ground_state
        from .infinite_workflows import solve_chi_sweep, solve_density_scan
        options = dict(charge_sector=spec.get('charge_sector'),
            chi_max=int(spec.get('chi_max', 128)),
            truncerr=float(spec.get('truncerr', 1e-10)),
            max_sweeps=int(spec.get('max_sweeps', 20)),
            mixer=spec.get('mixer', True), progress_arr=progress_arr, cancel=cancel)
        path = spec.get('idmrg_path')
        if path is None:
            solve_options = dict(**options, mps_dtype=spec.get('mps_dtype', 'complex'),
                psi0=spec.get('psi0'), psi0_checkpoint=spec.get('psi0_checkpoint'),
                return_state=spec.get('return_state', False), checkpoint_out=spec.get('checkpoint_out'),
                cut=spec.get('idmrg_cut'), resume=spec.get('idmrg_resume', False),
                pauli_strings=spec.get('pauli_strings'), **spec.get('idmrg_solver_options', {}))
            if spec.get('chi_sweep'):
                res = solve_chi_sweep(spec['idmrg'], spec['chi_sweep'], solve_options)
            elif spec.get('density_scan'):
                res = solve_density_scan(spec['idmrg'], spec['density_scan'], solve_options)
            else:
                res = idmrg_ground_state(spec['idmrg'], **solve_options)
        else:
            from .pump import pump_sweep
            from .state import load_state_checkpoint
            checkpoint = spec.get('psi0_checkpoint')
            initial = load_state_checkpoint(checkpoint) if checkpoint else spec.get('psi0')
            pump = pump_sweep(lambda phi: spec['idmrg'], **path, **options, psi0=initial,
                              cut=spec.get('idmrg_cut') if spec.get('idmrg_cut') is not None else 0,
                              pauli_strings=spec.get('pauli_strings'), retain_states=False,
                              solver_options=spec.get('idmrg_solver_options'))
            res = dict(pump['forward'][-1], pump=pump)
        res['method'] = 'gs'
        res['want'] = 'gs'
        res['states'] = spec.get('states')
        res['labels'] = spec.get('labels')
        res['n_atoms'] = len(spec['idmrg']['cell'])
        if spec.get('cylinder_receipt') is not None:
            res['cylinder_receipt'] = spec['cylinder_receipt']
        res['sites'] = [
            dict(site_id=i, **({'pos': list(a['pos'])} if 'pos' in a else {}))
            for i, a in enumerate(spec['idmrg']['cell'])]
        from .results import describe_result
        res = describe_result(res, None)
        report_progress(progress_arr, 1.0)
        return res
    n = int(spec.get('n_atoms') or len(spec['calib']['atoms']))
    report_progress(progress_arr, 0.3)
    system = dict(calib=spec['calib'], plan=spec.get('hamiltonian_plan'),
                  Om=spec.get('Om'), delta=spec.get('delta'), gamma=spec.get('gamma'),
                  terms=spec.get('terms'),
                  n_sites=n, is_ladder=bool(spec.get('ladder')),
                  ladder=spec.get('ladder'), batch=spec.get('batch', 1),
                  dmrg_ok=bool(spec.get('dmrg_ok')),
                  charge_sector=spec.get('charge_sector'))
    system['psi0'] = spec.get('psi0')
    system['source'] = spec.get('source')
    system['spectrum'] = spec.get('spectrum')
    system['pauli_strings'] = spec.get('pauli_strings')
    system['mps_order'] = spec.get('mps_order')
    system['memory_budget_mb'] = spec.get('memory_budget_mb')
    system['dtype'] = spec.get('dtype', 'float64')
    system['device'] = spec.get('device', 'cuda')
    system['dmrg_diag_method'] = spec.get('dmrg_diag_method')
    system['krylov_dim'] = spec.get('krylov_dim', 48)
    check_cancel(progress_arr)
    kp = spec.get('kpm') or {}
    dm = spec.get('dmrg') or {}      # DMRG 截断控制（不传则用下面的默认值）
    res = eq_route.solve_equilibrium(
        system, want=want, betas=spec.get('betas'), backend=spec.get('method', 'auto'),
        k=spec.get('n_eig') or 2,
        num=kp.get('num', 400), nvec=kp.get('nvec', 1500), seed=kp.get('seed', 3),
        chi_max=int(dm.get('chi_max', 200)),
        truncerr=float(dm.get('truncerr', 1e-10)),
        max_sweeps=int(dm.get('max_sweeps', 60)),
        qmc_sweeps=int((spec.get('qmc') or {}).get('sweeps', 2000)),
        qmc_burn_in=int((spec.get('qmc') or {}).get('burn_in', 500)),
        qmc_measure_every=int((spec.get('qmc') or {}).get('measure_every', 5)),
        qmc_M=(spec.get('qmc') or {}).get('M'),
        n_excited=int(dm.get('n_excited') or 0),
        chi_sweep=dm.get('chi_sweep'),
        memory_budget_mb=spec.get('memory_budget_mb'), dtype=spec.get('dtype', 'float64'),
        return_state=bool(spec.get('return_state', False)),
        mps_dtype=spec.get('mps_dtype','auto'),mps_diagnostics=spec.get('mps_diagnostics'),
        progress_arr=progress_range(progress_arr,.3,1.),
        exact=bool(spec.get('exact', want == 'gs')))
    check_cancel(progress_arr)
    res['method'] = want
    res['states'] = spec.get('states')
    res['labels'] = spec.get('labels')
    res['n_atoms'] = n
    errors = dict(res.get('error_report') or {})
    errors['warnings'] = list(errors.get('warnings') or []) + list(spec.get('warnings') or [])
    res['error_report'] = errors
    log('[多体平衡态] want=%s → 后端 %s，n=%d' % (want, res.get('backend'), n))
    report_progress(progress_arr, 1.0)
    return res


def solve_equilibrium(cache, params, want='gs', method=None, betas=None):
    """产品/AI 直接入口：快照 → 平衡态 RunSpec → Result。"""
    return run_equilibrium(build_equilibrium(cache, params, want=want, method=method,
                                             betas=betas))
