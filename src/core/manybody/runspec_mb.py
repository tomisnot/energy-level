# -*- coding: utf-8 -*-
"""多体产品配置：完整物理模型 → 标定快照 → 可执行 RunSpec。

执行阶段消费已装配的数值模型。后端名单、能力和
参数映射来自 backends；默认值来自 schema_mb；基空间决定后再选择后端。

单位：位置 µm，能量/Ω/δ/Γ MHz，时间 ns，B Gauss。
"""
import numpy as np

from .model import TERMS
from .calib import calib_fingerprint, calib_receipt, calib_summary, validate_calib
from .calib_build import (build_calib, build_calib_from_arc, build_calib_from_file,
                          calib_dir, calibrate_memo, load_calib_file, model_from_arc_spec)
from .couplings import PAIR_TERMS, terms_from_pairs
from .backends import (TIME_BACKENDS, ConfigConflict, checkpoint_backends,
                       normalize_time_backend, validate_time_capabilities)
from .state import validate_psi_spec, load_state_checkpoint
from .hamiltonian_plan import build_plan, plan_summary
from .periodic_models import detuned_atoms, project_torus, twist_angles
from .schema_mb import (mb_get, validate_drive_segments, validate_loops,
                        validate_link_pairs, validate_pauli_strings)

__all__ = ['model_from_arc_spec', 'build_calib', 'build_calib_from_arc', 'build_calib_from_file',
           'resolve_mb_psi', 'resolve_solver', 'calibrate_memo', 'calib_summary',
           'calib_fingerprint', 'calib_receipt', 'build_run_manybody', 'validate_calib',
           'calib_from_params', 'calib_dir', 'load_calib_file', 'resolve_model',
           'drive_from_calib', 'atom_count', 'prepare_initial_state', 'CALIB_TERMS']

CALIB_TERMS = tuple(TERMS)


def _fmt_pos(pos):
    return '(%.1f,%.1f,%.1f)' % tuple(float(x) for x in pos)


def calib_from_params(p):
    return (p or {}).get('manybody.calib')


def atom_count(p):
    explicit = calib_from_params(p)
    if isinstance(explicit, dict) and isinstance(explicit.get('atoms'), (list, tuple)):
        return len(explicit['atoms'])
    return 0


def finite_model(p, *, warnings=None):
    """Apply run-level detuning, cutoff and flux to a numerical calibration."""
    explicit = calib_from_params(p)
    if explicit is None:
        raise ValueError('多体需要 manybody.calib（行内模型）。'
                         '文件或 ARC 请用 manybody.build 或 el_build_calib。')
    calib = validate_calib(explicit)
    if p.get('manybody.cylinder') is not None:
        raise ConfigConflict('manybody.cylinder 需要 eq_backend=idmrg', keys=('manybody.cylinder',))
    calib['atoms'] = detuned_atoms(calib['atoms'], p.get('manybody.delta_mhz'))
    calib = select_distance(calib, p.get('manybody.distance_cutoff_um'), warnings=warnings)
    theta = twist_angles(p.get('manybody.twist'))
    return project_torus(calib, theta) if theta is not None else calib


def select_distance(calib, cutoff, *, warnings=None, fold_images=True):
    """Trim image bonds before projection, or ordinary bonds by their distance."""
    if cutoff is None:
        return calib
    cutoff = float(cutoff)
    if not np.isfinite(cutoff) or cutoff <= 0:
        raise ValueError('manybody.distance_cutoff_um 必须为有限正数')
    positions = np.asarray([a['pos'] for a in calib['atoms']], float)
    kept, dropped = [], []
    table = 'bond_images' if 'bond_images' in calib else 'pairs'
    removed = []
    for pair in calib[table]:
        i, j = pair['i'], pair['j']
        distance = pair.get('R_um')
        if distance is None:
            distance = float(np.linalg.norm(positions[i] - positions[j]))
        if distance <= cutoff * (1. + 1e-12):
            kept.append(pair)
        else:
            dropped.append(dict(i=i, j=j, R_um=distance, reason='r_cut_product',
                                **({'shift': pair['shift']} if 'shift' in pair else {})))
            removed.append(pair)
    if dropped:
        lost = dict(calib['dropped_amp'])
        for term, key in PAIR_TERMS:
            amount = max(abs(pair[key]) for pair in removed)
            if amount:
                lost[term] = max(lost.get(term, 0.), amount)
        calib = {**calib, table: kept, 'dropped': calib['dropped'] + dropped, 'dropped_amp': lost}
        if table == 'pairs':
            calib['terms'] = terms_from_pairs(kept)
        elif fold_images:
            calib = project_torus(calib, twist_angles(calib.get('twist')))
        if warnings is not None:
            warnings.append('[多体标定] distance_cutoff_um=%.6g 丢弃 %d 条键'
                            % (cutoff, len(dropped)))
    return calib


def resolve_model(p, cache=None, *, warnings=None):
    """Compatibility entry for callers unpacking the old (calib, None, terms)."""
    calib = finite_model(p, warnings=warnings)
    return calib, None, list(calib['terms'])


def drive_from_calib(calib):
    """Read the complex Rabi drive, detuning and decay in MHz."""
    atoms = calib.get('atoms') or []
    Om = np.array([float(a.get('Omega_mhz', 0.0))
                   * np.exp(1j * float(a.get('Omega_phase_rad', 0.0)))
                   for a in atoms], complex)
    delta = np.array([float(a.get('delta_mhz', 0.0)) for a in atoms], float)
    gamma = np.array([float(a.get('gamma_mhz', 0.0)) for a in atoms], float)
    return Om, delta, gamma


def prepare_finite_model(p, *, want=None, materialize=True, warnings=None):
    """Shared preparation for finite-model queries and both RunSpec builders."""
    calib = finite_model(p, warnings=warnings)
    Om, delta, gamma = drive_from_calib(calib)
    charge = mb_get(p, 'manybody.charge_sector')
    if charge is not None and want not in (None, 'gs', 'spectrum'):
        raise ConfigConflict('charge_sector 当前仅支持基态/源态谱或支持固定扇区的含时后端',
                             keys=('manybody.charge_sector', 'manybody.want'))
    segments = None if want else validate_drive_segments(p.get('manybody.drive_segments'), len(Om))
    plan = build_plan(calib, Om=Om, delta=delta, gamma=gamma,
                      constraint=p.get('manybody.constraint'),
                      max_states=int(mb_get(p, 'manybody.ed_max_dim')), charge_sector=charge,
                      segments=segments, materialize=materialize)
    return plan, segments


def model_run_fields(p, plan):
    calib = plan['calib']
    summary = calib_summary(calib)
    return dict(calib=calib, calib_summary=summary, build=p.get('manybody.build'),
                twist=calib.get('twist'),
                label=p.get('manybody.label'), notes=p.get('manybody.notes'),
                build_receipt=calib_receipt(calib, summary=summary),
                hamiltonian_plan=plan, plan_summary=plan_summary(plan),
                n_atoms=plan['n_atoms'], dim=plan['dim'], full_dim=plan['full_dim'],
                terms=plan['terms'], template='calib')


def resolve_mb_psi(model, spec):
    """多体初态 spec 校验（回紧凑形态，**不物化** 2^N 向量）。

    与 runspec.resolve_psi 同纪律：非法**明确报错**，绝不静默回落全基态。
    None → None（engine 解释为全基态 |g…g⟩）；'ground' → engine 侧先 Lanczos 求基态。
    """
    if spec is None:
        return None
    if isinstance(spec, str) and spec == 'ground':
        return 'ground'
    # 允许直接给原子数：calib 直通路没有 ManyBodyModel 对象。
    n = int(model) if isinstance(model, int) else len(model.atoms)
    # Validate the compact grammar without allocating a 2**N vector.  The
    # execution backend materializes it only when ED actually needs it; MPS
    # consumes the local vectors directly.
    validate_psi_spec(spec, n)
    return spec


PREPARE_KINDS = ('ground_of', 'permutation_sector')


def prepare_initial_state(spec, *, n_sites, solver, warnings=None,
                          mps_order=None, charge_sector=None,
                          chi_max=200, max_sweeps=20, memory_budget_mb=None,
                          calib=None, terms=None):
    """``manybody.psi0`` 的**制备态**语法 → 具体初态（向量或原生 MPS）。

    支持两种通用形态（都不含领域知识）：

    - ``{"kind":"ground_of","calib":{…},"terms":[…]}}``：初态是*另一个模型*的基态；
    - ``{"kind":"permutation_sector","base":<psi0>,"permutation":[…],"sign":±1}``：
      把 ``base`` 投影到显式站点置换的本征扇区（要求对合），用于分支初态。

    返回 ``(psi0, meta)``；``meta`` 进 RunSpec 的 ``quench`` 字段。
    """
    kind = spec.get('kind') if isinstance(spec, dict) else None
    if kind == 'ground_of':
        return _prepare_ground_of(spec, n_sites=n_sites, solver=solver,
                                  warnings=warnings, mps_order=mps_order,
                                  charge_sector=charge_sector, chi_max=chi_max,
                                  max_sweeps=max_sweeps,
                                  memory_budget_mb=memory_budget_mb)
    if kind == 'permutation_sector':
        return _prepare_permutation_sector(
            spec, n_sites=n_sites, solver=solver, warnings=warnings,
            mps_order=mps_order, charge_sector=charge_sector, chi_max=chi_max,
            max_sweeps=max_sweeps, memory_budget_mb=memory_budget_mb,
            calib=calib, terms=terms)
    raise ValueError('未知的制备态 kind=%r；支持 %s' % (kind, ', '.join(PREPARE_KINDS)))


def _prepare_ground_of(spec, *, n_sites, solver, warnings, mps_order,
                       charge_sector, chi_max, max_sweeps, memory_budget_mb):
    from .assemble import build_H_sparse
    from .equilibrium import ground_state
    if not isinstance(spec, dict) or not spec.get('calib'):
        raise ValueError('psi0.kind=ground_of 需要 calib（初态模型）')
    calib0 = validate_calib(spec['calib'])
    if len(calib0['atoms']) != int(n_sites):
        raise ValueError('psi0 的 calib 原子数 %d ≠ 演化模型 %d'
                         % (len(calib0['atoms']), int(n_sites)))
    terms0 = list(spec.get('terms') or calib0['terms'])
    module = TIME_BACKENDS[normalize_time_backend(solver)].module
    if module in ('engine_mps', 'engine_mps_gpu'):
        from . import dmrg as _dm
        out = _dm.dmrg_cluster(calib0, None, None, chi_max=int(chi_max),
                                       max_sweeps=int(max_sweeps), return_state=True,
                                       charge_sector=charge_sector, order=mps_order,
                                       memory_budget_mb=memory_budget_mb)
        if warnings is not None:
            warnings.append('[初态] ground_of 由 DMRG 准备：E0=%r，chi=%r'
                            % (out.get('E0'), out.get('chi')))
        return out['state'], {'kind': 'ground_of', 'prepared_by': 'dmrg',
                              'E0': float(out['E0']), 'terms': terms0}
    H = build_H_sparse(calib0, terms=terms0)
    if H.shape[0] > (1 << 20):
        raise ValueError('ED 初态维度 %d 过大；请指定 MPS 后端（solver=tdvp）'
                         % H.shape[0])
    r = ground_state(H, dense_max=2048, k=1)
    vec = np.asarray(r['vec'], complex).reshape(-1)
    if warnings is not None:
        warnings.append('[初态] ground_of 由 ED 准备：E0=%r，dim=%d'
                        % (r.get('E0'), vec.size))
    return vec, {'kind': 'ground_of', 'prepared_by': 'ed',
                 'E0': float(r['E0']), 'terms': terms0}


def _validate_involution(permutation, n_sites):
    n = int(n_sites)
    if not isinstance(permutation, (list, tuple)) or len(permutation) != n:
        raise ValueError('permutation 必须是长度 %d 的下标列表' % n)
    p = [int(x) for x in permutation]
    if sorted(p) != list(range(n)):
        raise ValueError('permutation 必须是 0..%d-1 的置换' % (n - 1))
    if any(p[p[i]] != i for i in range(n)):
        raise ValueError('permutation 必须是对合（U²=I）才能定义 ±1 扇区')
    return p


def _project_vector(vec, n_sites, permutation, sign):
    """把全空间态矢投影到置换算符的 ±1 本征空间。返回 (归一化向量, 权重, 重叠)。"""
    n = int(n_sites)
    vec = np.asarray(vec, complex).reshape(-1)
    if vec.size != (1 << n):
        raise ValueError('初态向量长度 %d ≠ 2^N=%d' % (vec.size, 1 << n))
    idx = np.arange(vec.size, dtype=np.int64)
    shifts = np.arange(n - 1, -1, -1)
    bits = (idx[:, None] >> shifts) & 1                      # (dim, n)，site0=MSB
    target = bits[:, np.asarray(permutation)] @ (1 << shifts)
    permuted = np.empty_like(vec)
    permuted[target] = vec
    overlap = float(np.vdot(vec, permuted).real)
    weight = float(np.clip((1.0 + sign * overlap) / 2.0, 0.0, 1.0))
    if weight <= 1e-12:
        raise ValueError('该扇区投影权重 %.3g 太小：base 落在相反本征空间'
                         '（<P>=%.6g，sign=%+d）' % (weight, overlap, sign))
    out = (vec + sign * permuted) / 2.0
    out = out / np.linalg.norm(out)
    return out, weight, overlap


def _product_mps_state(calib, base, order, charge_sector):
    """乘积态初态（模式串/索引/None）→ 原生 TeNPy 态（与演化同 order/charge）。"""
    from . import dmrg as _dm
    from .state import product_vectors, make_mps_state
    from tenpy.networks.mps import MPS
    order = list(order)
    n = len(calib['atoms'])
    vectors = product_vectors(None if base is None else base, n)
    p_state = [int(round(abs(v[1]) ** 2)) for v in vectors]   # 0=|g⟩(up) 1=|r⟩(down)
    _, onsite, couplings, _info = _dm.terms_from_calib(calib, None, None)
    conserve = 'Sz' if charge_sector is not None else None
    model = _dm.cluster_model(onsite, couplings, conserve=conserve)
    psi = MPS.from_product_state(model.lat.mps_sites(),
                                 [p_state[int(a)] for a in order], bc='finite')
    return make_mps_state(psi, order, charge_sector)


def _prepare_permutation_sector(spec, *, n_sites, solver, warnings, mps_order,
                                charge_sector, chi_max, max_sweeps,
                                memory_budget_mb, calib, terms):
    from .state import state_vector
    sign = spec.get('sign', 1)
    if isinstance(sign, bool) or int(sign) not in (-1, 1):
        raise ValueError('permutation_sector 的 sign 取 +1 或 -1')
    sign = int(sign)
    permutation = _validate_involution(spec.get('permutation'), n_sites)
    base = spec.get('base')
    if base is None:
        raise ValueError('permutation_sector 需要 base（任意 psi0 语法；'
                         '如 None/模式串/{kind:"ground_of",…}）')
    module = TIME_BACKENDS[normalize_time_backend(solver)].module
    if module == 'engine_ed':
        if isinstance(base, dict) and base.get('kind') in PREPARE_KINDS:
            base_vec, base_meta = prepare_initial_state(
                base, n_sites=n_sites, solver=solver, warnings=warnings,
                mps_order=mps_order, charge_sector=charge_sector,
                chi_max=chi_max, max_sweeps=max_sweeps,
                memory_budget_mb=memory_budget_mb, calib=calib, terms=terms)
        else:
            base_vec, base_meta = np.asarray(state_vector(base, n_sites), complex), None
        vec, weight, overlap = _project_vector(base_vec, n_sites, permutation, sign)
        if warnings is not None:
            warnings.append('[初态] permutation_sector(sign=%+d) 由 ED 投影：'
                            '权重=%.9g，<P>_base=%.9g' % (sign, weight, overlap))
        return vec, {'kind': 'permutation_sector', 'prepared_by': 'ed', 'sign': sign,
                     'projection_weight': weight,
                     'sector_overlap': float(sign),
                     'base_overlap': float(overlap),
                     'permutation_overlap': float(sign),
                     'base': base_meta}
    # MPS 后端：先拿 base 的原生态，再走 mps_symmetry 的投影
    from . import mps_symmetry
    if isinstance(base, dict) and base.get('kind') == 'mps':
        state, base_meta = base, None
    elif isinstance(base, dict) and base.get('kind') in PREPARE_KINDS:
        state, base_meta = prepare_initial_state(
            base, n_sites=n_sites, solver=solver, warnings=warnings,
            mps_order=mps_order, charge_sector=charge_sector, chi_max=chi_max,
            max_sweeps=max_sweeps, memory_budget_mb=memory_budget_mb,
            calib=calib, terms=terms)
    else:
        if calib is None:
            raise ValueError('MPS 的 permutation_sector 需要 calib（用来建乘积态）')
        from . import dmrg as _dm
        # 初态的 MPS 顺序必须与**本次运行**一致：DMRG/演化不会隐式重排
        # （否则报 Warm-start order mismatch）。
        default_order, _o, _c, _i = _dm.terms_from_calib(calib, None, None)
        order = list(mps_order) if mps_order is not None else default_order
        state = _product_mps_state(calib, base, order, charge_sector)
        base_meta = {'kind': 'product', 'order': order}
    out = mps_symmetry.project_permutation_sector(
        state, permutation, sign, chi_max=chi_max,
        memory_budget_mb=memory_budget_mb)
    weight = float(out.get('projection_weight'))
    sector_overlap = float(np.real(out.get('permutation_overlap', 0.0)))
    if warnings is not None:
        warnings.append('[初态] permutation_sector(sign=%+d) 由 MPS 投影：'
                        '权重=%.9g，<P>=%.9g' % (sign, weight, sector_overlap))
    return out['state'], {'kind': 'permutation_sector', 'prepared_by': 'mps',
                          'sign': sign,
                          'projection_weight': weight,
                          'sector_overlap': sector_overlap,
                          # 权重 → 基态在扇区上的重叠：w=(1+sign·<P>)/2
                          'base_overlap': float((2.0 * weight - 1.0) / sign),
                          'permutation_overlap': sector_overlap,
                          'base': base_meta}


def resolve_solver(solver, n_atoms, ed_max_dim, warnings, effective_dim=None, *, charge_sector=None):
    """Choose ED/TDVP using the effective basis dimension, then normalize aliases."""
    dim = (1 << int(n_atoms)) if effective_dim is None else int(effective_dim)
    name = normalize_time_backend(solver)
    if name == 'auto' and charge_sector is not None:
        warnings.append('[多体] solver=auto → tdvp（固定 charge_sector）')
        return 'tdvp'
    if name in ('auto', 'ed'):
        if dim > int(ed_max_dim):
            if name == 'ed':
                raise ValueError('多体 ED 有效维度 %d 超 ed_max_dim=%d' % (dim, ed_max_dim))
            name = 'tdvp'
        else:
            name = 'ed'
        if normalize_time_backend(solver) == 'auto':
            warnings.append('[多体] solver=auto → %s（有效维度=%d）' % (name, dim))
    return name


def _backend_options(p, solver, ed_max_dim):
    """Map only the declared options, using schema defaults including zero values."""
    backend = TIME_BACKENDS[solver]
    options = {}
    for suffix, kw in backend.options:
        value = mb_get(p, 'manybody.' + suffix)
        if value is not None:
            options[kw] = value
    if 'svd_driver' in options and options['svd_driver'] == 'auto':
        options['svd_driver'] = None
    if backend.module in ('engine_mps', 'engine_mps_gpu'):
        options['algorithm'] = backend.algorithm or solver
        options['return_state'] = bool(mb_get(p, 'manybody.return_state'))
    if backend.native_state:
        options['return_state'] = bool(mb_get(p, 'manybody.return_state'))
    # checkpoint 需要同一份原生态：强制 return_state（摘要里仍只给元信息）。
    if mb_get(p, 'manybody.checkpoint_out'):
        options['checkpoint_out'] = str(mb_get(p, 'manybody.checkpoint_out'))
        options['return_state'] = True
    if backend.segments and backend.interp:
        options['drive_interp'] = mb_get(p, 'manybody.drive_interp') or 'left'
    if backend.charge:
        options['charge_sector'] = mb_get(p, 'manybody.charge_sector')
    if solver == 'ed':
        options['max_dim'] = ed_max_dim
        options['record_psi'] = bool(mb_get(p, 'manybody.return_state'))
    options['want_observables'] = bool(mb_get(p, 'manybody.want_observables'))
    return options


def _validate_checkpoint_state(state, *, n, solver, order, charge_sector=None):
    """checkpoint 原生态 -> 本次运行的一致性（不重排、不投影；任一不符报错）。"""
    backend = state.get('backend')
    module = TIME_BACKENDS[normalize_time_backend(solver)].module
    allowed = checkpoint_backends(backend)
    if not allowed:
        raise ValueError('checkpoint 的 backend=%r 不是可接续的原生态'
                         '（仅 tenpy 与 tdvp-dense）' % (backend,))
    if module not in {TIME_BACKENDS[name].module for name in allowed}:
        raise ConfigConflict(
            'manybody.psi0_checkpoint（backend=%r）不能交给 solver=%s；请改用 %s'
            % (backend, solver, ' / '.join(allowed)),
            keys=('manybody.psi0_checkpoint', 'manybody.solver'))
    if state.get('local_basis') != ['g', 'r']:
        raise ValueError('checkpoint 的 local_basis 必须是 [g, r]')
    saved_order = list(map(int, state.get('order') or []))
    expected_order = list(map(int, order))
    if len(saved_order) != int(n):
        raise ValueError('checkpoint 的原子数 %d ≠ 本次运行 %d'
                         % (len(saved_order), int(n)))
    if saved_order != expected_order:
        raise ValueError('checkpoint 的 order 与本次运行不一致（%s vs %s）；'
                         '不会隐式重排——请用同一个 mps_order 重跑或换文件'
                         % (saved_order, expected_order))
    saved_charge = state.get('charge_sector')
    if (charge_sector is None) != (saved_charge is None):
        raise ValueError('charge_sector 不一致：checkpoint=%r，本次运行=%r；'
                         '扇区决定模型，不能靠猜（固定电荷与无电荷的态不可互换）'
                         % (saved_charge, charge_sector))
    if charge_sector is not None and int(saved_charge) != int(charge_sector):
        raise ValueError('checkpoint 的 charge_sector=%r ≠ 本次运行 %r'
                         % (saved_charge, charge_sector))
    return backend


def build_run_manybody(cache, params, *, pump=None, method=None, diag=False):
    """Build a real-time RunSpec from the submitted numerical model."""
    from ..runspec import SPEC_VERSION, _time_grid, god_kwargs_from_params, _filter_kw, engine_fn
    p = params or {}
    warnings = []
    t = _time_grid(p)
    ed_max_dim = int(mb_get(p, 'manybody.ed_max_dim'))
    plan, segments = prepare_finite_model(p, warnings=warnings)
    calib, terms, n = plan['calib'], plan['terms'], plan['n_atoms']
    Om, delta, gamma = (np.asarray(plan[name]) for name in ('Om', 'delta', 'gamma'))
    charge = plan['charge_sector']

    solver_in = method or mb_get(p, 'manybody.solver')
    if int(mb_get(p, 'manybody.n_excited') or 0):
        raise ConfigConflict(
            'manybody.n_excited 只对平衡态 want="gs" + eq_backend="dmrg" 有意义；'
            '含时演化不读它（当前 want=%r）' % (p.get('manybody.want') or ''),
            keys=('manybody.n_excited', 'manybody.want'))
    psi0_checkpoint = p.get('manybody.psi0_checkpoint')
    if psi0_checkpoint:
        if p.get('manybody.psi0') is not None:
            # 配置是持久的：上一轮残留的 psi0 不该让这一轮直接失败。
            # build 层只读，所以"以 checkpoint 为准 + 明确告警"，不改用户配置。
            warnings.append(
                '[初态] 同时设了 manybody.psi0=%r 与 psi0_checkpoint=%r：'
                '本次以 checkpoint 为准，残留的 psi0 被忽略'
                % (str(p.get('manybody.psi0'))[:40], psi0_checkpoint))
        psi0_raw = load_state_checkpoint(str(psi0_checkpoint))
    else:
        psi0_raw = p.get('manybody.psi0')
    if isinstance(psi0_raw, dict) and psi0_raw.get('kind') == 'infinite_mps':
        raise ConfigConflict('无限 MPS 只能作为无限 iDMRG 初态，不能用于有限含时演化',
                             keys=('manybody.psi0_checkpoint' if psi0_checkpoint else 'manybody.psi0',))
    quench = isinstance(psi0_raw, dict) and psi0_raw.get('kind') in PREPARE_KINDS
    # `ground_of` 要先知道后端（ED 出向量 / MPS 出原生态）才能准备，故留到
    # solver 解析之后再落地；其余初态语法在这里照旧校验。
    psi0 = None if quench else resolve_mb_psi(n, psi0_raw)
    solver_request = solver_in
    if isinstance(psi0, dict) and psi0.get('kind') == 'mps':
        if str(solver_in or 'auto').lower() == 'auto':
            native = psi0.get('backend')
            solver_request = {
                'tenpy': 'tdvp',
                'tdvp-dense': 'tdvp-dense',
                'torch': 'swap-tebd-gpu',
            }.get(native)
            if solver_request is None:
                raise ConfigConflict(
                    '未知的 MPS 初态 backend=%r；支持 tenpy/tdvp-dense/torch'
                    % (native,), keys=('manybody.psi0',))
            warnings.append('[多体] solver=auto 按 MPS 初态选择 '+solver_request)
    solver = resolve_solver(solver_request, n, ed_max_dim, warnings,
                            effective_dim=plan['dim'], charge_sector=charge)
    backend = TIME_BACKENDS[solver]
    mps_order = mb_get(p, 'manybody.mps_order')
    if mps_order is not None and not backend.order:
        warnings.append(f'[多体] {solver} 忽略 manybody.mps_order')
        mps_order = None
    if psi0_checkpoint:
        order_run = mps_order
        if order_run is None:
            from .dmrg import terms_from_calib
            order_run = list(terms_from_calib(calib, None, None)[0])
        _validate_checkpoint_state(
            psi0, n=n, solver=solver, order=list(map(int, order_run)),
            charge_sector=charge)
        warnings.append('[初态] 由 checkpoint %r 读入（backend=%s）'
                        % (psi0_checkpoint, psi0.get('backend')))
    quench_meta = None
    if quench:
        # 制备态初态（另一个模型的基态 / 置换扇区投影）。按已解析的后端落地：
        # ED 给全空间向量，MPS 给原生 TeNPy 态（同 order/charge）。
        psi0, quench_meta = prepare_initial_state(
            psi0_raw, n_sites=n, solver=solver, warnings=warnings,
            mps_order=mps_order,
            charge_sector=charge,
            chi_max=int(mb_get(p, 'manybody.chi_max')),
            max_sweeps=int(mb_get(p, 'manybody.max_sweeps')),
            memory_budget_mb=p.get('manybody.memory_budget_mb'),
            calib=calib, terms=terms)
    if isinstance(segments, dict) and not backend.compact_drive:
        compact_ok = ' / '.join(name for name, b in TIME_BACKENDS.items()
                                if b.compact_drive)
        raise ConfigConflict(
            '紧凑 manybody.drive_segments（kind=exp/linear）只接 %s；'
            '%s 需要旧的整表规格' % (compact_ok, solver),
            keys=('manybody.drive_segments', 'manybody.solver'))
    drive_interp = mb_get(p, 'manybody.drive_interp') or 'left'
    if drive_interp not in ('left', 'midpoint'):
        raise ConfigConflict('manybody.drive_interp 须为 left/midpoint，得到 %r'
                             % (drive_interp,),
                             keys=('manybody.drive_interp',))
    if segments and drive_interp != 'left' and not backend.interp:
        raise ConfigConflict(
            '%s 尚不支持 drive_interp=%s（只接声明 interp 的后端）'
            % (solver, drive_interp),
            keys=('manybody.drive_interp',))
    # ``checkpoint_out``：只有声明 checkpoint 的原生态后端能落盘；路径在 build 阶段
    # 先校验（存在即拒），真正写盘仍在引擎末尾（原子写，不允许静默覆盖）。
    checkpoint_out = p.get('manybody.checkpoint_out')
    if checkpoint_out and not backend.checkpoint:
        alternatives = ' / '.join(name for name, b in TIME_BACKENDS.items()
                                 if b.checkpoint)
        raise ConfigConflict(
            'manybody.checkpoint_out 只支持原生态 MPS 后端；当前 solver=%s。'
            '可用的 solver：%s' % (solver, alternatives),
            keys=('manybody.checkpoint_out', 'manybody.solver'))
    if checkpoint_out:
        from .state import checkpoint_path
        checkpoint_path(str(checkpoint_out), for_write=True)
    probe_steps = int(mb_get(p, 'manybody.probe_steps') or 0)
    if probe_steps and not backend.probe:
        raise ConfigConflict(
            'manybody.probe_steps 当前支持 tdvp-dense / tdvp-cuda；当前 solver=%s'
            % solver, keys=('manybody.probe_steps', 'manybody.solver'))
    checkpoint_every = mb_get(p, 'manybody.checkpoint_every_ns')
    if checkpoint_every is not None:
        if not backend.periodic_checkpoint:
            raise ConfigConflict(
                'manybody.checkpoint_every_ns 当前支持 tdvp-dense / tdvp-cuda；'
                '当前 solver=%s 请用 checkpoint_out + 手动分段' % solver,
                keys=('manybody.checkpoint_every_ns', 'manybody.solver'))
        if not checkpoint_out:
            raise ConfigConflict(
                'manybody.checkpoint_every_ns 需要同时给 manybody.checkpoint_out'
                '（周期文件以它为基名）',
                keys=('manybody.checkpoint_every_ns', 'manybody.checkpoint_out'))
        if float(checkpoint_every) <= 0:
            raise ConfigConflict('manybody.checkpoint_every_ns 必须 > 0',
                                 keys=('manybody.checkpoint_every_ns',))
    pauli_specs = validate_pauli_strings(p.get('manybody.pauli_strings'), n_atoms=n)
    validate_time_capabilities(
        solver, segments=segments, plan=plan, gamma=gamma, psi0=psi0,
        return_state=mb_get(p, 'manybody.return_state'),
        charge_sector=charge,
        collapse_ops=mb_get(p, 'manybody.collapse_ops'), mps_order=mps_order,
        pauli_strings=pauli_specs)
    if plan['projected']:
        warnings.append('[多体装配] %s：dim %d → %d' %
                        (plan['constraint']['kind'], plan['full_dim'], plan['dim']))
    ek = _backend_options(p, solver, ed_max_dim)
    # float32 的 SVD 噪声底约 1e-7；1e-10 的截断会把纯噪声态留在键里。
    dtype_eff = str(ek.get('dtype') or '')
    if dtype_eff == 'float32' and float(ek.get('truncerr', 1e-10)) < 1e-6:
        warnings.append('[精度] dtype=float32 时 truncerr 从 %g 提到 1e-6'
                        '（complex64 的噪声底约 1e-7；模型默认仍记 1e-10）'
                        % float(ek.get('truncerr')))
        ek['truncerr'] = 1e-6
    if pauli_specs:
        # 规范化后的 [{'label','terms'}] 才是引擎要的形状（原始快照里可能是
        # 纯列表/带 label 的 dict 混写），所以在这里覆盖，不走 options 直通。
        ek['pauli_strings'] = pauli_specs
    extras, dropped = _filter_kw(engine_fn(solver, 'many'),
                                  god_kwargs_from_params(p, pair=False, diag=diag))
    ek.update(extras)
    if dropped:
        warnings.append('[多体引擎参数] %s 不接收：%s' % (solver, ', '.join(sorted(dropped))))

    # 标定的"被丢项"报告（关项/截断不许静默，对齐 static_phase_keep 口径）
    model_fields = model_run_fields(p, plan)
    receipt = model_fields['build_receipt']
    off = {k: v for k, v in (calib.get('dropped_amp') or {}).items() if v}
    if off:
        warnings.append('[多体标定] 关闭项的最大被丢幅值(MHz)：%s'
                        % {k: round(float(v), 6) for k, v in off.items()})
    ndrop = receipt['n_dropped']
    if ndrop:
        warnings.append('[多体标定] 标定截断/丢弃 %d 对（尾项未计入 H）' % ndrop)
    guarded = receipt['n_guarded']
    if guarded:
        warnings.append('[多体标定] %d 个近简并中间态被 guard 剔除'
                        '（downfolding 在该支不适用，见 M0 诚实边界）' % guarded)

    states = [{'label': 'atom%d@%s' % (a['id'], _fmt_pos(a['pos'])),
               'atom_id': a['id']} for a in calib['atoms']]
    # 分段常数驱动的**结构校验**必须在 build 阶段失败并点名第几段/哪个键/期望多长；
    # 不能等到工作线程 `_propagate_segments` 才炸（报错不指向病因）。
    loops = validate_loops(p.get('manybody.loops'), n)
    link_pairs = validate_link_pairs(p.get('manybody.link_pairs'), n)
    # A requested loop is itself a set of directed links.  Include those links
    # automatically so every real-time backend can return a loop phase/winding
    # time series without a solver-specific special case.
    if loops is not None:
        required = [(a, b) for loop in loops
                    for a, b in zip(loop, loop[1:] + loop[:1])]
        link_pairs = list(link_pairs or [])
        for pair in required:
            if pair not in link_pairs and (pair[1], pair[0]) not in link_pairs:
                link_pairs.append(pair)
    eta = p.get('manybody.eta')
    if eta is not None:
        eta = [float(x) for x in eta]
        if len(eta) != n:
            raise ConfigConflict('manybody.eta 长度 %d ≠ 原子数 %d' % (len(eta), n),
                                 keys=('manybody.eta',))
        eta_kw, eta_dropped = _filter_kw(engine_fn(solver, 'many'), {'eta': eta})
        ek.update(eta_kw)
        if eta_dropped:
            warnings.append('[观测量] %s 不接收 eta：P_z 不会输出' % solver)
    if 'manybody.want_observables' in p:
        ek['want_observables'] = bool(p.get('manybody.want_observables'))
    if loops is not None:
        ek['loops'] = loops
    if link_pairs is not None:
        ek['link_pairs'] = link_pairs
    return {
        'version': SPEC_VERSION, 'two_body': False, 'nbody': 'many',
        'method': solver, 'method_in': solver_in,
        't': t,
        **model_fields,
        'eta': ([float(x) for x in eta] if eta is not None else None),
        'psi0': psi0, 'Om': Om, 'delta': delta, 'gamma': gamma,
        'quench': quench_meta,
        'segments': segments,
        'collapse_ops': p.get('manybody.collapse_ops') or [],
        'n_trajectories': int(p.get('manybody.n_trajectories') or 32),
        'engine_kwargs': ek, 'warnings': warnings,
        # 逐原子身份（卡片/摘要/扫描用）。**不再给别的形态占位**：
        # 判"这是哪一档"一律读 run['kind']（run_model.attach 统一补），
        # 需要别的形态的键就读方自己 .get——宁可缺键，不要假值。
        'states': states, 'labels': [s['label'] for s in states],
    }
