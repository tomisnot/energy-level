# -*- coding: utf-8 -*-
"""Point-atom evolution in the diagonal interaction picture.

Optical carriers use Sambe blocks. Laboratory-frame microwave quadratures,
sampled drives and the joint dipole operator act within each block. The
full_couplings option bypasses solver-side coupling reductions.
"""
import numpy as np
from scipy import sparse

from .evolve_util import (as_vector, _loss_and_norm,
                          pair_psi0_vector, split_field_loss, CONV, env_at)
from . import tensor as _tensor
from .tensor_fields import lift_pair_fields, lift_side_operator
from .diag import h_snapshot_ok as _h_snap_ok
from .diag import h_snapshot_note as _h_snap_note
from .coupling import (rhs_phi_pairs, pack_rhs, stage_progress,
                       static_phase_keep, mw_pair_keep, mw_cap_mhz,
                       dop853_driver_mixed, SQUARED_ENVELOPE)
from .detuned import fold_detuned_pairs
from .field_build import (coupling_matrix, feature_max_step, fixed_position_fields, group_by_freq,
                          harmonic_components)
from .sambe import (embed, lift_carrier, photon_geometry, photon_raising,
                    resolve_photon_orders, sector_sum_pops, sector_sum_amp)

from .static_atom import MW_MAX_MHZ
from .evolve_reference import evolve_reference
from .grid_fields import _decay_channels
from .coupling import R_CRIT
from .param import Param   # 就地参数声明（值+元数据同处；protocol.engine_params() 扫出全表）


# ==== 本模块的参数（就地定义；Param 声明值+元数据同处，透明子类读点免改）====
ATOL_RTOL_RATIO = Param(1e-2, 'atol/rtol 比（派生 DEFAULT_ATOL 用；非独立旋钮）', tier='internal')
BW_OPT = Param(2e4, '光场对过滤带宽（mixed）', unit='MHz', tier='run')
DEFAULT_RTOL = Param(1e-8, '积分相对容差（mixed 入口默认 rtol）', tier='run')
DEFAULT_ATOL = Param(DEFAULT_RTOL * ATOL_RTOL_RATIO, '积分绝对容差（派生 = DEFAULT_RTOL × ATOL_RTOL_RATIO，非独立旋钮）', tier='internal')
M_EST_TOL = Param(1e-6, '光子块截断容差', tier='run')


def ac_ize_physical_E(energies, fields, r_crit=None):
    """Compatibility entry for the Sambe pair solver."""
    reduced, shifts, _ = fold_detuned_pairs(
        energies, fields, max_mixing=R_CRIT if r_crit is None else r_crit)
    return energies, [coupling_matrix(field) for field in reduced], shifts


def _assemble_H_snapshot(D_full, pairs, t, C, gamma=None, tags=None):
    """Reconstruct the solver's Hamiltonian terms in MHz at the requested time."""
    t = float(t)
    dim = np.asarray(D_full).size
    # 尺寸保护：策略的唯一所有者在 core/diag.py（阈值/判定/说明同源）
    if not _h_snap_ok(dim):
        return _h_snap_note(dim)
    terms = dict(
        K0=np.diag(np.asarray(D_full, complex)),
        AC对角=np.zeros((dim, dim), complex),
        耗散=np.zeros((dim, dim), complex),
    )
    for k, p in enumerate(pairs):
        a, b, v, dD, is_mw, w, env = p[:7]
        e = env_at(env, t)
        if e == 0.0:
            continue
        ph = np.exp(1j * C * dD * t)
        if is_mw == SQUARED_ENVELOPE:
            e *= e
            name = '耗散' if v.imag else 'AC对角'
        elif is_mw == 2:
            e *= np.sin(C * w * t)
        elif is_mw == 1:
            phase = env_at(p[7], t) if len(p) > 7 and p[7] is not None else C * w * t
            e *= np.cos(phase)
        if is_mw != SQUARED_ENVELOPE:
            name = tags[k] if tags is not None else ('微波' if is_mw else '光场')
        if name not in terms:
            terms[name] = np.zeros((dim, dim), complex)
        val = e * v * ph
        terms[name][a, b] += val
        if a != b:
            terms[name][b, a] += np.conj(val)
    if gamma is not None:
        g = np.asarray(gamma, float)
        if np.any(g):
            terms['耗散'] += np.diag(-0.5j * g)
    return terms


def _fmt_budget(v):
    """成本预算的日志显示（None/空 = 不限制）。"""
    return "不限制" if v is None or float(v) <= 0.0 else f"{float(v):g} rad"


def _cost_report(setup, states, T, phase_budget, alts=(1e4, 4e4)):
    """**运行前成本报告**（不积分）：保留集多大 / 最远失谐 / 预计步数，
    以及"若改上某个成本档"会删掉什么、能快多少。

    为什么要它：成本只该"换速度"，不该默默改模型。默认不限制 → 保留全部
    真实耦合，但用户有权知道这要付多少，并**在运行前**决定要不要省。
    步数标定沿用 t80 的锚：最坏总步数 ≈ C·Δ_max·T/0.535。
    """
    Cv = CONV
    mw = [p for p in setup.pairs if p[4] in (1, 2)]
    dets = [abs(abs(float(p[3])) - float(p[5])) for p in mw]
    dmax = max(dets) if dets else 0.0
    rep = {
        'ok': True, 'T_ns': float(T), 'budget': phase_budget,
        'n_pairs': len(setup.pairs), 'n_mw': len(mw),
        'max_det_mhz': dmax,
        'mw_cap_mhz': float(setup.mw_cap),
        'est_steps': (Cv * dmax * float(T) / 0.535) if dmax else 0.0,
        'n_drop_phase': int(setup.mw_pair_stats.get('drop_phase', 0)),
        'alt': {},
    }
    if dets:
        i = int(np.argmax(dets))
        a, b = int(mw[i][0]), int(mw[i][1])
        rep['worst'] = {
            'a': a, 'b': b,
            'label_a': states[a].get('label', '') if a < len(states) else '',
            'label_b': states[b].get('label', '') if b < len(states) else '',
            'abs_v_mhz': float(abs(complex(mw[i][2]))),
            'det_mhz': float(dets[i]),
        }
    for b in alts:
        cap = float(b) / (Cv * max(float(T), 1e-12))
        keep = [d for d in dets if d <= cap]
        nd = len(dets) - len(keep)
        dnew = max(keep) if keep else 0.0
        rep['alt'][b] = {
            'cap_mhz': cap, 'n_drop': nd, 'max_det_mhz': dnew,
            'est_steps': (Cv * dnew * float(T) / 0.535) if dnew else 0.0,
            'speedup': (dmax / dnew) if dnew > 0 else float('inf'),
        }
    return rep


class _MixedSetup:
    """混合引擎预计算：光场光子块 + φ-帧耦合对统一打包。"""

    def __init__(self, E, grps_opt, grps_mw, N, M_override=None,
                 bw_opt=None, mw_cap=None, mw_arb=None, t_end_ns=None,
                 phase_budget=None, initial=None, full_couplings=False):
        self.N = N
        self.E = np.asarray(E, float)
        Ms = resolve_photon_orders(self.E, grps_opt, M_override, initial=initial,
                                   duration=t_end_ns, tol=M_EST_TOL)
        self.M_used = Ms
        self.T = float(t_end_ns) if t_end_ns else None
        # t75/t80：过滤带宽覆写——None = 用本模块顶部的 BW_OPT
        self.bw = (np.inf if full_couplings else
                   float(bw_opt) if bw_opt is not None else BW_OPT)
        # 微波候选窗 = 相预算派生（mw_cap_mhz(T)），再夹绝对上界 MW_MAX_MHZ
        # —— 与 `build_two_field` 的 `min(mw_cap_mhz, MW_MAX_MHZ)` 同构，
        # 保证两引擎保留集一致、且 MW_MAX_MHZ 这个旋钮在任何路径都真的生效。
        # 显式 mw_cap 覆写 = 绝对 MHz；无 T（脚本直调）退回绝对上界。
        if mw_cap is not None:
            self.mw_cap = float(mw_cap)
        elif self.T is not None:
            self.mw_cap = min(mw_cap_mhz(self.T, phase_budget),
                              MW_MAX_MHZ)
        else:
            self.mw_cap = MW_MAX_MHZ
        self.mw_pair_stats = {'keep': 0, 'drop_cap': 0, 'drop_phase': 0,
                               'drop_cost_loud': 0, 'loud_max_om': 0.0,
                               'loud_max_det': 0.0}
        self.geometry = photon_geometry(self.E, grps_opt, Ms)
        self.P = self.geometry['P']
        self.dim = self.geometry['dim']
        self.p_center = self.geometry['p_center']
        self.D_full = self.geometry['diag']

        self.pairs = []
        self.bw_drop_stats = {'n': 0, 'max_abs_v_mhz': 0.0}
        for gi, group in enumerate(grps_opt):
            raising = photon_raising(self.geometry, gi)
            for matrix, wf in zip(group['As'], group['envs']):
                # The positive-frequency block step is strictly lower triangular.
                upper = lift_carrier(raising, matrix).getH().tocoo()
                for a, b, value in zip(upper.row, upper.col, upper.data):
                    gap = float(self.D_full[a] - self.D_full[b])
                    if abs(gap) < self.bw or abs(gap) <= 4. * abs(value):
                        self.pairs.append((int(a), int(b), value, gap, 0, 0., wf))
                    else:
                        self.bw_drop_stats['n'] += 1
                        self.bw_drop_stats['max_abs_v_mhz'] = max(
                            self.bw_drop_stats['max_abs_v_mhz'], abs(value))
        for group in grps_mw:
            frequency = float(group['omega_mhz'])
            for matrix, env in zip(group['As'], group['envs']):
                cos_matrix, sin_matrix = harmonic_components(matrix)
                for mode, hermitian in ((1, cos_matrix), (2, sin_matrix)):
                    upper = sparse.triu(hermitian, format='coo')
                    for i, j, value in zip(upper.row, upper.col, upper.data):
                        gap = self.E[i] - self.E[j]
                        amplitude = max(abs(matrix[i, j]), abs(matrix[j, i]))
                        # Only nonzero Fourier entries can supply the "resonant" denominator.
                        detuning = min(
                            abs(gap - frequency) if matrix[i, j] else np.inf,
                            abs(gap + frequency) if matrix[j, i] else np.inf)
                        phase_keep = self.T is None or mw_pair_keep(amplitude, detuning, self.T)
                        filtered = not full_couplings and frequency > 0. and detuning > 2. * amplitude
                        if filtered and detuning > self.mw_cap:
                            self.mw_pair_stats['drop_cap'] += 1
                            if phase_keep:
                                self.mw_pair_stats['drop_cost_loud'] += 1
                                if amplitude > self.mw_pair_stats['loud_max_om']:
                                    self.mw_pair_stats['loud_max_om'] = amplitude
                                    self.mw_pair_stats['loud_max_det'] = detuning
                            continue
                        if filtered and not phase_keep:
                            self.mw_pair_stats['drop_phase'] += 1
                            continue
                        self.mw_pair_stats['keep'] += 1
                        for block in range(self.P):
                            offset = block * N
                            self.pairs.append((offset + int(i), offset + int(j), value,
                                               gap, mode, frequency, env))
        # 任意波形微波（t79）：8 元组带 ph_fn → 内核走 cos(φ(t)) 查表。
        # 选对判据不能用单一 w（信号无单载频），改用**信号瞬时频率带宽**
        # [band0, band1]（arbitrary_mw_group 给出）+ 同一成本预算 mw_cap 容差。
        # 为什么不照 hard 那样全收：mixed 的 φ-帧里光学对会带 THz 相位把
        # 积分器钉死，且与光场光子块双重计入；hard 无光子块故可全收。
        for g in (mw_arb or []):
            ph_fn = g.get('phase_fn')
            band = g.get('band_mhz')
            for A, env in zip(g['As'], g['envs']):
                upper = sparse.triu(A, format='coo')
                for i, j, value in zip(upper.row, upper.col, upper.data):
                    gap = self.E[i] - self.E[j]
                    if (band is not None and not full_couplings
                            and not band[0] - self.mw_cap <= abs(gap) <= band[1] + self.mw_cap):
                        self.mw_pair_stats['drop_cap'] += 1
                        continue
                    for block in range(self.P):
                        offset = block * N
                        self.pairs.append((offset + int(i), offset + int(j), value,
                                           gap, 1, 0., env, ph_fn))

    def add_diagonal(self, level, value, waveform):
        for block in range(self.P):
            i = block * self.N + level
            self.pairs.append((i, i, value, 0., SQUARED_ENVELOPE, 0., waveform))


def _integrate(setup, initial, times, tol, max_step, max_step_hard, progress, driver, diag,
               gamma=None):
    from scipy.integrate import solve_ivp

    duration = float(times[-1])
    pack = pack_rhs(setup.pairs, duration)
    rhs_args = tuple(pack[key] for key in (
        'iis', 'jjs', 'vals', 'dDs', 'is_mw', 'wcos', 'n_pairs_w', 'env_tab',
        'env_dt', 'has_ph', 'ph_tab')) + (float(CONV), gamma)
    hard = max_step_hard
    if hard is None:
        envelopes = {id(pair[6]): pair[6] for pair in setup.pairs}
        hard = feature_max_step(envelopes.values(), duration)
    stat = np.zeros(6 if diag else 4)
    dt_hist = np.zeros((100000, 2)) if diag else np.zeros((0, 2))
    progress = np.asarray(progress[:3], float)
    stage_progress(progress, 0, .9)
    if driver == 'numba':
        y = dop853_driver_mixed(
            initial, times, duration, float(tol), DEFAULT_ATOL, max_step, progress,
            stat, dt_hist, float(hard or 0.), *rhs_args)
    elif driver == 'scipy':
        stage_progress(progress, 1, 0.)
        step = min(max_step, hard) if hard else max_step
        solution = solve_ivp(lambda t, state: rhs_phi_pairs(t, state, *rhs_args), (0., duration),
                             initial, method='DOP853', t_eval=times, rtol=tol,
                             atol=DEFAULT_ATOL, max_step=step)
        if not solution.success:
            raise RuntimeError('mixed 积分失败：%s' % solution.message)
        y = solution.y.T
        stat[0] = solution.nfev
    else:
        raise ValueError('mixed driver 须为 numba 或 scipy')
    return y, stat, dt_hist


def _diagnostics(setup, t, y, stat, dt_hist, norm_dev, meta, *,
                 gamma=None, tags=None, n_couplings=None):
    pairs = setup.pairs[:n_couplings]
    names = ('a', 'b', 'v', 'dD', 'is_mw', 'w')
    columns = zip(*(pair[:6] for pair in pairs)) if pairs else ((),) * len(names)
    data = {name: np.asarray(column, dtype=dtype)
            for name, column, dtype in zip(names, columns, (int, int, complex, float, int, float))}
    data['is_mw'] = (data['is_mw'] != 0).astype(int)
    vmax = float(np.max(np.abs(data['v']), initial=0.))
    sample = np.linspace(0, len(t) - 1, min(len(t), 240)).astype(int)
    dt = dt_hist[:int(stat[4])]
    stats = setup.mw_pair_stats
    common = dict(method='mixed', P=setup.P, dim=setup.dim, stride=setup.N,
                  M=setup.M_used, t_end=float(t[-1]), n_pairs=len(pairs), keep=stats['keep'],
                  n_drop_cap=stats['drop_cap'], n_drop_phase=stats['drop_phase'],
                  bw=float(setup.bw), n_drop_bw=setup.bw_drop_stats['n'], max_abs_v_mhz=vmax,
                  max_drop_bw_abs_v_mhz=setup.bw_drop_stats['max_abs_v_mhz'])
    return dict(
        meta={**common, **meta},
        photon=dict(Ms=setup.M_used, P=setup.P, dim=setup.dim,
                    strides=setup.geometry['strides'], nvecs=np.asarray(setup.geometry['nvecs']),
                    D_full=setup.D_full),
        pairs=dict(data, n=len(pairs), max_abs_v_mhz=vmax),
        solver=dict(t_steps=dt[:, 0], dt=dt[:, 1], nfev=int(stat[0]), n_acc=int(stat[1]),
                    n_rej=int(stat[2]), norm_dev=norm_dev),
        trajectory=dict(t=t[sample], sector_amps={
            p: np.abs(y[sample, p*setup.N:(p+1)*setup.N]) for p in range(setup.P)}),
        H_snapshots=({float(tv): _assemble_H_snapshot(setup.D_full, setup.pairs, tv, CONV,
                                                     gamma=gamma, tags=tags)
                      for tv in np.linspace(0., t[-1], 5)} if _h_snap_ok(setup.dim)
                     else {'skipped': _h_snap_note(setup.dim)}))


def evolve_mixed(states, fields, psi0, t_grid, tol=None,
                 max_step=0.05, max_step_hard=None,
                 progress_arr=None, log=None, record_amp=False,
                 driver='numba', decays=None,
                 per_freq_M=None, r_crit=None, diag=False,
                 bw_opt=None, mw_cap=None, mw_max=None, mw_arb=None,
                 phase_budget=None, dry_run=False, field_loss=None,
                 bbr_temperature_K=0., full_couplings=False):
    """混合引擎主入口：φ-帧单 DOP853（光场 Sambe 结构 + 微波 cos 硬积分）。

    fields : kind='exact' 场列表（build_fields_exact 输出；光场 + 微波混合）。
             **无光场合法**（纯微波，或光波被 AC 化/选择定则全部剔除）：
             光子维退化 P=1，自动等价于实验室系微波当场精确积分（t77）。
    tol    : DOP853 相对容差
    max_step : DOP853 最大步长（ns；微波 17GHz 载波自动限步，0.05 保守）
    driver : 'numba'（dop853 核心层）| 'scipy'（对照）
    decays : t62 耗散——寿命通道列表（落点=丢失，NonHermitian 对角；
            与 hard 引擎同语义，_single_loss_rates；显式落点/纯退相拒绝）
    per_freq_M : t75 上帝模式覆写——逐载频光子块阶数（int 全组/list 逐组；
            None=自动探针 _m_analytic）
    r_crit : 孤立远失谐对的最大 |Ω/(2δ)|。0 保留所有显式耦合。
    full_couplings : 关闭 AC 化、带宽窗和微波对筛选。
    diag   : t75 诊断快照——True 时 out['diag'] 附结构化中间产物
            （能级/AC 化/光子块几何/耦合对/H(t) 快照/步长历史/扇区轨迹）
    bw_opt / mw_cap / mw_max : t75/t80 上帝模式覆写——φ-帧光场过滤带宽 /
            微波候选窗**绝对**上界（MHz）/ 微波-光场分界（None=默认）
    phase_budget : t80 上帝模式覆写——微波候选窗的**无量纲相预算**（rad），
            默认 params.PHASE_BUDGET（微波候选窗的主旋钮）
    """
    tol = DEFAULT_RTOL if tol is None else tol
    log = log or (lambda *a: None)
    t = np.asarray(t_grid, float)
    if progress_arr is None:
        progress_arr = np.zeros(3)
    stage_progress(progress_arr, 0, 0.0)     # 阶段 0：装配/JIT 装载
    N = len(states)
    E = np.array([s['E_mhz'] for s in states], float)
    E = E - float(E.min())
    psi0v = as_vector(states, psi0)
    C = CONV
    fields = fixed_position_fields(fields)

    # 有显式落点（落点=某个内态）时，NonHermitian 的"只支持汇"契约不覆盖它，
    # 转交给已被 grid / sambe / reference 三方验证的 Lindblad 参考积分器，
    # 而不是静默地把整个速率记成 loss（那会让原子永远回不到基态）。
    if decays and (any(ch.get('to') is not None for ch in decays)
                   or any(ch['out_mhz'] > 0. for ch in getattr(field_loss, 'channels', ()))):
        if log:
            log('[mixed] Lindblad 路径处理布居转移或独立损耗通道')
        return evolve_reference(states, fields, psi0, t_grid, decays=decays,
                                progress_arr=progress_arr, log=log,
                                record_amp=record_amp, mw_arb=mw_arb,
                                field_loss=field_loss, bbr_temperature_K=bbr_temperature_K,
                                rtol=tol, atol=DEFAULT_ATOL)
    # t62 耗散（落点=丢失）：Gamma_ns（/ns）→ gamma（MHz）传给内核；
    # Gamma_ns 收尾的 loss 曲线复用，不重复计算（t77 清理）
    gamma = None
    Gamma_ns = np.zeros(N)
    if decays:
        rates, _ = _decay_channels(decays, states, float(bbr_temperature_K))
        Gamma_ns = rates * 1e-3
        if np.any(Gamma_ns):
            gamma = Gamma_ns / CONV
            log(f'[mixed] 耗散 {int((Gamma_ns > 0).sum())} 态'
                f'（落点=丢失，NonHermitian）')
    mm = float(mw_max) if mw_max is not None else MW_MAX_MHZ
    T = float(t[-1])
    rc = 0. if full_couplings else float(R_CRIT if r_crit is None else r_crit)
    reduced, all_shifts, ac_report = fold_detuned_pairs(E, fields, max_mixing=rc, duration=T,
                                                      decaying=Gamma_ns > 0.)
    grps_opt = group_by_freq(f for f in reduced if f['omega_L_mhz'] > mm)
    grps_mw = group_by_freq(f for f in reduced if f['omega_L_mhz'] <= mm)
    setup = _MixedSetup(E, grps_opt, grps_mw, N, M_override=per_freq_M,
                        bw_opt=bw_opt, mw_cap=mw_cap, mw_arb=mw_arb,
                        t_end_ns=T, phase_budget=phase_budget,
                        initial=psi0v, full_couplings=full_couplings)
    ac_waves = [(shift, field.get('waveform')) for field, shift in zip(fields, all_shifts)
                if np.any(shift)]
    gamma = None if gamma is None else np.tile(gamma, setup.P)
    log(f'[mixed] AC 折叠 {sum(row["n_ac"] for row in ac_report)} 对，P={setup.P} dim={setup.dim}')
    _st = setup.mw_pair_stats
    log(f'[mixed] {len(setup.pairs)} 个耦合，微波带宽筛出 {_st["drop_cap"]} 对，'
        f'累计相位筛出 {_st["drop_phase"]} 对')
    if not setup.pairs and (grps_mw or mw_arb):
        log('[mixed] 当前微波在基组内无保留耦合。请检查中间态、偏振和求解筛选。')
    if _st.get('drop_cost_loud'):
        # 成本剔除但 Θ 判据本来会保留 → 这是"拉长窗口反而丢路径"的典型信号，
        # 必须吵闹（否则只有"布居不动"这一个无从下手的现象）。
        log(f'[mixed] ⚠ 有 {_st["drop_cost_loud"]} 对**仅因成本窗被剔除**'
            f'（Θ 判据本会保留，最强一对 |Ω|={_st["loud_max_om"]:.3g} MHz /'
            f' Δ={_st["loud_max_det"]:.3g} MHz）。窗宽 = PHASE_BUDGET/(C·T)，'
            f'此处 T={T:g} ns 给出 {setup.mw_cap:.4g} MHz；'
            f'若该远失谐通道是物理的一部分（通常是），请把成本预算留空'
            f'（= 不限制，当前 {_fmt_budget(phase_budget)}）。'
            f'成本只该"换速度"，不该默默改模型。')

    if dry_run:
        # 运行前预检：装配（成本窗/保留集）到此为止，**不积分**。
        # GUI 用它给出"这次要付多少"的报告，由用户决定是否上成本档。
        return {'dry_run': True, 'method': 'mixed',
                'cost': _cost_report(setup, states, T, phase_budget)}

    n_couplings = len(setup.pairs)
    for shift, waveform in ac_waves:
        for level in np.flatnonzero(shift):
            setup.add_diagonal(int(level), shift[level], waveform)
    for channel in getattr(field_loss, 'channels', ()):
        if channel['out_mhz'] > 0.:
            # Convert the decay rate from MHz to Hamiltonian units.
            value = -0.5j * channel['out_mhz'] / (2. * np.pi)
            setup.add_diagonal(int(channel['src']), value, channel['env_fn'])

    y_out, stat, dt_hist = _integrate(
        setup, embed(psi0v, setup, N), t, tol, max_step, max_step_hard,
        progress_arr, driver, diag, gamma)

    # 输出：φ → X = e^{−iC·D·t}·φ → 投影物理布居
    # y_out: (len(t), dim)（numba driver 与 scipy 均此布局）
    stage_progress(progress_arr, 2, 0.0)     # 阶段 2：收尾（φ→物理投影）
    pops = np.zeros((len(t), N))
    for i in range(len(t)):
        # t73b：相干扇和大（解析精确——光子相位恰对消；旧非相干和带
        # O(Ω/ω) 系统误差，22 态场景实测 ~4e-3）
        pops[i] = sector_sum_pops(y_out[i], setup.P, N)
        stage_progress(progress_arr, 2, i / max(len(t) - 1, 1))
    stage_progress(progress_arr, 2, 1.0)
    comp = None
    norm = pops.sum(axis=1)
    radiative_loss = np.maximum(norm[0] - norm, 0.) if Gamma_ns.any() else np.zeros(len(t))
    if field_loss is not None and getattr(field_loss, 'channels', None):
        comp = split_field_loss(t, pops, Gamma_ns, field_loss,
                                trap=getattr(field_loss, 'trap', None))
        comp['spont'] = radiative_loss
        loss = comp['spont'] + comp['scatter'] + comp['photoion']
    else:
        loss = radiative_loss
    norm_dev = float(np.max(np.abs(norm + loss - 1.)))
    out_diag = None
    if diag:
        meta = dict(backend='mixed-phi-dop853', N=N, M_user=per_freq_M is not None,
                    r_crit=rc, tol=float(tol), max_step=float(max_step),
                    mw_cap=float(setup.mw_cap), mw_max=float(mm), labels=[s['label'] for s in states])
        out_diag = _diagnostics(setup, t, y_out, stat, dt_hist, norm_dev, meta,
                                gamma=gamma, n_couplings=n_couplings)
        shifts = np.asarray(all_shifts).reshape(-1, N)
        fields_report = []
        for f0, f1, shift in zip(fields, reduced, shifts):
            n0 = int(np.count_nonzero(coupling_matrix(f0)))
            n1 = int(np.count_nonzero(coupling_matrix(f1)))
            fields_report.append(dict(omega=float(f0['omega_L_mhz']), n_before=n0, n_kept=n1,
                                      n_acized=n0 - n1, shift_min=float(shift.min()),
                                      shift_max=float(shift.max())))
        out_diag['acize'] = dict(r_crit=rc, fields=fields_report, shift=shifts.sum(axis=0),
                                 n_shifted=int(np.any(shifts != 0., axis=0).sum()))
    out = dict(t=t, pops=pops, states=states,
               om_mhz=[float(np.abs(np.asarray(g['As'][0])).max())
                       for g in grps_mw] if grps_mw else [],
               method='mixed', backend='mixed-phi-dop853',
               loss=loss, radiative_loss=radiative_loss,
               diag=out_diag,
               error_report=dict(n_segments=int(stat[1]),
                                 nfev=int(stat[0]), n_acc=int(stat[1]),
                                 n_rej=int(stat[2]), dt_min_hit=False,
                                 max_norm_dev=norm_dev,
                                 P=setup.P, dim=setup.dim, Ms=setup.M_used,
                                 full_couplings=bool(full_couplings),
                                 optical_dropped=setup.bw_drop_stats['n'],
                                 microwave_dropped=(setup.mw_pair_stats['drop_cap'] +
                                                    setup.mw_pair_stats['drop_phase']),
                                 ac_shifted_waves=len(ac_waves),
                                 ac=ac_report))
    if comp is not None:
        out['loss_components'] = comp
    if record_amp:
        # ⚠ 2026-09-22 修（手册 §8.8）：原为
        #     Xf = exp(-1j*C*setup.D_full*T) * y_out[-1];  out['psi_amp'] = Xf
        # 两个错：① 长度是**扩展维** N·P（其余单体引擎 hard/sambe/reference/
        # twofield 一律回 N 维物理振幅）；② 给的是 Sambe 的 X，不是物理振幅。
        # `sector_sum_amp` 正是本引擎算 pops 用的同一个重构（见上方
        # `pops[i] = sector_sum_pops(y_out[i], setup.P, N)`）⇒ 与 pops 同源、长度 N。
        out['psi_amp'] = np.exp(-1j * CONV * E * T) * sector_sum_amp(y_out[-1], setup.P, N)
    return out


# ============================================================
# 两体混合引擎
# ============================================================


def evolve_mixed_pair(states, fields_A, fields_B, psi0_A, psi0_B, t_grid,
                      vdd_matrix=None, R_um=None, theta_deg=0.0, phi_deg=0.0,
                      cache=None, tol=None, max_step=0.05, progress_arr=None,
                      log=None, record_amp=False, decays_A=None, decays_B=None,
                      driver='numba', r_crit=None, diag=False, bw_opt=None,
                      mw_cap=None, mw_max=None, mw_arb_A=None, mw_arb_B=None,
                      phase_budget=None, psi0_pair=None, max_step_hard=None,
                      per_freq_M=None, full_couplings=False):
    """Point atoms with side-specific drives and a joint dipole interaction."""
    log = log or (lambda *a: None)
    tol = DEFAULT_RTOL if tol is None else tol
    progress = np.zeros(3) if progress_arr is None else progress_arr
    stage_progress(progress, 0, 0.)
    t = np.asarray(t_grid, float)
    T = float(t[-1])
    n = len(states)
    n_pair = n * n
    E = np.array([s['E_mhz'] for s in states], float)
    E -= E.min()
    energy = (E[:, None] + E[None, :]).ravel()
    initial = pair_psi0_vector(states, psi0_A, psi0_B, psi0_pair)

    if vdd_matrix is None and R_um is not None:
        from . import pair_core
        if cache is None:
            raise ValueError('计算两体 V_dd 需要 cache')
        vdd_matrix = pair_core.vdd_sparse(cache, states, R_um, theta_deg, phi_deg)
    interaction = None
    if vdd_matrix is not None:
        interaction = sparse.csr_matrix(vdd_matrix, dtype=complex)
        if interaction.shape != (n_pair, n_pair):
            raise ValueError('V_dd 矩阵维度与两体基组不一致')
        difference = interaction - interaction.getH()
        if difference.nnz and np.max(np.abs(difference.data)) > 1e-9:
            raise ValueError('V_dd 须为厄米算符')
        energy += interaction.diagonal().real

    if r_crit is not None and float(r_crit) != 0.:
        log('[mixed_pair] 联合两体算符保留显式耦合，未对单原子场做 AC 消元')
    mm = float(MW_MAX_MHZ if mw_max is None else mw_max)
    fields = lift_pair_fields(fields_A, fields_B, n)
    optical = group_by_freq(f for f in fields if f['omega_L_mhz'] > mm)
    microwave = group_by_freq(f for f in fields if f['omega_L_mhz'] <= mm)
    arbitrary = [dict(group, As=[lift_side_operator(matrix, n, side) for matrix in group['As']])
                 for side, groups in (('A', mw_arb_A), ('B', mw_arb_B)) for group in (groups or [])]
    setup = _MixedSetup(energy, optical, microwave, n_pair, M_override=per_freq_M,
                        bw_opt=bw_opt, mw_cap=mw_cap, mw_arb=arbitrary, t_end_ns=T,
                        phase_budget=phase_budget, initial=initial, full_couplings=full_couplings)
    vdd_dropped = 0
    tags = ['微波' if pair[4] else '光场' for pair in setup.pairs]
    if interaction is not None:
        upper = sparse.triu(interaction, k=1, format='coo')
        gaps = energy[upper.row] - energy[upper.col]
        keep = (np.ones(upper.nnz, bool) if full_couplings else
                static_phase_keep(upper.data, gaps, T)[0])
        vdd_dropped = int((~keep).sum())
        for i, j, value, gap in zip(upper.row[keep], upper.col[keep], upper.data[keep], gaps[keep]):
            for block in range(setup.P):
                offset = block * n_pair
                setup.pairs.append((int(i) + offset, int(j) + offset, value, gap, 0, 0., None))
                tags.append('V_dd')

    gamma_A, gamma_B, has_decay = _tensor._pair_loss_vectors(
        states, decays_A, decays_B, n, n_pair)
    gamma = np.tile((gamma_A + gamma_B) / CONV, setup.P) if has_decay else None
    y, stat, dt_hist = _integrate(setup, embed(initial, setup, n_pair), t, tol, max_step,
                                  max_step_hard, progress, driver, diag, gamma)
    stage_progress(progress, 2, 0.)
    pops = np.stack([sector_sum_pops(row, setup.P, n_pair) for row in y])
    loss_A, _ = _loss_and_norm(pops, gamma_A, t)
    loss_B, _ = _loss_and_norm(pops, gamma_B, t)
    norm_dev = float(np.max(np.abs(pops.sum(axis=1) + loss_A + loss_B - 1.)))
    out = dict(t=t, states=states, pops=pops, pops_A=_tensor._reduce_A(pops, n),
               pops_B=_tensor._reduce_B(pops, n), loss_A=loss_A, loss_B=loss_B,
               method='mixed', backend='mixed-phi-dop853-pair', diag=None,
               om_mhz=[float(abs(g['As'][0]).max()) for g in microwave],
               error_report=dict(nfev=int(stat[0]), n_acc=int(stat[1]), n_rej=int(stat[2]),
                                 max_norm_dev=norm_dev, P=setup.P, dim=setup.dim,
                                 Ms=setup.M_used, full_couplings=bool(full_couplings),
                                 optical_dropped=setup.bw_drop_stats['n'],
                                 microwave_dropped=(setup.mw_pair_stats['drop_cap'] +
                                                    setup.mw_pair_stats['drop_phase']),
                                 vdd_dropped=vdd_dropped))
    if record_amp:
        out['psi_amp'] = np.exp(-1j * CONV * energy * T) * sector_sum_amp(y[-1], setup.P, n_pair)
    if diag:
        out['diag'] = _diagnostics(setup, t, y, stat, dt_hist, norm_dev, dict(N=n),
                                   gamma=gamma, tags=tags)
        out['diag']['acize'] = dict(r_crit=0., fields=[], n_shifted=0, shift=np.zeros(n_pair))
    stage_progress(progress, 2, 1.)
    return out
