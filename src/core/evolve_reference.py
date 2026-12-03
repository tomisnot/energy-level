# -*- coding: utf-8 -*-
"""参考积分器（t74 自 evolve_sambe 归位）：H0 相互作用绘景 + 自适应 ODE。

角色：① sambe 引擎含耗散（decays 非空）时的执行路径；② 全库的
第一性原理权威参照（rtol/atol 显式、可选双容差 verify）。
- 幺正（decays 空）：DOP853；
- 耗散：同绘景密度矩阵 + BDF（Lindblad 跳变算符在相互作用绘景下
  时不变，与实验室系严格等价）；按浴模式组装电偶极跳跃算符。
"""
import numpy as np
from scipy.integrate import solve_ivp

from .evolve_util import CONV, as_vector, env_at, split_field_loss
from .field_build import (_validate_fields, coupling_matrix, feature_max_step,
                          fixed_position_fields)
from .grid_fields import DecayOperators


def evolve_reference(states, fields, psi0, t_grid, decays=None,
                     rtol=1e-9, atol=1e-11, verify=False,
                     progress_arr=None, record_amp=False, log=None,
                     E_shift=None, mw_arb=None, field_loss=None, bbr_temperature_K=0.):
    """实验室系第一性原理参考积分器（零模型近似 + 显式容差）。

    - 幺正（decays 空）：H0 相互作用绘景 + DOP853（自适应、嵌入式误差控制）；
    - 耗散（decays 非空）：同绘景密度矩阵 + BDF；
      跳变算符在相互作用绘景下时不变（相位抵消），与实验室系严格等价。
    verify=True：容差收紧 10× 重跑，结果附 verify_diff（布居最大差）。
    返回 dict(t, pops, states, om_mhz, method='exact', backend='reference-*',
              loss, [psi_amp | rho, verify_diff])。
    """
    log = log or (lambda *a: None)
    if progress_arr is None:
        progress_arr = np.zeros(2)
    t = np.asarray(t_grid, float)
    T = float(t[-1])
    fields = fixed_position_fields(fields)
    _validate_fields(fields, direct=True)
    psi0v = as_vector(states, psi0)
    N = len(states)
    E = np.array([s['E_mhz'] for s in states], float)
    if E_shift is not None:                  # C1：远失谐 AC 位移，与 sambe 同序
        E = E + np.asarray(E_shift, float)
    E = E - float(E.min())
    terms = [(coupling_matrix(f), float(f['omega_L_mhz']), f.get('waveform'))
             for f in fields]
    arbitrary = [(np.asarray(matrix, complex), env, group['phase_fn'])
                 for group in (mw_arb or []) for matrix, env in zip(group['As'], group['envs'])]
    sinks = [(int(channel['src']), float(channel['out_mhz']) * 1e-3, channel['env_fn'],
              channel['kind']) for channel in getattr(field_loss, 'channels', ())
             if channel['out_mhz'] > 0.]
    # 窄特征步长保护（2026-09-22，与 `field_build.env_span` 同一份事故）：
    # 自适应 DOP853 的步长由它**看得见**的最快振荡决定；窄脉冲可能整个落在两步
    # 之间（`exp(−(t−c)²/2σ²)` 在 |t−c| ≳ 19σ 时下溢到 0.0）⇒ 每次 RHS 求值的
    # 包络**恰为 0** ⇒ 结果**逐位等于零场**且无报错。实测本函数（全库"权威锚"）
    # 在 T=620 ns / σ=0.5 ns 下 max P_e 恒 0.000000e+00（解析值 1.550e-5）。
    # 仅在深混叠区（T/特征 > 64）生效 ⇒ 既有宽脉冲场景（σ=60/T=400）为 no-op。
    envelopes = [entry[2] for entry in terms] + [entry[1] for entry in arbitrary]
    _ms = feature_max_step(envelopes + [entry[2] for entry in sinks], T)
    _max_step = np.inf if _ms is None else float(_ms)

    def coupling_at(tv):
        V = np.zeros((N, N), complex)
        for A, wL, wf in terms:
            positive = 0.5 * env_at(wf, tv) * np.exp(-1j * CONV * wL * tv) * A
            V += positive + positive.conj().T
        for matrix, env, phase in arbitrary:
            V += env_at(env, tv) * np.cos(env_at(phase, tv)) * matrix
        return V

    def _run_unitary(rtl, atl):
        def _rhs_sambe(tv, y):
            u = np.exp(1j * CONV * E * tv)
            return -1j * CONV * (u * (coupling_at(tv) @ (np.conj(u) * y)))
        sol = solve_ivp(_rhs_sambe, (0.0, T), psi0v, method='DOP853',
                        t_eval=t, rtol=rtl, atol=atl, max_step=_max_step)
        if not sol.success:
            raise RuntimeError(f'reference 积分失败: {sol.message}')
        return sol                              # 相互作用绘景振幅（.y / .nfev）

    radiation = DecayOperators(decays or [], states, float(bbr_temperature_K))
    if not radiation.channels and not sinks:
        from .coupling import stage_progress
        stage_progress(progress_arr, 1, 0.0)  # 阶段 1：参考积分（无内部钩子）
        sol1 = _run_unitary(rtol, atol)
        yI = sol1.y
        pops = np.abs(yI).T ** 2
        out = dict(t=t, pops=pops, states=states,
                   om_mhz=[float(np.abs(A).max()) for A, _, _ in terms],
                   method='exact', backend='reference-dop853',
                   loss=np.zeros(len(t)), radiative_loss=np.zeros(len(t)),
                   error_report=dict(backend='reference-dop853',
                                     solver='DOP853', nfev=int(sol1.nfev),
                                     max_norm_dev=float(np.max(np.abs(
                                         pops.sum(axis=1) - 1.0)))))
        if record_amp:
            uT = np.exp(1j * CONV * E * T)     # 实验室系末态振幅
            out['psi_amp'] = np.conj(uT) * yI[:, -1]
        if verify:
            y2 = _run_unitary(rtol / 10.0, atol / 10.0).y
            out['verify_diff'] = float(np.max(
                np.abs(np.abs(y2).T ** 2 - pops)))
            log(f'[reference] 双容差验证：Δpops={out["verify_diff"]:.2e}'
                f'（rtol={rtol:.1e}）')
        stage_progress(progress_arr, 2, 1.0)
        return out

    # ---- Lindblad（同绘景密度矩阵；L 时不变） ----
    outside = radiation.targets == N
    radiative_rates = np.bincount(radiation.sources[outside], radiation.line_rates[outside],
                                  minlength=N) * 1e-3
    has_radiative_sink = bool(radiative_rates.any())
    field_sink_index = N + has_radiative_sink
    field_kinds = dict.fromkeys(kind for _, _, _, kind in sinks)
    field_kinds = {kind: index for index, kind in enumerate(field_kinds)}
    N_eff = field_sink_index + len(field_kinds)
    field_diagonal = np.arange(field_sink_index, N_eff)
    gram = np.diag(radiative_rates).astype(complex)
    products = []
    for group in radiation.groups:
        if radiation.targets[group[0]] != N:
            jump = np.sqrt(1e-3) * radiation.matrix(group, N)
            adjoint = jump.conj().T
            gram += adjoint @ jump
            products.append((jump, adjoint))
    rho0 = np.zeros((N_eff, N_eff), complex)
    rho0[:N, :N] = np.outer(psi0v, psi0v.conj())

    def rhs_me(tv, rv):
        rho = rv.reshape((N_eff, N_eff), order='F')
        u = np.exp(1j * CONV * E * tv)
        V = coupling_at(tv)
        H = np.zeros((N_eff, N_eff), complex)
        H[:N, :N] = (u[:, None] * V) * np.conj(u)[None, :]
        d = -1j * CONV * (H @ rho - rho @ H)
        retained = rho[:N, :N]
        change = d[:N, :N]
        change -= 0.5 * (gram @ retained + retained @ gram)
        for jump, adjoint in products:
            change += jump @ retained @ adjoint
        if has_radiative_sink:
            d[N, N] += radiative_rates @ retained.diagonal()
        if sinks:
            rates = np.zeros((len(field_kinds), N))
            for source, rate, env, kind in sinks:
                rates[field_kinds[kind], source] += rate * env_at(env, tv)**2
            total = rates.sum(axis=0)
            change -= 0.5 * (total[:, None] + total[None, :]) * retained
            d[field_diagonal, field_diagonal] += rates @ retained.diagonal()
        return d.ravel(order='F')

    def _run_mastereq(rtl, atl):
        # BDF：支持复数 y（Radau 不支持；耗散率可致刚性，隐式多步稳定）
        sol = solve_ivp(rhs_me, (0.0, T), rho0.ravel(order='F'),
                        method='BDF', t_eval=t, rtol=rtl, atol=atl,
                        max_step=_max_step)
        if not sol.success:
            raise RuntimeError(f'reference(Lindblad) 积分失败: {sol.message}')
        return sol

    from .coupling import stage_progress
    stage_progress(progress_arr, 1, 0.0)      # 阶段 1：主方程积分
    sol1 = _run_mastereq(rtol, atol)
    rv = sol1.y
    pops = np.zeros((len(t), N))
    loss = np.zeros(len(t))
    radiative_loss = np.zeros(len(t))
    field_losses = np.zeros((len(t), len(field_kinds)))
    for k in range(len(t)):
        rho_k = rv[:, k].reshape((N_eff, N_eff), order='F')
        dg = np.real(np.diag(rho_k))
        pops[k] = dg[:N]
        loss[k] = dg[N:].sum()
        if has_radiative_sink:
            radiative_loss[k] = dg[N]
        field_losses[k] = dg[field_sink_index:]
    out = dict(t=t, pops=np.clip(pops, 0.0, None), states=states,
               om_mhz=[float(np.abs(A).max()) for A, _, _ in terms],
               method='exact', backend='reference-bdf', loss=loss, radiative_loss=radiative_loss,
               error_report=dict(backend='reference-bdf', solver='BDF',
                                 nfev=int(sol1.nfev),
                                 max_norm_dev=float(np.max(np.abs(
                                     pops.sum(axis=1) + loss - 1.0)))))
    if field_loss is not None and getattr(field_loss, 'channels', None):
        comp = split_field_loss(t, pops, radiative_rates, field_loss, trap=field_loss.trap)
        comp['spont'] = radiative_loss
        for kind, index in field_kinds.items():
            comp[kind] = field_losses[:, index]
        out['loss_components'] = comp
    if record_amp:
        phase = np.ones(N_eff, complex)
        phase[:N] = np.exp(-1j * CONV * E * T)
        rho = rv[:, -1].reshape((N_eff, N_eff), order='F')
        rho = phase[:, None] * rho * phase.conj()[None, :]
        if N_eff > N + 1:
            rho[N, N] = np.trace(rho[N:, N:])
            rho = rho[:N + 1, :N + 1]
        out['rho'] = rho
    if verify:
        rv2 = _run_mastereq(rtol / 10.0, atol / 10.0).y
        pops2 = np.zeros_like(pops)
        for k in range(len(t)):
            pops2[k] = np.real(np.diag(
                rv2[:, k].reshape((N_eff, N_eff), order='F')))[:N]
        out['verify_diff'] = float(np.max(np.abs(pops2 - pops)))
        log(f'[reference] 双容差验证：Δpops={out["verify_diff"]:.2e}'
            f'（rtol={rtol:.1e}）')
    stage_progress(progress_arr, 2, 1.0)
    return out
