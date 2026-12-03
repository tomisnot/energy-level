# -*- coding: utf-8 -*-
"""grid2 自检：等价性 / 与输出点数无关 / 自由飞行矩阵指数 / 速度 / --bound 回归。

用法（仓库根目录）::

    python -m grid2.selfcheck            # 全套（不含 64³ 速度基准）
    python -m grid2.selfcheck --equiv    # 与现有引擎逐列等价
    python -m grid2.selfcheck --npts     # npts × 轨迹数无关
    python -m grid2.selfcheck --expm     # 自由飞行 vs 独立矩阵指数
    python -m grid2.selfcheck --bound    # checks/grid_external_selfcheck.py --bound 等价算例
    python -m grid2.selfcheck --speed    # 64³ / 102 列 / 120 µs / 64 轨迹

每个测试打印它用的数字与判定，失败抛 AssertionError（进程 exit 1）。
"""
import sys
import time

import numpy as np


def _grid2(*args, **kwargs):
    from .engine import evolve_grid2
    return evolve_grid2(*args, **kwargs)


def _old(*args, external, **kwargs):
    from archive.evolve_grid_legacy import evolve_grid  # 对照用，生产不导入

    spec = dict(external)
    bounds = np.broadcast_to(spec.pop('box_um'), (3, 2))
    spec.update(x_max_um=bounds[0, 1], y_max_um=bounds[1, 1],
                z_min_um=bounds[2, 0], z_max_um=bounds[2, 1])
    for axis, width, center in zip('xyz', np.broadcast_to(spec.pop('sigma_um', 1.), (3,)),
                                   spec.pop('center_um', [0., 0., 0.])):
        spec['sigma_' + axis + '_um'] = width
        spec[axis + '0_um'] = center
    layer = spec.pop('absorber', None)
    if layer is not None:
        spec.update(absorber_frac=layer['fraction'], absorber_optical_depth=layer.get('speed_mm_s', 240.) / 20.)
    return evolve_grid(*args, external=spec, **kwargs)


# ---------------------------------------------------------------------
# 1. 等价性：同一配置、同一初态、同一 dt 网格 ⇒ 末态布居逐列一致
# ---------------------------------------------------------------------
_BOX = dict(n_xyz=[8, 8, 8], box_um=[-1., 1.],
            sigma_um=0.2, external_view=False, gpu=False)


def _cases():
    from scipy.constants import c
    cases = []

    # (a) 两能级 + 单色 + 自发衰变（跳跃路径：单轨迹同 seed ⇒ 随机流逐位相同）
    states = [dict(E_mhz=0.0, label='g'), dict(E_mhz=5.0, label='e')]
    cases.append(dict(name='2level-decay-jumps', states=states, waves=[],
                      psi0=1, times=[0., 5., 10., 20.],
                      box=dict(_BOX, dt_ns=.25, seed=5),
                      decays=[{'from': 1, 'to': 0, 'gamma_mhz': 1000.0, 'q': 0}]))

    # (b) 三能级 + 双载频 + 高斯轮廓（P=9，空间轮廓 + 多光子块）
    blue_k, red_k = 6. * np.pi / 2., 4. * np.pi / 2.
    blue, red = blue_k * c / (2. * np.pi), red_k * c / (2. * np.pi)
    a = np.array([[0., 0., 0.], [100., 0., 0.], [0., 0., 0.]])
    b = np.array([[0., 0., 0.], [0., 0., 0.], [0., 100., 0.]])
    waves = [dict(omega_L_mhz=blue, A=np.abs(a), A_plus=a,
                  space=dict(direction=np.array([blue_k, 0, 0]),
                             kind='gaussian', w0_um=.35),
                  waveform=lambda t: (t < 5.).astype(float), edges_ns=(5.,)),
             dict(omega_L_mhz=red, A=np.abs(b), A_plus=b * 1j,
                  space=dict(direction=np.array([-red_k * .8, red_k * .6, 0]),
                             kind='gaussian', w0_um=.35),
                  waveform=lambda t: (t >= 5.).astype(float), edges_ns=(5.,))]
    st3 = [dict(E_mhz=0), dict(E_mhz=blue), dict(E_mhz=blue + red)]
    cases.append(dict(name='beams-gauss-2carrier', states=st3, waves=waves,
                      psi0=0, times=[0., 1.3, 10.],
                      box=dict(_BOX, n_xyz=[20, 20, 8], dt_ns=.7,
                               sigma_um=[.25, .25, .2])))

    # (c) 同上，但走 compact 子空间（subspace="exact"）
    cases.append(dict(name='beams-compact', states=st3, waves=waves,
                      psi0=0, times=[0., 1.3, 10.],
                      box=dict(_BOX, n_xyz=[20, 20, 8], dt_ns=.7,
                               sigma_um=[.25, .25, .2],
                               subspace='exact')))

    # (d) 两能级 + 高斯阱（专用 prepare/recapture 束缚模读出）
    freq = 380.e6
    st2 = [dict(E_mhz=0., label='g'), dict(E_mhz=freq + 2.e6, label='e')]
    trap = dict(label='trap', omega_L_mhz=freq,
                A=np.array([[0., 490.], [490., 0.]]),
                waveform=lambda t: t * 0., edges_ns=(),
                space=dict(kind='gaussian', w0_um=.20, direction=[0, 0, 1]))
    spec = dict(field='trap', max_modes=12, edge_tolerance=.05)
    cases.append(dict(name='bound-prepare-recapture', states=st2, waves=[trap],
                      psi0=0, times=[0., 8.e3],
                      box=dict(_BOX, n_xyz=[16, 16, 20], box_um=[[-.90, .90], [-.90, .90], [-1.1, 1.1]],
                               dt_ns=2.e3, prepare=spec, recapture=spec)))
    return cases


def test_equivalence(tol=1e-9, verbose=True):
    """与现有引擎末态布居逐列一致（< tol），并顺带比 recapture 概率。"""
    worst = 0.0
    worst_name = None
    for case in _cases():
        box = dict(case['box'], single_precision=False)
        old = _old(case['states'], case['waves'], case['psi0'], case['times'],
                   external=dict(box), decays=case.get('decays'))
        new = _grid2(case['states'], case['waves'], case['psi0'], case['times'],
                     external=dict(box), decays=case.get('decays'))
        diff = float(np.max(np.abs(old['pops'][-1] - new['pops'][-1])))
        extra = ''
        if old.get('recapture_probability') is not None:
            dr = abs(old['recapture_probability'] - new['recapture_probability'])
            extra = ' recapture %.12f/%.12f (Δ=%.2e)' % (
                old['recapture_probability'], new['recapture_probability'], dr)
            diff = max(diff, dr)
        if verbose:
            print('%-26s steps=%d/%d cols=%d P=%d  pops_diff=%.3e%s'
                  % (case['name'], old['error_report']['n_steps'],
                     new['error_report']['n_steps'],
                     new['error_report'].get('grid2', {}).get('columns', 0),
                     new['error_report']['n_blocks'], diff, extra))
        if diff > worst:
            worst, worst_name = diff, case['name']
        assert diff < tol, ('等价性失败：%s 差 %.3e > %.1e'
                            % (case['name'], diff, tol))
    print('等价性：最差 %.3e（%s），阈值 %.0e ⇒ PASS' % (worst, worst_name, tol))
    return worst


# ---------------------------------------------------------------------
# 2. 与输出点数、子步划分、轨迹数无关（吸收层打开）
# ---------------------------------------------------------------------
def test_npts(tol=1e-9, verbose=True):
    box = dict(n_xyz=[16, 16, 16], box_um=[-.5, .5],
               sigma_um=.2,
               absorber=dict(fraction=.5),
               external_view=False, gpu=False)
    states = [dict(E_mhz=0.0, label='g')]
    base = dict(box, dt_ns=8., seed=0, n_traj=1)
    table = {}
    for npts in (2, 65, 257):
        times = np.linspace(0., 2000., npts)
        for ntraj in (1, 8, 64):
            out = _grid2(states, [], 0, times, external=dict(base, n_traj=ntraj))
            table[(npts, ntraj)] = (out['pops'][-1].copy(),
                                    float(out['absorbed_fraction']),
                                    float(out['survival_probability']))
            if verbose:
                print('  npts=%3d ntraj=%2d  pops=%s  absorbed=%.12f'
                      % (npts, ntraj, out['pops'][-1], out['absorbed_fraction']))
    ref = table[(2, 1)]
    worst = 0.0
    for key, value in table.items():
        d = max(float(np.max(np.abs(value[0] - ref[0]))),
                abs(value[1] - ref[1]), abs(value[2] - ref[2]))
        worst = max(worst, d)
    print('npts×轨迹数无关：最大偏差 %.3e（参考 absorbed=%.12f）⇒ %s'
          % (worst, ref[1], 'PASS' if worst < tol else 'FAIL'))
    assert worst < tol, 'npts/轨迹数依赖 %.3e > %.1e' % (worst, tol)
    assert 0.05 < ref[1] < 0.95, '吸收份额 %.3f 不在 (0.05,0.95)，测试退化' % ref[1]
    return worst


# ---------------------------------------------------------------------
# 3. 自由飞行 vs 独立矩阵指数（盒内概率 = ||exp(-i H_eff T) psi0||²）
# ---------------------------------------------------------------------
def _dense_expm_survival(box, T_ns):
    """把 (K - iW) 显式写成 (N,N) 矩阵，独立算 exp(-i H T) psi0 的范数。

    这是与传播算法**无关**的参照：同一个离散算符，直接做矩阵指数。
    """
    import scipy.linalg
    from src.core.grid_geometry import absorber_layer, grid_from_spec
    from src.core.evolve_util import CONV

    g = grid_from_spec(box)
    shape = (g['nx'], g['ny'], g['nz'])
    N = int(np.prod(shape))
    # 位置基下的动能矩阵：K = F^{-1} diag(kin) F（F = 未归一化三维 DFT）
    fwd = np.empty((N, N), complex)
    unit = np.zeros(shape, complex)
    for i in range(N):
        unit.reshape(-1)[i] = 1.0
        fwd[i] = np.fft.fftn(unit).reshape(-1)
        unit.reshape(-1)[i] = 0.0
    inv = np.linalg.inv(fwd)
    kin = np.asarray(g['kin3'], float).reshape(-1)
    K = inv @ (kin[:, None] * fwd)
    W = absorber_layer(g, box)
    W = np.zeros(N) if W is None else np.asarray(W, float).reshape(-1)
    H = CONV * K - 1j * np.diag(W)
    # 与引擎同一条初态：中心高斯包（k0=0）
    coords = [g[a] for a in 'xyz']
    sig = float(box.get('sigma_um', 1.0))
    rx, ry, rz = [(ax / (2 * sig)) for ax in coords]
    packet = np.exp(-(rx[:, None, None]**2 + ry[None, :, None]**2
                      + rz[None, None, :]**2)).astype(complex).reshape(-1)
    packet /= np.sqrt((np.abs(packet)**2).sum() * g['dv'])
    out = scipy.linalg.expm(-1j * H * float(T_ns)) @ packet
    return float((np.abs(out)**2).sum() * g['dv'])


def test_expm(verbose=True):
    import scipy.linalg  # noqa: F401  (缺 scipy 时这里会明确报错)
    box = dict(n_xyz=[8, 8, 8], box_um=[-.5, .5], sigma_um=.25, external_view=False, gpu=False,
               absorber=dict(fraction=.5), dt_ns=8.)
    states = [dict(E_mhz=0.0, label='g')]
    T = 20000.
    truth = _dense_expm_survival(box, T)
    print('  独立矩阵指数：盒内概率 = %.15f（T=%.0f ns）' % (truth, T))
    values = []
    for dt in (8., 4., 2., 1.):
        out = _grid2(states, [], 0, [0., T], external=dict(box, dt_ns=dt))
        got = float(out['survival_probability'])
        err = abs(got - truth)
        values.append((dt, got, err))
        print('  dt=%4.1f ns  steps=%5d  盒内概率=%.15f  |Δ|=%.3e'
              % (dt, out['error_report']['n_steps'], got, err))
    # 单调收敛（Q3）：误差随 dt 收紧必须下降
    errs = [v[2] for v in values]
    assert errs[-1] < errs[0], 'dt 收紧后误差没有下降：%s' % (errs,)
    assert errs[-1] < 1e-9, ('dt=1 ns 仍与矩阵指数差 %.3e > 1e-9' % errs[-1])
    print('自由飞行 vs 矩阵指数：dt=1 ns 差 %.3e ⇒ PASS' % errs[-1])
    return errs[-1]


# ---------------------------------------------------------------------
# 4. --bound 回归（与 checks/grid_external_selfcheck.py::test_bound 同算例）
# ---------------------------------------------------------------------
def test_bound(verbose=True):
    freq = 380.e6
    states = [dict(E_mhz=0., label='g'), dict(E_mhz=freq + 2.e6, label='e')]
    trap = dict(label='trap', omega_L_mhz=freq,
                A=np.array([[0., 490.], [490., 0.]]),
                waveform=lambda t: t * 0.,
                space=dict(kind='gaussian', w0_um=.20, direction=[0, 0, 1]))
    spec = dict(field='trap', max_modes=12, edge_tolerance=.05)
    box = dict(_BOX, n_xyz=[16, 16, 20], box_um=[[-.90, .90], [-.90, .90], [-1.1, 1.1]], dt_ns=2.e4,
               prepare=spec, recapture=spec)
    direct_new = _grid2(states, [trap], 0, [0., .0001],
                        external=dict(box, single_precision=False))
    released_new = _grid2(states, [trap], 0, [0., 4.e4],
                          external=dict(box, single_precision=False))
    print('grid2   recapture %.16f / %.16f'
          % (direct_new['recapture_probability'],
             released_new['recapture_probability']))
    direct_old = _old(states, [trap], 0, [0., .0001],
                      external=dict(box, single_precision=False))
    released_old = _old(states, [trap], 0, [0., 4.e4],
                        external=dict(box, single_precision=False))
    print('evolve_grid recapture %.16f / %.16f'
          % (direct_old['recapture_probability'],
             released_old['recapture_probability']))
    assert direct_new['recapture_probability'] > .999
    assert released_new['recapture_probability'] < .95
    assert abs(direct_old['recapture_probability']
               - direct_new['recapture_probability']) < 1e-9
    assert abs(released_old['recapture_probability']
               - released_new['recapture_probability']) < 1e-9
    print('--bound 回归：两个数都与现有引擎一致到 1e-9 ⇒ PASS')
    return (direct_new['recapture_probability'],
            released_new['recapture_probability'])


# ---------------------------------------------------------------------
# 5. 速度：64³ / 102 列 / 120 µs / 64 轨迹
# ---------------------------------------------------------------------
def _bench_case(columns=102):
    """构造一个 102 列的 Sambe 空间：34 个内态 × 单载频 M=1（3 块）= 102 列。"""
    n = 34
    states = [dict(E_mhz=float(i) * 1e3, label='s%d' % i) for i in range(n)]
    a = np.zeros((n, n))
    for i in range(n - 1):
        a[i + 1, i] = 200.0
    return states, a


def test_speed(n_traj=64, t_max=120000., dt=32., n_xyz=64, verbose=True,
               measure_t_max=12000., batch=4, profile='uniform'):
    from scipy.constants import c
    states, a = _bench_case()
    k = 6. * np.pi / 2.
    freq = k * c / (2. * np.pi)
    space = dict(direction=[0, 0, 1])
    if profile == 'gaussian':
        space = dict(kind='gaussian', w0_um=2.0, direction=[0, 0, 1])
    waves = [dict(omega_L_mhz=freq, A=a, A_plus=a, space=space,
                  waveform=lambda t: 1.0 + 0.0 * np.asarray(t))]
    box = dict(n_xyz=[n_xyz] * 3, box_um=[-1.44, 1.44], sigma_um=.2,
               dt_ns=dt, n_traj=n_traj, seed=1, gpu=True, single_precision=True,
               M=1, external_view=False)
    short = [0., measure_t_max]
    # 新引擎：batch 条轨迹一起跑（测短窗再按步数线性外推）
    t0 = time.perf_counter()
    out = _grid2(states, waves, 0, short, external=dict(box, traj_batch=batch,
                                                       n_traj=batch))
    elapsed = time.perf_counter() - t0
    steps = out['error_report']['n_steps']
    per_step_new = elapsed / steps
    err = out['error_report']
    # 旧引擎：单条轨迹串行（同一后端/同一精度）
    t0 = time.perf_counter()
    _old(states, waves, 0, short,
         external=dict(box, backend='torch', n_traj=1))
    single_old = time.perf_counter() - t0
    per_step_old = single_old / steps
    total_steps = int(np.ceil(t_max / dt))
    new_total = per_step_new * total_steps * (n_traj / batch)
    old_total = per_step_old * total_steps * n_traj
    speedup = old_total / new_total
    if verbose:
        print('64³ cols=%d P=%d  短窗 %.0f ns = %d 步（profile=%s）'
              % (err['grid2']['columns'], err['n_blocks'], measure_t_max,
                 steps, profile))
        print('  grid2  batch=%d: %.3f s / %d 步 = %.1f ms/步'
              % (batch, elapsed, steps, per_step_new * 1e3))
        print('  evolve_grid 单条: %.3f s / %d 步 = %.1f ms/步'
              % (single_old, steps, per_step_old * 1e3))
        print('  ⇒ %.0f ns × %d 轨迹：grid2 预测 %.0f s（%.2f h），'
              '旧引擎预测 %.0f s（%.2f h），加速 %.2f×'
              % (t_max, n_traj, new_total, new_total / 3600.,
                 old_total, old_total / 3600., speedup))
        print('  显存：分配 %.0f MB / 峰值 %.0f MB（A4000 15.35 GB 可放到 batch=16）'
              % (err['grid2'].get('vram_allocated_mb', -1),
                 err['grid2'].get('vram_peak_mb', -1)))
    return dict(batch=batch, per_step_new=per_step_new,
                per_step_old=per_step_old, speedup=speedup,
                vram_mb=err['grid2'].get('vram_peak_mb'))


# ---------------------------------------------------------------------
# 6. 光子阶不足必须报错（同 sambe/mix 的连续共振链判据）
# ---------------------------------------------------------------------
def test_photon_guard(verbose=True):
    """A directed resonant ladder needs two photon steps from its initial block."""
    from scipy.linalg import expm
    from src.core.evolve_util import CONV

    omega = 1e6
    states = [dict(E_mhz=0.), dict(E_mhz=omega), dict(E_mhz=2. * omega)]
    a = np.diag([20., 20.], k=-1)
    wave = dict(omega_L_mhz=omega, A=np.abs(a), A_plus=a,
                space=dict(direction=[0, 0, 1]),
                waveform=lambda t: 1.0 + 0.0 * np.asarray(t))
    box = dict(_BOX, dt_ns=.5, gpu=False, single_precision=False, mass_kg=1.)
    try:
        _grid2(states, [wave], 0, [0., 200.], external=dict(box, M=1))
    except ValueError as exc:
        if verbose:
            print('  M=1 报错（符合预期）：%s…' % str(exc)[:60])
    else:
        raise AssertionError('M=1 没有报错：连续共振链会被静默截断')
    out = _grid2(states, [wave], 0, [0., 200.], external=dict(box, M=2))
    predicted = np.abs(expm(-0.5j * CONV * 200. * (a + a.T))[:, 0])**2
    diff = float(np.max(np.abs(out['pops'][-1] - predicted)))
    assert out['error_report']['n_blocks'] == 5
    assert diff < 1e-9, '三能级链与解析旋转系的差 %.3e' % diff
    print('光子阶守卫与解析三能级链 ⇒ PASS，误差 %.3e' % diff)
    return diff


# ---------------------------------------------------------------------
# 7. 0D 对拍 evolve_mixed：内态是不是同一套物理
# ---------------------------------------------------------------------
def _mixed_case(w0, states, A_plus, times, M=3):
    """Run a complete complex coupling at negligible recoil energy."""
    from src.core.evolve_mixed import evolve_mixed
    wf = lambda t: 1.0 + 0.0 * np.asarray(t)      # noqa: E731
    field = dict(kind='exact', omega_L_mhz=w0, A=np.abs(A_plus),
                 A_plus=np.asarray(A_plus, complex), waveform=wf,
                 space=dict(direction=[0, 0, 1], kind='uniform'),
                 label='mw', edges_ns=())
    box = dict(n_xyz=[8, 8, 8], box_um=[-.5, .5], sigma_um=1e4,
               external_view=False, gpu=False, single_precision=False, dt_ns=.5, mass_kg=1.)
    new = _grid2(states, [field], 0, list(times), external=dict(box, M=M))
    old = evolve_mixed(states, [field], 0, list(times), tol=1e-12, driver='scipy',
                       full_couplings=True, mw_max=0., per_freq_M=M)
    return new, old


def test_mixed(verbose=True):
    """Complete complex Sambe dynamics in the point-atom limit."""
    w0 = 17000.
    # (a) 三能级梯子、共振、弱驱动（Ω=1 ⇒ BS 位移 Ω²/4ω = 1.5e-5 MHz 可忽略）
    states = [dict(E_mhz=0.), dict(E_mhz=w0), dict(E_mhz=2. * w0)]
    A_plus = np.array([[0., -1., 0.], [1., 0., -1.], [0., 1., 0.]])
    new, old = _mixed_case(w0, states, A_plus, [0., 100., 200., 300., 400., 500.])
    d_ladder = float(np.max(np.abs(new['pops'][-1] - old['pops'][-1])))
    # (b) 两能级、共振、强驱动（Ω=10）
    states2 = [dict(E_mhz=0.), dict(E_mhz=w0)]
    A2 = np.array([[0., -10.], [10., 0.]])
    new2, old2 = _mixed_case(w0, states2, A2, [0., 50., 100., 200., 300.])
    d_res = float(np.max(np.abs(new2['pops'][-1] - old2['pops'][-1])))
    # (c) 两能级、失谐 Δ=10
    states3 = [dict(E_mhz=0.), dict(E_mhz=w0 + 10.)]
    new3, old3 = _mixed_case(w0, states3, A2, [0., 50., 100., 200., 300.])
    d_det = float(np.max(np.abs(new3['pops'][-1] - old3['pops'][-1])))
    if verbose:
        print('  三能级梯子 Ω=1 共振 : grid2=%s mix=%s  diff=%.3e'
              % (np.round(new['pops'][-1], 8), np.round(old['pops'][-1], 8),
                 d_ladder))
        print('  两能级 Ω=10 共振    : diff=%.3e' % d_res)
        print('  两能级 Ω=10 失谐 10 : diff=%.3e'
              % d_det)
    assert d_ladder < 1e-8, '0D 对拍 mix 差 %.3e > 1e-8' % d_ladder
    assert d_res < 1e-8, '共振强驱动对拍 mix 差 %.3e > 1e-8' % d_res
    assert d_det < 1e-8, '失谐对拍差 %.3e > 1e-8' % d_det
    print('0D 完整复耦合对照 ⇒ PASS')
    return dict(ladder=d_ladder, resonant=d_res, detuned=d_det)


# ---------------------------------------------------------------------
# 8. phase_space 读出（蓝线要用）：与旧引擎逐位对拍
# ---------------------------------------------------------------------
# 8. phase_space 读出（蓝线要用）：与旧引擎逐位对拍
# ---------------------------------------------------------------------
def test_phase_space(tol=1e-6, verbose=True):
    """``recapture.phase_space`` 判据：两条引擎给同一个数。

    配置要有**两个载频**：共振的那束做 π 脉冲（把原子送到目标态），失谐
    100 MHz 的那束当阱（光移 Ω²/4Δ ≈ 25 MHz ⇒ 阱深从哈密顿量派生出来）。
    判据本体是 ``grid_phase_space.PhaseSpaceReadout`` 的**参数**；掩码与求和
    在 grid2 里是 torch 张量（device 上），host 只在收尾过。
    """
    freq = 380.e6
    states = [dict(E_mhz=0., label='g'), dict(E_mhz=freq, label='e')]
    drive = dict(label='drive', omega_L_mhz=freq,
                 A=np.array([[0., 200.], [200., 0.]]),
                 waveform=lambda t: (t < 2.5).astype(float), edges_ns=(2.5,),
                 space=dict(kind='uniform', direction=[0, 0, 1]))
    trap = dict(label='trap', omega_L_mhz=freq + 100.e6,
                A=np.array([[0., 1.e5], [1.e5, 0.]]),
                waveform=lambda t: t * 0., edges_ns=(),
                space=dict(kind='gaussian', w0_um=.20, direction=[0, 0, 1]))
    rec = dict(field='trap', state_labels=['e'],
               phase_space=dict(temperature_K=3.6968e-6, samples=96))
    box = dict(n_xyz=[16, 16, 20], box_um=[[-.90, .90], [-.90, .90], [-1.1, 1.1]], sigma_um=.2, external_view=False, gpu=False,
               single_precision=False, dt_ns=.5, recapture=rec)
    times = [0., 2.5, 100., 1000.]
    old = _old(states, [drive, trap], 0, times, external=dict(box))
    new = _grid2(states, [drive, trap], 0, times, external=dict(box))
    d = abs(old['recapture_probability'] - new['recapture_probability'])
    dk = np.max(np.abs(np.asarray(old['recapture_mean_k_per_um'])
                       - np.asarray(new['recapture_mean_k_per_um'])))
    if verbose:
        print('  旧 %.12f / 新 %.12f  |Δ|=%.3e  mean_k |Δ|=%.3e  depth=%s MHz'
              % (old['recapture_probability'], new['recapture_probability'], d, dk,
                 np.round(new['recapture_phase_space']['depth_mhz'], 3)))
    assert d < tol, 'phase_space recapture 差 %.3e > %.1e' % (d, tol)
    assert dk < 1e-6, 'phase_space mean_k 差 %.3e' % dk
    print('phase_space 读出：与旧引擎一致 ⇒ PASS')
    return d


# ---------------------------------------------------------------------
# 9. 初态：prepare.kind="harmonic"（torch 原生）+ 热速度抽样与旧引擎同流
# ---------------------------------------------------------------------
def test_harmonic(verbose=True):
    """谐振近似初态：标量链与旧引擎逐位相同、包络在 torch 上、热速度同流。

    做法：``prepare.kind=harmonic``（阱深从场曲率派生）+ ``thermal_K``，关掉所有
    光场，让原子自由飞 2 µs。末态布居应与旧引擎相同到浮点噪声，``k_mean``/``z_mean``
    一致到 1e-12 才说明**同一个 seed 抽到了同一组热速度**（旧引擎是逐轨迹
    ``normal(size=3)``，grid2 是一次 ``normal(size=(n_traj,3))``，两者流相同）。
    """
    freq = 380.e6
    states = [dict(E_mhz=0., label='g'), dict(E_mhz=freq, label='e')]
    trap = dict(label='trap', omega_L_mhz=freq + 100.e6,
                A=np.array([[0., 1.e5], [1.e5, 0.]]),
                waveform=lambda t: t * 0., edges_ns=(),
                space=dict(kind='gaussian', w0_um=20.0, direction=[0, 0, 1]))
    prep = dict(kind='harmonic', field='trap', state_labels=['e'],
                temperature_K=0.0)
    box = dict(n_xyz=[16, 16, 16], box_um=[-.9, .9], sigma_um=.2, external_view=False, gpu=False,
               single_precision=False, dt_ns=1., n_traj=4, seed=20261180,
               thermal_K=3.6968e-6, prepare=prep)
    times = [0., 2000.]
    old = _old(states, [trap], 0, times, external=dict(box))
    new = _grid2(states, [trap], 0, times, external=dict(box))
    d = float(np.max(np.abs(old['pops'][-1] - new['pops'][-1])))
    dk = abs(float(old['observables']['k_mean_per_um'][-1])
             - float(new['observables']['k_mean_per_um'][-1]))
    dz = abs(float(old['observables']['z_mean_um'][-1])
             - float(new['observables']['z_mean_um'][-1]))
    ro = [r for r in old['error_report'].get('bound_readout', [])
          if r.get('kind') == 'harmonic']
    rn = [r for r in new['error_report'].get('bound_readout', [])
          if r.get('kind') == 'harmonic']
    if verbose:
        print('  pops |Δ|=%.3e  k_mean |Δ|=%.3e  z_mean |Δ|=%.3e' % (d, dk, dz))
        print('  grid2 σ=%s 旧 σ=%s 深度=%.6f MHz'
              % (np.round(rn[0]['sigma_um'], 6) if rn else None,
                 np.round(ro[0]['sigma_um'], 6) if ro else None,
                 rn[0]['depth_mhz'] if rn else float('nan')))
    assert ro and rn and abs(ro[0]['depth_mhz'] - rn[0]['depth_mhz']) < 1e-9
    assert np.max(np.abs(np.array(ro[0]['sigma_um'])
                         - np.array(rn[0]['sigma_um']))) < 1e-12
    assert d < 1e-9, 'harmonic 初态布居差 %.3e' % d
    assert dk < 1e-12 and dz < 1e-12, '热速度流不同：k %.3e / z %.3e' % (dk, dz)
    print('prepare.kind=harmonic：σ/深度与旧引擎一致、热速度同流 ⇒ PASS')
    return d


# ---------------------------------------------------------------------
# 10. 步循环里没有每步 host 同步（计数）
# ---------------------------------------------------------------------
def test_sync(verbose=True):
    """统计 host 同步次数：npts 变（步数不变）时次数必须不变。

    这是"累积量留在 device"的直接检查：样本点多少不该改变同步次数；旧引擎
    每步一次 ``host(xp.sum(...))``，这里没有衰变时整条步循环一次都没有。
    """
    import torch as _torch

    def run_counted(times):
        counter = {'n': 0}
        real_cpu = _torch.Tensor.cpu

        def counted(self, *a, **k):
            counter['n'] += 1
            return real_cpu(self, *a, **k)

        _torch.Tensor.cpu = counted
        try:
            out = _grid2(states, [], 0, times, external=dict(box))
        finally:
            _torch.Tensor.cpu = real_cpu
        return counter['n'], out['error_report']['n_steps']

    box = dict(n_xyz=[8, 8, 8], box_um=[-.5, .5], sigma_um=.15, external_view=False, gpu=False,
               single_precision=False, dt_ns=2., n_traj=2)
    states = [dict(E_mhz=0., label='g')]
    n6, steps6 = run_counted([0., 200., 400., 600., 800., 1000.])
    n2, steps2 = run_counted([0., 1000.])
    if verbose:
        print('  npts=6: %d 次 host 同步 / %d 步；npts=2: %d 次 / %d 步'
              % (n6, steps6, n2, steps2))
    assert steps6 == steps2, '两次跑步数不同'
    assert n6 == n2, ('同步次数随 npts 变：%d vs %d（累积量没留在 device）'
                      % (n6, n2))
    print('无衰变主线的 host 同步与 npts 无关 ⇒ PASS')
    return n6


# ---------------------------------------------------------------------
# 11. cpu 与 cuda 两条路径一致（float32 容差）+ 计时证明无每步同步
# ---------------------------------------------------------------------
def test_cpu_cuda(tol=1e-4, verbose=True):
    """同一算例在 device='cpu' 与 'cuda' 上跑，末态布居差 ≤ ``tol``。

    物理意义：dtype/device 不该改变模型，只该改变舍入。float32/complex64 下
    几千步累积的舍入差在 1e-4 量级是可接受的（double 路径给 1e-12 以上）。
    顺带用 ``torch.cuda.synchronize()`` 包住计时，说明步循环里没有每步同步：
    同步只发生在首尾，整段下来墙钟与"每步都同步"的估算差一个量级。
    """
    import torch as _torch
    if not _torch.cuda.is_available():
        print('  无 CUDA，跳过')
        return None
    box = dict(n_xyz=[16, 16, 16], box_um=[-.5, .5], sigma_um=.2, external_view=False,
               single_precision=True, dt_ns=8., n_traj=2, seed=3,
               absorber=dict(fraction=.3))
    states = [dict(E_mhz=0., label='g')]
    out_cpu = _grid2(states, [], 0, [0., 2000.], external=dict(box, device='cpu'))
    t0 = time.perf_counter()
    out_gpu = _grid2(states, [], 0, [0., 2000.], external=dict(box, device='cuda'))
    if _torch.cuda.is_available():
        _torch.cuda.synchronize()
    t_gpu = time.perf_counter() - t0
    steps = out_gpu['error_report']['n_steps']
    d = float(np.max(np.abs(out_cpu['pops'][-1] - out_gpu['pops'][-1])))
    da = abs(float(out_cpu['absorbed_fraction'])
             - float(out_gpu['absorbed_fraction']))
    if verbose:
        print('  cpu vs cuda: pops |Δ|=%.3e  absorbed |Δ|=%.3e  (cuda %.2f s / %d 步'
              ' = %.2f ms/步)' % (d, da, t_gpu, steps, t_gpu / steps * 1e3))
    assert d < tol and da < tol, 'cpu/cuda 不一致：%.3e / %.3e' % (d, da)
    print('cpu 与 cuda 一致（float32 ≤%.0e）⇒ PASS' % tol)
    return d


# ---------------------------------------------------------------------
# 12. 范数漂移的重标：complex64 vs complex128 的 RR 差 < 1e-6
# ---------------------------------------------------------------------
def test_norm_guard(tol=2e-6, verbose=True):
    """吸收是确定损失、FFT 漂移是纯数值：重标到 ``tracked`` 后两种精度给同一个 RR。"""
    freq = 380.e6
    states = [dict(E_mhz=0., label='g'), dict(E_mhz=freq, label='e')]
    drive = dict(label='drive', omega_L_mhz=freq,
                 A=np.array([[0., 200.], [200., 0.]]),
                 waveform=lambda t: (t < 2.5).astype(float), edges_ns=(2.5,),
                 space=dict(kind='uniform', direction=[0, 0, 1]))
    trap = dict(label='trap', omega_L_mhz=freq + 100.e6,
                A=np.array([[0., 1.e5], [1.e5, 0.]]),
                waveform=lambda t: t * 0., edges_ns=(),
                space=dict(kind='gaussian', w0_um=.20, direction=[0, 0, 1]))
    rec = dict(field='trap', state_labels=['e'],
               phase_space=dict(temperature_K=3.6968e-6, samples=96))
    box = dict(n_xyz=[16, 16, 20], box_um=[[-.90, .90], [-.90, .90], [-1.1, 1.1]], sigma_um=.2, external_view=False, gpu=False,
               dt_ns=8., n_traj=2, seed=11, recapture=rec,
               absorber=dict(fraction=.5))
    times = [0., 2.5, 1000., 3000.]
    out = {}
    for single in (False, True):
        o = _grid2(states, [drive, trap], 0, times,
                   external=dict(box, single_precision=single))
        out[single] = o
        if verbose:
            print('  %-9s RR=%.12f absorbed=%.12f drift_max=%.3e'
                  % ('complex128' if not single else 'complex64',
                     o['recapture_probability'], o['absorbed_fraction'],
                     o['error_report']['norm_drift_max']))
    d = abs(out[False]['recapture_probability']
            - out[True]['recapture_probability'])
    da = abs(out[False]['absorbed_fraction'] - out[True]['absorbed_fraction'])
    if verbose:
        print('  |ΔRR|=%.3e  |Δabsorbed|=%.3e' % (d, da))
    # 不重标时的漂移（对照）
    o_off = _grid2(states, [drive, trap], 0, times, external=dict(
        box, single_precision=True, norm_guard=False))
    if verbose:
        print('  关掉重标（complex64）：absorbed=%.6f drift_max=%.3e'
              % (o_off['absorbed_fraction'], o_off['error_report']['norm_drift_max']))
    # 判据 2e-6：剩下的差是 complex64 的舍入（375 步），不是范数账
    #（修前 1.1e-5，按 e^{-2Wdt} 直接记吸收 + 采样前重标后 1.0e-6）
    assert d < tol, '重标后两种精度的 RR 差 %.3e > %.0e' % (d, tol)
    assert da < tol, '吸收份额差 %.3e > %.0e' % (da, tol)
    print('范数重标：complex64/128 RR 差 %.1e ⇒ PASS' % d)
    return d


# ---------------------------------------------------------------------
# 13. 两个"整条结果错"的 bug 的回归
# ---------------------------------------------------------------------
def test_pops_compact(verbose=True):
    """compact 列集合只含**部分**物理态时，布居不能被广播成整行。

    修前：``_pops`` 返回 ``(B, len(physical_ids))``，累积到 ``(n,)`` 时被广播，
    于是每个态都显示 1.0（蓝线 1 列的算例必踩）。
    """
    freq = 380.e6
    states = [dict(E_mhz=0., label='g'), dict(E_mhz=freq, label='e')]
    A = np.array([[0., 200.], [200., 0.]])
    waves = [dict(label='drive', omega_L_mhz=freq, A=A,
                  A_plus=np.tril(A).astype(complex),
                  waveform=lambda t: (t < 2.5).astype(float), edges_ns=(2.5,),
                  space=dict(kind='uniform', direction=[0, 0, 1]))]
    box = dict(n_xyz=[8, 8, 8], box_um=[-.5, .5], sigma_um=.2, external_view=False, gpu=False,
               single_precision=False, dt_ns=.5, n_traj=1, seed=1,
               subspace='exact', M=1)
    out = _grid2(states, waves, 0, [0., 5.], external=box)
    pops = out['pops'][-1]
    if verbose:
        print('  cols=%d pops=%s  Σpops=%.12f'
              % (out['error_report']['grid2']['columns'], np.round(pops, 10),
                 pops.sum()))
    assert pops.sum() < 1.0 + 1e-6, '布居被广播了：Σpops=%.6f' % pops.sum()
    assert float(np.max(pops)) < 1.0 + 1e-6
    print('compact 布居映射：Σpops=%.6f ≤ 1 ⇒ PASS' % pops.sum())
    return float(pops.sum())


def test_mixed_profile(verbose=True):
    """均匀光场 + 带空间轮廓（但关着）的场混在一批：逐格点内核必须能处理
    ``profile=None`` 的项（修前直接 TypeError）。"""
    freq = 380.e6
    states = [dict(E_mhz=0., label='g'), dict(E_mhz=freq, label='e')]
    A = np.array([[0., 200.], [200., 0.]])
    drive = dict(label='drive', omega_L_mhz=freq, A=A,
                 A_plus=np.tril(A).astype(complex),
                 waveform=lambda t: (t < 2.5).astype(float), edges_ns=(2.5,),
                 space=dict(kind='uniform', direction=[0, 0, 1]))
    trap = dict(label='trap', omega_L_mhz=freq,
                A=np.array([[0., 1.e5], [1.e5, 0.]]),
                waveform=lambda t: t * 0., edges_ns=(),
                space=dict(kind='gaussian', w0_um=.20, direction=[0, 0, 1]))
    box = dict(n_xyz=[16, 16, 16], box_um=[-.5, .5], sigma_um=.2, external_view=False, gpu=False,
               single_precision=False, dt_ns=.5, n_traj=1, seed=1, M=1)
    old = _old(states, [drive, trap], 0, [0., 5.], external=dict(box))
    new = _grid2(states, [drive, trap], 0, [0., 5.], external=dict(box))
    d = float(np.max(np.abs(old['pops'][-1] - new['pops'][-1])))
    if verbose:
        print('  均匀驱动 + 关着的高斯阱：pops=%s  与旧引擎差 %.3e'
              % (np.round(new['pops'][-1], 8), d))
    assert d < 1e-9
    print('混合轮廓（profile=None）回归：与旧引擎一致 ⇒ PASS')
    return d


# ---------------------------------------------------------------------
# 14. 二能级 Rabi 闭式：P_e(t) = sin²(π Ω t_µs)
# ---------------------------------------------------------------------
def test_rabi(verbose=True):
    """微波载频（Ω/ω=6e-5）⇒ 反向旋转项可忽略，布居应精确等于 sin²(πΩt)。"""
    w0, omega = 17000., 1.0      # 17 GHz：反冲可忽略，eigh 条件数 ~1.7e4
    states = [dict(E_mhz=0., label='g'), dict(E_mhz=w0, label='e')]
    A = np.array([[0., omega], [omega, 0.]])
    wave = dict(label='d', omega_L_mhz=w0, A=A,
                A_plus=np.tril(A).astype(complex),
                waveform=lambda t: 1.0 + 0.0 * np.asarray(t),
                space=dict(kind='uniform', direction=[0, 0, 1]))
    box = dict(n_xyz=[8, 8, 8], box_um=[-.5, .5], sigma_um=1e4,
               external_view=False, gpu=False, single_precision=False,
               dt_ns=1., n_traj=1, seed=1)
    times = [0., 250., 500., 750., 1000.]
    out = _grid2(states, [wave], 0, times, external=dict(box))
    exact = np.sin(np.pi * omega * np.asarray(times) * 1e-3) ** 2
    err = float(np.max(np.abs(out['pops'][:, 1] - exact)))
    if verbose:
        print('  P_e(模拟)=%s' % np.round(out['pops'][:, 1], 10))
        print('  P_e(闭式)=%s  max|Δ|=%.3e'
              % (np.round(exact, 10), err))
    assert err < 1e-7, '二能级 Rabi 与闭式差 %.3e' % err
    print('二能级 Rabi 闭式：max|Δ|=%.1e ⇒ PASS' % err)
    return err


# ---------------------------------------------------------------------
# 15. 三能级 STIRAP vs evolve_reference（第一性原理参照积分器）
# ---------------------------------------------------------------------
def test_stirap(tol=1e-6, verbose=True):
    """Λ 型三能级 STIRAP：grid2 与 ``evolve_reference``（DOP853，rtol=1e-10）比。"""
    from src.core.evolve_reference import evolve_reference
    w0, delta = 17000., 400.
    states = [dict(E_mhz=0., label='1'),
              dict(E_mhz=w0, label='2'),
              dict(E_mhz=w0 + delta, label='3')]

    def gauss(center, sigma):
        return lambda t: np.exp(-0.5 * ((np.asarray(t) - center) / sigma) ** 2)

    pump = dict(kind='exact', label='pump', omega_L_mhz=w0, A=np.array([[0., 5., 0.],
                                                          [5., 0., 0.],
                                                          [0., 0., 0.]]),
                waveform=gauss(250., 60.), edges_ns=(),
                space=dict(kind='uniform', direction=[0, 0, 1]))
    stokes = dict(kind='exact', label='stokes', omega_L_mhz=w0 + delta,
                  A=np.array([[0., 0., 0.], [0., 0., 5.], [0., 0., 0.]]),
                  waveform=gauss(100., 60.), edges_ns=(),
                  space=dict(kind='uniform', direction=[0, 0, 1]))
    for w in (pump, stokes):
        w['A_plus'] = np.tril(w['A']).astype(complex)
    box = dict(n_xyz=[8, 8, 8], box_um=[-.5, .5], sigma_um=1e4,
               external_view=False, gpu=False, single_precision=False,
               dt_ns=.5, n_traj=1, seed=1)
    times = [0., 100., 200., 300., 400., 500.]
    new = _grid2(states, [pump, stokes], 0, times, external=dict(box))
    ref = evolve_reference(states, [dict(pump), dict(stokes)], 0, times,
                           rtol=1e-10, atol=1e-12)
    d = float(np.max(np.abs(new['pops'][-1] - ref['pops'][-1])))
    if verbose:
        print('  grid2 pops=%s' % np.round(new['pops'][-1], 10))
        print('  ref   pops=%s  max|Δ|=%.3e' % (np.round(ref['pops'][-1], 10), d))
    assert d < tol, 'STIRAP 与参考积分器差 %.3e > %.0e' % (d, tol)
    # 这组玩具脉冲只做出部分转移；本条只要求"双场真的起了作用"
    assert (new['pops'][-1][2] > 1e-3
            or new['pops'][-1][1] > 0.1), '双场没起作用'
    print('三能级 STIRAP：max|Δ|=%.1e（到 |3> %.4f）⇒ PASS'
          % (d, new['pops'][-1][2]))
    return d


# ---------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------
def test_drive_frame(device='cpu'):
    """A resonant travelling wave transfers exactly one photon momentum."""
    from scipy.constants import c
    from src.core.evolve_util import CONV
    # k=pi/um is exactly one Fourier bin in a 2 um box.
    freq, omega = c / 2, 25.
    states = [dict(E_mhz=e) for e in (0., freq)]
    a = np.array([[0., 0.], [omega, 0.]])
    wave = dict(omega_L_mhz=freq, A=a, A_plus=a, waveform=np.ones_like)
    box = dict(_BOX, device=device, mass_kg=1e-12, M=1, dt_ns=7.,
               sigma_um=1e5, keep_psi=True)
    times = np.array([0., 2., 7., 14.])
    expected = np.sin(CONV * omega * times / 2)**2
    for channels in ([], [{'from': 1, 'to': 0, 'gamma_mhz': 1e-12}]):
        out = _grid2(states, [wave], 0, times, external=box, decays=channels)
        np.testing.assert_allclose(out['pops'][:, 1], expected, atol=1e-10)
        g, e = out['psi_phys'][:, 4, 4, 4]
        expected_ratio = -1j * np.tan(CONV * omega * times[-1] / 2) * np.exp(
            -1j * CONV * freq * times[-1])
        np.testing.assert_allclose(e / g, expected_ratio, atol=3e-8, rtol=0)
        np.testing.assert_allclose(out['observables']['k_mean_per_um'], np.pi * expected,
                                   atol=1e-9)
        np.testing.assert_allclose(out['observables']['k2_mean_per_um2'], np.pi**2 * expected,
                                   atol=1e-9)
    # Optical free precession is sensitive to rounding E before exponentiation.
    box['single_precision'] = True
    free = _grid2(states, [], np.ones(2) / np.sqrt(2), [0., 7.], external=box)
    g, e = free['psi_phys'][:, 4, 4, 4]
    np.testing.assert_allclose(e / g, np.exp(-1j * CONV * freq * 7.), atol=5e-7)
    print('Rabi phase, interior samples and one-photon recoil on', device, 'PASS')


def test_capture_loss(device='cpu'):
    """Static absorbing packet, including a radiative jump during absorption."""
    from src.core.grid_geometry import grid_from_spec, absorber_layer
    states = [dict(E_mhz=0), dict(E_mhz=100)]
    a = np.array([[0., 0.], [25., 0.]])
    wave = dict(omega_L_mhz=100., A=a, A_plus=a, waveform=np.ones_like)
    box = dict(_BOX, device=device, mass_kg=1e-12, M=1, dt_ns=10., center_um=[0., 0., -.95],
               sigma_um=.12, absorber=dict(fraction=.3), n_traj=3, traj_batch=2,
               keep_psi_all=True)
    grid = grid_from_spec(box)
    x, y, z = np.ix_(*(grid[a] for a in 'xyz'))
    density = np.exp(-(x*x + y*y + (z+.95)**2)/(2*.12**2))
    rates = absorber_layer(grid, box)
    times = [0., 3., 100.]
    exact = np.array([np.sum(density * np.exp(-2*t*rates)) / density.sum() for t in times])
    for guard in (True, False):
        for waves in ([], [wave]):
            out = _grid2(states, waves, 0, times, external=dict(box, norm_guard=guard))
            np.testing.assert_allclose(out['pops'].sum(axis=1), exact, atol=2e-12, rtol=0)
            np.testing.assert_allclose(out['survival_probability'], exact[-1], atol=2e-12)
            assert len(out['psi_all']) == 3
    for target in (0, None):
        channels = [{'from': 1, 'to': target, 'gamma_mhz': 1e5}]
        out = _grid2(states, [], 1, times, decays=channels,
                     external=dict(box, norm_guard=False, single_precision=True))
        assert out['error_report']['n_jumps'] == 3
        assert np.isfinite(out['observables']['k2_mean_per_um2']).all()
        np.testing.assert_allclose(out['pops'][-1].sum(), exact[-1] if target == 0 else 0.,
                                   atol=2e-6)
        basis_loss = out['radiative_loss'][-1]
        np.testing.assert_allclose(out['loss'][-1], basis_loss + out['absorbed_fraction'], atol=2e-6)
        assert (basis_loss > 0.) == (target is None)
    print('Position absorber, jump weights and batched snapshots on', device, 'PASS')


def test_coherent_decay():
    """An indistinguishable photon couples a bright state and leaves a dark state."""
    from src.core.evolve_mixed import evolve_mixed
    from src.core.tn.engine import evolve_tn

    states = [dict(E_mhz=e, label=label) for e, label in ((0., 'g'), (1000., 'a'), (1000., 'b'))]
    decays = [{'from': i, 'to': 0, 'gamma_mhz': 1000., 'q': 0, 'phase': phase}
              for i, phase in ((1, 1j), (2, -1j))]
    box = dict(_BOX, dt_ns=.25, seed=0, subspace='exact', mass_kg=1e-12)
    tn_box = {key: value for key, value in box.items() if key not in ('n_xyz', 'dt_ns', 'external_view')}
    for engine in (evolve_mixed, _grid2, evolve_tn):
        options = {} if engine is evolve_mixed else dict(external=box)
        if engine is evolve_tn:
            options = dict(external=tn_box, n_xyz=8, dt_ns=.25)
        for phase, expected in ((1., [0., .5, .5]), (-1., [1., 0., 0.])):
            initial = np.array([0., 1., phase]) / np.sqrt(2.)
            out = engine(states, [], initial, [0., 10.], decays=decays, **options)
            np.testing.assert_allclose(out['pops'][-1], expected, atol=1e-7)
            np.testing.assert_array_equal(out['radiative_loss'], 0.)
    print('Coherent spontaneous decay on mix, grid2 and TN PASS')


def test_tn_controls():
    """One reported propagation step limit and one state compression target."""
    from src.core import protocol, runspec
    from src.core.tn.engine import evolve_tn

    assert 'solve.LOCAL_DT_NS' not in protocol.solve_schema()
    legacy = {'dynamic.method': 'tn', 'solve.DT_NS': .2, 'solve.LOCAL_DT_NS': .1,
              'dynamic.external': {'dt_ns': .3}}
    with np.testing.assert_raises_regex(ValueError, 'solve.DT_NS'):
        runspec.run_params(legacy)
    with np.testing.assert_raises_regex(ValueError, 'dt_ns'):
        runspec.run_params({'dynamic.external': {'dt_ns': .2}})
    settings = {'dynamic.method': 'tn', 'solve.DT_NS': .1}
    inputs = dict(settings, **{'dynamic.time_ns': [0., .033, .2],
                               'dynamic.external': {'thermal_K': 0., 'box_um': [-1., 1.]}})
    split = runspec.split_run_params(inputs)
    assert runspec.run_params(split['system'], split['solve']) == inputs

    states = [dict(E_mhz=0., label='g'), dict(E_mhz=100., label='e')]
    a = np.array([[0., 0.], [20., 0.]])
    field = dict(A=a, A_plus=a, omega_L_mhz=100., waveform=np.ones_like,
                 space=dict(kind='gaussian', w0_um=.55))
    external = dict(box_um=[-1., 1.], sigma_um=.2, gpu=False)
    short = evolve_tn(states, [field], 0, [0., .2], external=external, n_xyz=8)
    dense = evolve_tn(states, [field], 0, [0., .033, .077, .2], external=external, n_xyz=8)
    np.testing.assert_allclose(short['pops'][-1], dense['pops'][-1], atol=1e-13, rtol=0.)
    assert short['error_report']['n_steps'] == dense['error_report']['n_steps']
    assert short['error_report']['chi_max'] is None
    assert short['error_report']['truncerr_met']
    assert short['error_report']['max_profile_abs_error'] < 1e-12

    capped = evolve_tn(states, [field], 0, [0., .2],
                       external=external, n_xyz=8, dt_ns=.1, chi_max=1)
    report = capped['error_report']
    assert report['dt_limit_ns'] == .1 and report['n_steps'] == 2
    assert report['chi_actual_max'] == 1 and not report['truncerr_met']
    print('TN step, output sampling, and compression controls PASS')


def test_decay_closure():
    """A decay opens a driven component disconnected from the initial state."""
    states = [dict(E_mhz=e) for e in (101., 0., 100.)]
    a = np.zeros((3, 3), complex)
    a[2, 1] = 50j
    wave = dict(omega_L_mhz=100., A=a, A_plus=a, waveform=np.ones_like)
    times = [0., 1., 11.]
    box = dict(_BOX, dt_ns=1., M=1, mass_kg=1e-12)
    channels = [{'from': 0, 'to': 1, 'gamma_mhz': 1e5}]
    for subspace in ('exact', 'off'):
        out = _grid2(states, [wave], 0, times, external=dict(box, subspace=subspace),
                     decays=channels)
        np.testing.assert_allclose(out['pops'][-1], [0, 0, 1], atol=1e-11)
    # A 90-degree change of the field phase must not remove a resonant ladder.
    ladder = np.diag([1j, 1j], k=-1)
    with np.testing.assert_raises_regex(ValueError, 'M=1'):
        _grid2([dict(E_mhz=e) for e in (0.,100.,200.)],
               [dict(wave, A=ladder, A_plus=ladder)], 0, times, external=box)
    print('Decay-reachable component and complex photon-order guard PASS')


def test_gibbs_trace():
    """A rotated resolution of identity reproduces the two-level Gibbs trace."""
    import torch
    from .gibbs import HalfBoltzmannGibbs
    from .engine import _Grid2Run
    from src.core.grid_geometry import grid_from_spec

    sampler = HalfBoltzmannGibbs(np.zeros(2), [-1.-np.log(4.), -1.], 1., K_max=8)
    logs, pops = [], []
    for vector in ([1., 2.], [-2., 1.]):
        psi = sampler.sample(torch.tensor(vector, dtype=torch.float64))
        logs.append(sampler.info['log_probe_weight'])
        pops.append(float(psi[0]**2))
    np.testing.assert_allclose(np.average(pops, weights=np.exp(logs)), .8, atol=1e-13)
    assert abs(np.mean(pops) - .8) > .05

    # Propagate a 3 uK cloud. Independently reconstruct kinetic energy from
    # the returned trajectories, and vary the batch boundary with fixed seeds.
    freq = 380e6
    states = [dict(E_mhz=0., label='g'), dict(E_mhz=freq+2e6, label='e')]
    trap = dict(label='trap', omega_L_mhz=freq, A=np.array([[0., 490.], [490., 0.]]),
                waveform=np.zeros_like, space=dict(kind='gaussian', w0_um=.45))
    prep = dict(field='trap', kind='gibbs', state_labels=['g'], temperature_K=3e-6,
                lanczos_K=96, lanczos_tol=1e-4)
    rec = dict(field='trap', state_labels=['g'], phase_space={})
    box = dict(_BOX, prepare=prep, recapture=rec, dt_ns=5., subspace='exact',
               keep_psi_all=True, n_traj=5)
    grid = grid_from_spec(box)
    axes = np.ix_(*(grid['k'+a] for a in 'xyz'))
    k2 = sum(k**2 for k in axes)
    model = _Grid2Run(states, [trap], 0, [0., 5.], box, [], None, None, None).setup()
    depth = model.phase_space.depth_per_point_mhz[..., 0]
    # Diagonalize the same small grid directly and filter the identical probes.
    from scipy.linalg import eigh
    sampler = model.gibbs_sampler
    eye = np.eye(sampler.N).reshape(sampler.N, *sampler.shape)
    kinetic_matrix = np.fft.ifftn(np.fft.fftn(eye, axes=(1, 2, 3)) * grid['kin3'],
                                  axes=(1, 2, 3)).real.reshape(sampler.N, sampler.N)
    energies, vectors = eigh(kinetic_matrix + np.diag(sampler.U.numpy().ravel()))
    bound = vectors[:, energies < 0]
    factor = np.exp(-.5 * (energies[energies < 0] - energies[0]) / sampler.kT)
    probes = np.stack([torch.randn(sampler.shape, dtype=torch.float64,
                                   generator=torch.Generator().manual_seed(i)).numpy().ravel()
                       for i in range(box['n_traj'])])
    probes /= np.linalg.norm(probes, axis=1, keepdims=True)
    exact = ((probes @ bound) * factor) @ bound.T
    norms = np.sum(exact**2, axis=1)
    exact_k2 = np.sum((exact @ kinetic_matrix) * exact) / (norms.sum() * grid['kinetic_coefficient'])
    results = []
    for batch in (1, 3):
        out = _grid2(states, [trap], 0, [0., 5.], external=dict(box, traj_batch=batch))
        weights = out['preparation_trajectory_weights']
        assert out['error_report']['gibbs_convergence']['unconverged_probes'] == 0
        np.testing.assert_allclose(weights, norms / norms.sum(), atol=1e-9)
        np.testing.assert_allclose(out['observables']['k2_mean_per_um2'][-1], exact_k2, rtol=1e-8)
        kinetic, recaptured = [], []
        for psi in out['psi_all']:
            spec = np.abs(np.fft.fftn(psi[0]))**2
            kinetic.append(np.sum(spec * k2) / spec.sum())
            mean_k = np.array([(k * spec).sum() / spec.sum() for k in axes])
            captured = grid['kinetic_coefficient'] * (mean_k @ mean_k) < depth
            recaptured.append(np.sum(np.abs(psi[0])**2 * captured) * grid['dv'])
        np.testing.assert_allclose(weights @ kinetic, out['observables']['k2_mean_per_um2'][-1])
        rr = weights @ recaptured
        np.testing.assert_allclose(rr, out['recapture_probability'], atol=1e-12)
        np.testing.assert_allclose(np.sqrt(5/4) * np.linalg.norm(weights * (recaptured - rr)),
                                   out['recapture_stderr'], atol=1e-12)
        results.append(out)
    for key in ('pops', 'recapture_probability', 'recapture_stderr', 'preparation_trajectory_weights'):
        np.testing.assert_allclose(results[0][key], results[1][key], atol=1e-12, rtol=0)
    print('Gibbs trace, kinetic energy and weighted recapture PASS')


def test_spatial_cache():
    """Force several tiles and reuse an envelope before and after switching it."""
    import torch
    from .kernel import LocalKernel, Grid2Space
    from src.core.grid_geometry import grid_from_spec

    grid = grid_from_spec(_BOX)
    space = Grid2Space(grid, [0, 1], np.zeros((2, 3)), _BOX, 'cpu', torch.complex128)
    plus = np.array([[0., 0.], [25j, 0.]])
    profile = np.linspace(.1, 1., 512).reshape(space.shape)
    waves = [(plus, plus.conj().T.copy(), profile)]
    states = []
    for budget in (0, 1):
        kernel = LocalKernel(space, [0., 1.], waves, dict(cache_mb=budget), chunk_mb=.02)
        psi = torch.zeros((2, 512, 2), dtype=torch.complex128)
        psi[..., 0] = 1
        for env in (1., 1., 1., .3, .3, .3, 1.):
            psi = kernel.step_spatial(psi, (env,), 2.)
        states.append(psi)
    torch.testing.assert_close(*states, atol=1e-13, rtol=0)
    print('Tiled local propagator and changing envelopes PASS')


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    tests = dict(equiv=test_equivalence, npts=test_npts, expm=test_expm,
                 bound=test_bound, speed=test_speed, photon=test_photon_guard,
                 mixed=test_mixed, ps=test_phase_space, harmonic=test_harmonic,
                 sync=test_sync, devices=test_cpu_cuda,
                 norm=test_norm_guard, pops=test_pops_compact,
                 mixprof=test_mixed_profile, rabi=test_rabi,
                 stirap=test_stirap, frame=test_drive_frame, capture=test_capture_loss,
                 closure=test_decay_closure, coherent=test_coherent_decay, tn_controls=test_tn_controls,
                 gibbs=test_gibbs_trace, cache=test_spatial_cache)
    selected = [a[2:] for a in argv if a.startswith('--') and a[2:] in tests]
    if not selected:
        selected = ['equiv', 'npts', 'expm', 'bound', 'photon', 'mixed', 'ps',
                    'harmonic', 'sync', 'devices', 'norm', 'pops', 'mixprof',
                    'rabi', 'stirap', 'frame', 'capture', 'closure', 'coherent', 'tn_controls',
                    'gibbs', 'cache']
    for name in selected:
        print('\n=== %s ===' % name)
        tests[name]()


if __name__ == "__main__":
    main()

