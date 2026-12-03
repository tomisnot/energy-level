# -*- coding: utf-8 -*-
"""`per_freq_M` 语义契约 + 光子块守门入口可用性（2026-11-25）。

背景（本轮施工）：单体 sambe 的自动选阶新增"连续共振判据"——
检测到 k≥2 阶连续共振/近简并装扮、而 M 不足时抛 `PhotonBlockOrderError`，
文案要求用户**显式设 M≥k**。为此 `evolve_sambe` 新增可选形参 `per_freq_M`，
于是 runspec 的"白名单=签名"自动把单体快照里的 `solve.PER_FREQ_M` 保留下来
（**旧行为：单体签名没有该形参 ⇒ 被丢掉并写"已忽略"警告**）。本检查把这条
语义钉成契约，并证明文案里的入口真的能跑通：

  A 单体 sambe：`_filter_kw` / `_engine_kwargs` / `build_run` 三处都不丢
    `per_freq_M`，且不再出现"已忽略"警告；不设时仍是自动路径。
  B 两体不冲突：`god_kwargs_from_params(pair=True)` 仍剔除该键（走独立形参），
    `evolve_sambe_pair` 签名自带 `per_freq_M`。
  C 入口可用：三能级等间隔梯子（同一载频连续两次共振）M=auto 抛错、文案含
    `per_freq_M=2`；用该入口跑 → 最高态 >0.99；旧的静默 M=1 仍 <1e-6。
  D 反向：无连续共振的二能级共振 π 脉冲不报错（守门不是恒开）。

运行：python -u checks\\morder_contract_selfcheck.py
退出码 0 = 全部通过。
"""
import os
import sys
import inspect

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import numpy as np                                            # noqa: E402

from arc import Rubidium87                                     # noqa: E402
from checks.checklib import Checker                            # noqa: E402
from src.core import runspec as RS                             # noqa: E402
from src.core import static_atom as core                       # noqa: E402
from src.core.atomic_levels import state_key                   # noqa: E402
from src.core.field_build import group_by_freq                 # noqa: E402
from src.core.sambe import (PhotonBlockOrderError,             # noqa: E402
                            _run_sambe, evolve_sambe,
                            evolve_sambe_pair)

C = Checker('morder_contract')
cache = core.ArcCache(Rubidium87())

# ---------------- A. 单体 sambe：per_freq_M 不再被丢掉 ----------------
keep, drop = RS._filter_kw(evolve_sambe, {'per_freq_M': 2})
warnings = []
ek = RS._engine_kwargs({'solve.PER_FREQ_M': 2}, 'sambe', False, False, warnings)
ek_none = RS._engine_kwargs({}, 'sambe', False, False, [])

GROUPS = [dict(n=60, l=0, j=0.5), dict(n=60, l=1, j=1.5)]
_st = RS.build_states(cache, GROUPS, 21.7, 0.0)
BASE = {'groups.list': GROUPS,
        'field.B_gauss': 21.7, 'field.E_vpcm': 0.0,
        'dynamic.mode': 0, 'dynamic.method': 'sambe',
        'dynamic.time_ns': {'end': 100.0, 'samples': 101},
        'dynamic.psi_single': state_key(_st[0]), 'dynamic.decay_index': 1,
        'dynamic.waves_single': []}
run_m = RS.build_run(cache, dict(BASE, **{'solve.PER_FREQ_M': 2}))
run_auto = RS.build_run(cache, dict(BASE))

C.group('A 单体 sambe：solve.PER_FREQ_M 保留并透传（旧行为是丢掉 + "已忽略"）', [
    ('`_filter_kw(evolve_sambe, {per_freq_M:2})` 保留该键、不丢', 
     keep == {'per_freq_M': 2} and not drop),
    ('`_engine_kwargs` 把 solve.PER_FREQ_M 映射成 per_freq_M=2',
     ek.get('per_freq_M') == 2),
    ('`_engine_kwargs` 不再记"已忽略"警告', not warnings),
    ('不设该键时仍是自动路径（engine_kwargs 里没有 per_freq_M）',
     'per_freq_M' not in ek_none),
    ('build_run（单体 sambe）把该键带进 run["engine_kwargs"]',
     run_m['engine_kwargs'].get('per_freq_M') == 2),
    ('build_run 不再写"已忽略"警告',
     not any('已忽略' in str(w) for w in run_m['warnings'])),
    ('run["method"] 仍是 sambe（没被改道）', run_m['method'] == 'sambe'),
])

# ---------------- B. 两体：独立形参，不冲突 ----------------
ekp = RS.god_kwargs_from_params({'solve.PER_FREQ_M': 2}, pair=True)
C.group('B 两体：per_freq_M 仍走独立形参（god_kwargs(pair=True) 剔除）', [
    ('god_kwargs_from_params(pair=True) 剔除 per_freq_M',
     'per_freq_M' not in ekp),
    ('evolve_sambe_pair 签名自带 per_freq_M',
     'per_freq_M' in inspect.signature(evolve_sambe_pair).parameters),
])

# ---------------- C. 守门入口可用（三能级梯子）----------------
OM, RABI = 1000.0, 5e-3
st = [dict(n=1, l=0, j=0.5, kind='mJ', mj=0.0, m=0.0, E_mhz=float(i * OM),
           label=f'|{i}>', index=i, amps=None, F=None, mF=None)
      for i in range(3)]
A = np.zeros((3, 3))
A[0, 1] = A[1, 0] = RABI
A[1, 2] = A[2, 1] = RABI
ones = lambda t: np.ones_like(np.asarray(t, float))            # noqa: E731
fields = [dict(kind='exact', A=A, omega_L_mhz=OM, waveform=ones, label='ladder')]
E = np.array([s['E_mhz'] for s in st], float)
E -= E.min()
t = np.linspace(0.0, 170000.0, 601)
psi0 = np.array([1.0, 0.0, 0.0], complex)

err = None
try:
    evolve_sambe(st, fields, psi0, t, tol=1e-6)
except PhotonBlockOrderError as exc:
    err = str(exc)
mx_old = float(_run_sambe(E, group_by_freq(fields), [1], psi0, t, 1e-6,
                          np.zeros(3), lambda *a: None)[0][:, 2].max())
r2 = evolve_sambe(st, fields, psi0, t, tol=1e-6, per_freq_M=2)
mx2 = float(r2['pops'][:, 2].max())

C.group('C 守门文案里的入口真的能用（三能级等间隔梯子）', [
    ('M=auto 抛 PhotonBlockOrderError（不再静默给 0）', err is not None),
    ('文案含 per_freq_M=2（就是下面用的入口）',
     bool(err) and 'per_freq_M=2' in err),
    ('旧行为（内部直给 M=1）最高态 <1e-6（静默错的样子）', mx_old < 1e-6),
    ('用 per_freq_M=2 跑通且最高态 >0.99（入口可用）', mx2 > 0.99),
    ('返回的 photon_blocks 是 5 块（M=2 ⇒ 2M+1）',
     r2['error_report']['photon_blocks'].get('1000MHz') == 5),
])

# ---------------- D. 反向：无连续共振不报错 ----------------
st2 = [dict(n=60, l=0, j=0.5, kind='mJ', mj=-0.5, m=-0.5, E_mhz=0.0,
            label='g', index=0, amps=None, F=None, mF=None),
       dict(n=60, l=1, j=0.5, kind='mJ', mj=-0.5, m=-0.5, E_mhz=1000.0,
            label='e', index=1, amps=None, F=None, mF=None)]
A2 = np.zeros((2, 2))
A2[0, 1] = A2[1, 0] = 10.0
f2 = [dict(kind='exact', A=A2, omega_L_mhz=1000.0, waveform=ones, label='pi')]
t2 = np.linspace(0.0, 50.0, 51)
try:
    r = evolve_sambe(st2, f2, 0, t2, tol=1e-8)
    ok2, pe = True, float(r['pops'][-1, 1])
except Exception as exc:                                      # noqa: BLE001
    ok2, pe = False, 0.0
    print('  [warn] 二能级 π 脉冲意外报错：%s' % exc)
C.group('D 反向：二能级共振 π 脉冲不触发守门（不是恒开）', [
    ('跑通未报错', ok2),
    ('末态 P_e≈1（结果未被影响）', abs(pe - 1.0) < 2e-3),
])

ok = C.summary()
sys.exit(0 if ok else 1)
