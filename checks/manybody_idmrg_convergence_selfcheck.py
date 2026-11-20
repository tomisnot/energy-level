# -*- coding: utf-8 -*-
"""iDMRG 收敛判据判据：截断噪声地板下的驻点语义。

三件事必须同时成立：
1. 判据的容差确实随截断误差缩放（χ 越小越松，不是固定阈值）；
2. `stationarity_frac=0` 退回 TeNPy 原判据、结果字段不变（默认之外的显式关闭路径）；
3. 真没收敛的短跑仍然报未收敛（不许把"跑完 sweep 上限"当收敛）。

解析锚：临界横场 Ising 的每 site 能量 = -4/π。
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from checks.checklib import Checker
from src.core.manybody.idmrg import idmrg_ground_state

C = Checker('manybody_idmrg_convergence')
EXACT = -4.0 / np.pi

SPEC = {'cell': [{'site': 0}, {'site': 1}], 'terms': [
    {'kind': 'onsite', 'site': 0, 'op': 'Z', 'coeff': -1.0},
    {'kind': 'onsite', 'site': 1, 'op': 'Z', 'coeff': -1.0},
    {'kind': 'pair', 'i': 0, 'j': 1, 'dx': 0, 'op_i': 'X', 'op_j': 'X', 'coeff': -1.0},
    {'kind': 'pair', 'i': 1, 'j': 0, 'dx': 1, 'op_i': 'X', 'op_j': 'X', 'coeff': -1.0}]}
RUN = dict(chi_max=6, max_sweeps=60, min_sweeps=2, mixer=False, check_every=4,
           environment_sweeps=1)


def _run(**extra):
    return idmrg_ground_state(SPEC, **dict(RUN, **extra))


def main():
    out = _run()
    conv = out['error_report']['convergence'] or {}
    C.group('驻点判据的记录与缩放', [
        ('判据名写入结果', conv.get('criterion') == 'energy_density_stationary'),
        ('记录窗口平均漂移与阈值', conv.get('energy_drift') is not None
         and conv.get('energy_tol') is not None),
        ('截断能量被记录', (conv.get('trunc_energy') or 0.) > 0.),
        ('阈值不低于 stationarity_frac × 截断能量',
         conv.get('energy_tol', 0.) >= 1e-2 * conv.get('trunc_energy', 1.) - 1e-18),
        ('阈值不低于 TeNPy 的 1e-8 × |E|', conv.get('energy_tol', 0.) >= 1e-8 * abs(out['E_per_site'])),
        ('报收敛时最后一个窗口确实驻定',
         (not out['solver_converged'])
         or abs(conv.get('energy_drift', 1.)) < conv.get('energy_tol', 0.)),
    ])

    # 阈值随截断误差缩放：χ 越大截断越小，容差必须更紧（判据不是固定阈值）。
    wider = _run(chi_max=16, max_sweeps=40)['error_report']['convergence'] or {}
    C.group('容差随截断误差缩放', [
        ('χ=6 与 χ=16 都评估了判据', conv.get('energy_tol') is not None
         and wider.get('energy_tol') is not None),
        ('χ=16 的容差更紧', (conv.get('energy_tol') or 0.) > (wider.get('energy_tol') or 1e9)),
        ('χ=16 的截断能量更小', (conv.get('trunc_energy') or 0.)
         > (wider.get('trunc_energy') or 1e9)),
    ])

    # 解析锚：χ=6 的密度误差应明显小于 χ=2。
    E6 = out['E_per_site']
    E2 = _run(chi_max=2)['E_per_site']
    C.group('截断越大能量越差（判据没有掩盖物理）', [
        ('χ=6 的能量更接近 -4/π', abs(E6 - EXACT) < abs(E2 - EXACT)),
        ('χ=6 的误差在 1e-4 量级', abs(E6 - EXACT) < 5e-4),
    ])

    legacy = _run(stationarity_frac=0.)
    C.group('显式关闭退回原判据', [
        ('不写 convergence 记录', legacy['error_report']['convergence'] is None),
        ('能量与开启时的差别低于截断尺度',
         abs(legacy['E_per_site'] - out['E_per_site']) < 1e-7),
        ('开启后不晚于原判据停下', out['sweeps'] <= legacy['sweeps']),
    ])

    short = _run(stationarity_frac=0., max_sweeps=8, check_every=1, environment_sweeps=0)
    C.check('未跑够窗口的短跑仍报未收敛', not short['solver_converged'],
            f"sweeps={short['sweeps']}")

    try:
        _run(stationarity_frac=-1.)
        bad = False
    except ValueError:
        bad = True
    C.check('负数 stationarity_frac 被拒绝', bad)
    return 0 if C.summary() else 1


if __name__ == '__main__':
    sys.exit(main())
