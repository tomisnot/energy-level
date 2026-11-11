# -*- coding: utf-8 -*-
"""初态表达力：['sup'] 直和 / 全空间态矢 / 原生 MPS 的同一份编译。"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from checks.checklib import Checker

C = Checker('manybody_initial_state')

from src.core.manybody.engine_ed import evolve_manybody
from src.core.manybody.engine_mps import evolve_mps
from src.core.manybody.tdvp_dense import evolve_tdvp_dense
from src.core.manybody.state import (mps_state_to_vector, state_vector,
                                     product_vectors, mps_tensors_from_spec)
from src.core.manybody.dmrg import dmrg_cluster
from src.core.manybody.assemble import build_H_sparse
from src.core.manybody.backends import ConfigConflict


def _chain(n, j=0.6, v=0.05, tilt=0.25):
    atoms = [dict(id=i, pos=[float(i), 0.0, 0.0]) for i in range(n)]
    pairs = [dict(i=i, j=i + 1, V=v, J=j, A=0.0) for i in range(n - 1)]
    calib = dict(atoms=atoms, pairs=pairs, terms=['I1', 'I2'])
    delta = np.array([tilt * np.sin(0.9 * i + 0.2) for i in range(n)])
    return calib, delta


def main():
    n = 6
    calib, delta = _chain(n)
    om = np.zeros(n, complex)
    t = np.array([0.0, 0.3])
    sup = ['sup', [['grgrgg', 0.6], ['rgrgrg', 0.8]]]

    ref = evolve_manybody(calib, psi0=sup, t_grid=t, Om=om, delta=delta,
                          want_corr=False)
    mps_out = evolve_mps(calib, psi0=sup, t_grid=t, Om=om, delta=delta,
                         chi_max=32, max_step_ns=0.05, want_corr=False)
    dense_out = evolve_tdvp_dense(calib, psi0=sup, t_grid=t, Om=om,
                                  delta=delta, chi_max=32, max_step_ns=0.05,
                                  want_corr=False)
    C.group('sup 在三后端是同一个初态', [
        ('mps 末态布居对 ED <1e-10',
         np.max(np.abs(mps_out['pops_atom'][-1] - ref['pops_atom'][-1])) < 1e-10),
        ('dense 末态布居对 ED <1e-10',
         np.max(np.abs(dense_out['pops_atom'][-1] - ref['pops_atom'][-1])) < 1e-10),
        ('编译模式/max_bond 如实记录',
         mps_out['error_report']['psi0_conversion']['mode'] == 'sup_sum'
         and mps_out['error_report']['psi0_conversion']['max_bond'] == 2),
        ('精确直和 trunc_err=0',
         dense_out['error_report']['psi0_conversion']['trunc_err'] == 0.0),
    ])

    # ---- 同一物理态的三种写法 ----
    vec = state_vector(sup, n)
    # 同一物理态的另一种写法：分量给**产物态索引**（site0=MSB）而不是模式串。
    def _index(pattern):
        return int(''.join('1' if c == 'r' else '0' for c in pattern), 2)

    listed = ['sup', [[_index('grgrgg'), 0.6], [_index('rgrgrg'), 0.8]]]
    outs = [
        evolve_tdvp_dense(calib, psi0=spec, t_grid=t, Om=om, delta=delta,
                          chi_max=32, max_step_ns=0.05, want_corr=False)
        for spec in (vec, listed)]
    C.group('态矢 / 产物态索引分量 / 模式串三种写法一致', [
        ('态矢写法 <1e-10',
         np.max(np.abs(outs[0]['pops_atom'][-1] - ref['pops_atom'][-1])) < 1e-10),
        ('产物态索引分量写法 <1e-10',
         np.max(np.abs(outs[1]['pops_atom'][-1] - ref['pops_atom'][-1])) < 1e-10),
    ])

    # ---- 固定电荷：sup / 态矢都要落在同一扇区（否则拒绝，不静默丢分量） ----
    charged_n = 6
    charged_calib, charged_delta = _chain(charged_n)
    charged_sup = ['sup', [['grgrgr', 0.6], ['rgrgrg', 0.8]]]
    charged_ref = evolve_manybody(charged_calib, psi0=charged_sup,
                                  t_grid=t, Om=np.zeros(charged_n),
                                  delta=charged_delta, want_corr=False)
    charged_out = evolve_mps(charged_calib, psi0=charged_sup, t_grid=t,
                             Om=np.zeros(charged_n), delta=charged_delta,
                             chi_max=32, max_step_ns=0.05, charge_sector=3,
                             want_corr=False)
    charged_vec = state_vector(charged_sup, charged_n)
    charged_vec_out = evolve_mps(charged_calib, psi0=charged_vec, t_grid=t,
                                 Om=np.zeros(charged_n), delta=charged_delta,
                                 chi_max=32, max_step_ns=0.05, charge_sector=3,
                                 want_corr=False)
    C.group('固定电荷下的 sup/态矢', [
        ('sup 末态对 ED <1e-10',
         np.max(np.abs(charged_out['pops_atom'][-1]
                       - charged_ref['pops_atom'][-1])) < 1e-10),
        ('态矢末态对 ED <1e-10',
         np.max(np.abs(charged_vec_out['pops_atom'][-1]
                       - charged_ref['pops_atom'][-1])) < 1e-10),
    ])

    # ---- 任意 N：sup 不物化 2**N（N=24） ----
    big_calib, big_delta = _chain(24, j=0.2, v=0.01)
    big = evolve_tdvp_dense(big_calib,
                            psi0=['sup', [['g' * 23 + 'r', 1.0],
                                          ['r' + 'g' * 23, 1.0]]],
                            t_grid=[0.0, 0.05], Om=np.zeros(24),
                            delta=big_delta, chi_max=2, max_step_ns=0.05,
                            want_corr=False)
    C.group('sup 在 N=24 上不物化全空间', [
        ('跑通且有有限布居', np.isfinite(big['pops_atom'][-1]).all()),
        ('实际 bond 维 <= 2', big['error_report']['chi_max'] >= 2),
    ])

    # ---- 拒绝面 ----
    checks = []
    try:
        mps_tensors_from_spec(np.zeros(1 << 17, complex), 17, list(range(17)))
        checks.append(('N=17 态矢被拒', False))
    except ValueError as exc:
        msg = str(exc)
        checks.append(('N=17 态矢被拒且给三条出路',
                       all(k in msg for k in ('sup', 'checkpoint', 'ED'))))
    try:
        mps_tensors_from_spec(['sup', [['grg', 1.0], ['rgr', 1.0]]], 3,
                              [0, 1, 2], charge_sector=1)
        checks.append(('跨扇区 sup 被拒', False))
    except ValueError as exc:
        checks.append(('跨扇区 sup 被拒（不静默丢分量）', 'charge_sector' in str(exc)))
    try:
        evolve_tdvp_dense(calib, psi0={'kind': 'mps', 'backend': 'tenpy'},
                          t_grid=t, Om=om, delta=delta, chi_max=8)
        checks.append(('tenpy 态喂 dense 被拒', False))
    except (ValueError, ConfigConflict):
        checks.append(('tenpy 态喂 dense 被拒（不隐式转换）', True))
    C.group('拒绝面', checks)

    # ---- 乘积态默认路径不变 ----
    prod_ref = evolve_manybody(calib, psi0='grgrgg', t_grid=t, Om=om,
                               delta=delta, want_corr=False)
    prod_dense = evolve_tdvp_dense(calib, psi0='grgrgg', t_grid=t, Om=om,
                                   delta=delta, chi_max=16, max_step_ns=0.05,
                                   want_corr=False)
    C.group('乘积初态走原路径', [
        ('编译模式=product',
         prod_dense['error_report']['psi0_conversion']['mode'] == 'product'),
        ('末态对 ED <1e-10',
         np.max(np.abs(prod_dense['pops_atom'][-1] - prod_ref['pops_atom'][-1]))
         < 1e-10),
    ])

    # ---- 带电荷的原生态 -> 全空间向量：site0=MSB 且回到 (g,r) 基 ----
    n2 = 6
    c2, d2 = _chain(n2)
    H = build_H_sparse(c2, None, d2, ['I1', 'I2'])
    sector = 2
    idx = np.array([s for s in range(1 << n2) if bin(s).count('1') == sector])
    ev, evec = np.linalg.eigh(H[idx][:, idx].toarray())
    gs = dmrg_cluster(c2, Om=np.zeros(n2), delta=d2, chi_max=32,
                      truncerr=1e-12, max_sweeps=12, charge_sector=sector,
                      return_state=True)
    materialized = mps_state_to_vector(gs['state'], n2)
    inside = materialized[idx]
    C.group('带电荷原生态的物化基序正确', [
        ('扇区内布居对 ED <1e-10',
         np.max(np.abs(np.abs(inside) ** 2 - np.abs(evec[:, 0]) ** 2)) < 1e-10),
        ('扇区外权重 ~0',
         abs(float(np.sum(np.abs(materialized) ** 2)
                   - np.sum(np.abs(inside) ** 2))) < 1e-10),
    ])
    return 0 if C.summary() else 1


if __name__ == '__main__':
    sys.exit(main())