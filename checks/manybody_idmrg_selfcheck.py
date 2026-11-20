# -*- coding: utf-8 -*-
"""iDMRG 独立判据：临界横场 Ising 的每 site 能量与解析 -4/π。"""
import os
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from checks.checklib import Checker
from src.core.manybody.idmrg import idmrg_ground_state

C = Checker('manybody_idmrg')


def _ising_spec():
    # H = -σx σx - σz，用 2-site 单胞表示均匀链
    return {'cell': [{'site': 0}, {'site': 1}], 'terms': [
        {'kind': 'onsite', 'site': 0, 'op': 'Z', 'coeff': -1.0},
        {'kind': 'onsite', 'site': 1, 'op': 'Z', 'coeff': -1.0},
        {'kind': 'pair', 'i': 0, 'j': 1, 'dx': 0,
         'op_i': 'X', 'op_j': 'X', 'coeff': -1.0},
        {'kind': 'pair', 'i': 1, 'j': 0, 'dx': 1,
         'op_i': 'X', 'op_j': 'X', 'coeff': -1.0},
    ]}


def _check_local_lanczos(dimer):
    from tenpy.algorithms.tebd import RandomUnitaryEvolution

    spec = dict(dimer, terms=dimer['terms'] + [
        dict(kind='pair', i=1, j=0, dx=1, op_i='P', op_j='M', coeff=-.35j),
        dict(kind='pair', i=1, j=0, dx=1, op_i='M', op_j='P', coeff=.35j),
    ])
    options = dict(charge_sector=1, chi_max=24, max_sweeps=1, check_every=1,
                   environment_sweeps=0, mixer=False, initial_environment='finite',
                   return_state=True)
    warm = idmrg_ground_state(spec, **options)['state']
    psi = warm['psi']
    np.random.seed(617)
    RandomUnitaryEvolution(psi, dict(N_steps=12, trunc_params={'chi_max': 24})).run()
    psi.canonical_form()
    reference = idmrg_ground_state(spec, psi0=warm, diag_method='lanczos', **options)
    cpu = idmrg_ground_state(spec, psi0=warm, diag_method='lowest_block', **options)
    C.group('复 MPO 守恒态的 CPU 块收缩', [
        ('热启动进入大局部块', min(psi.chi) > 16),
        ('能量与 TeNPy Lanczos 一致', abs(reference['E_per_site'] - cpu['E_per_site']) < 1e-10),
        ('占据与 TeNPy Lanczos 一致',
         np.allclose(reference['n_atom'], cpu['n_atom'], rtol=0, atol=1e-10)),
    ])
    try:
        import torch
    except ImportError:
        return
    if not torch.cuda.is_available():
        return
    gpu = idmrg_ground_state(spec, psi0=warm, diag_method='cuda_lanczos', **options)
    C.group('复 MPO 守恒态的 CUDA 局部求解', [
        ('热启动实际调用 CUDA', gpu['error_report']['warm_started']
         and gpu['performance']['cuda_local_updates'] > 0),
        ('独立 MPO 能量与 CPU 一致', abs(cpu['E_per_site'] - gpu['E_per_site']) < 1e-10),
        ('占据与 CPU 一致', np.allclose(cpu['n_atom'], gpu['n_atom'], rtol=0, atol=1e-10)),
    ])
    mixed = idmrg_ground_state(spec, psi0=warm, diag_method='cuda_lanczos_mixed', **options)
    perf = mixed['performance']
    with patch('src.core.manybody.idmrg_cuda._accept_mixed_ritz', return_value=False):
        fallback = idmrg_ground_state(spec, psi0=warm, diag_method='cuda_lanczos_mixed', **options)
    C.group('CUDA 混合精度的真残差校验与 CPU 回退', [
        ('大块使用 GPU 且回执计数一致', perf['cuda_local_updates'] > 0
         and perf['cuda_local_updates'] == perf['cuda_mixed_accepted'] + perf['cuda_mixed_fallbacks']),
        ('混合精度能量与参考一致', abs(cpu['E_per_site'] - mixed['E_per_site']) < 1e-8),
        ('混合精度占据与参考一致', np.allclose(cpu['n_atom'], mixed['n_atom'], rtol=0, atol=1e-6)),
        ('拒绝候选后全数回退 CPU', fallback['performance']['cuda_mixed_fallbacks'] > 0
         and fallback['performance']['cuda_mixed_accepted'] == 0
         and abs(cpu['E_per_site'] - fallback['E_per_site']) < 1e-12),
    ])


def main():
    res = idmrg_ground_state(_ising_spec(), chi_max=32, max_sweeps=12)
    exact = -4.0 / np.pi
    C.close('临界 Ising E/site ≡ -4/π', res['E_per_site'], exact,
            rtol=0.0, atol=2e-5)
    C.check('E/cell = 2·E/site',
            abs(res['E_per_cell'] - 2 * res['E_per_site']) < 1e-12)
    C.check('每 cell 占据数形状', np.shape(res['n_atom']) == (2,))
    C.check('有限键维/截断误差可读',
            res['chi'] >= 2 and np.isfinite(res['trunc_err']))
    C.check('无限标记', res['infinite'] is True and res['n_sites'] is None)

    # 结构拒绝：单站点单胞不能跑两站点 iDMRG；负 dx/未知 op 也必须拒绝。
    one = {'cell': [{'site': 0}], 'terms': [
        {'kind': 'onsite', 'site': 0, 'op': 'Z', 'coeff': 1.0}]}
    bad_neg = _ising_spec()
    bad_neg['terms'][2]['dx'] = -1
    bad_op = _ising_spec()
    bad_op['terms'][0]['op'] = 'Q'
    for label, spec in (('单站点单胞', one), ('负 dx', bad_neg),
                        ('未知算符', bad_op)):
        try:
            idmrg_ground_state(spec, chi_max=8, max_sweeps=2)
            ok = False
        except ValueError:
            ok = True
        C.check('%s 被拒绝' % label, ok)

    # B1：P_i M_j 是总激发数守恒项，charge_sector 下必须放行。
    from src.core.manybody.idmrg import infinite_model
    pm_spec = {'cell': [{'site': 0}, {'site': 1}], 'terms': [
        {'kind': 'onsite', 'site': 0, 'op': 'N', 'coeff': 0.2},
        {'kind': 'pair', 'i': 0, 'j': 1, 'dx': 0,
         'op_i': 'P', 'op_j': 'M', 'coeff': 0.5},
        {'kind': 'pair', 'i': 1, 'j': 0, 'dx': 1,
         'op_i': 'P', 'op_j': 'M', 'coeff': 0.5},
    ]}
    try:
        infinite_model(pm_spec, charge_sector=1)
        ok_pm = True
    except ValueError:
        ok_pm = False
    bad_pm = {'cell': pm_spec['cell'], 'terms': [
        {'kind': 'onsite', 'site': 0, 'op': 'P', 'coeff': 1.0}]}
    try:
        infinite_model(bad_pm, charge_sector=1)
        bad_ok = False
    except ValueError:
        bad_ok = True
    C.group('charge_sector 的组合判据（B1）',
            [('P_i M_j 放行', ok_pm), ('单站点 P 仍拒绝', bad_ok)])

    # R1：任意 Pauli（含 X/Y 展开）直接在无限 MPS 上求值。
    field_spec = {'cell': [{'site': 0}, {'site': 1}], 'terms': [
        {'kind': 'onsite', 'site': 0, 'op': 'Z', 'coeff': -1.0},
        {'kind': 'onsite', 'site': 1, 'op': 'Z', 'coeff': -1.0},
    ]}
    p_specs = [{'label': 'z0', 'terms': [[0, 'z']]},
               {'label': 'x0', 'terms': [[0, 'x']]},
               {'label': 'chiral', 'terms': [[0, 'x'], [1, 'y']]}]
    pr = idmrg_ground_state(field_spec, chi_max=8, max_sweeps=4,
                            pauli_strings=p_specs)
    C.group('任意 Pauli（含 X/Y，R1）',
            [('标签/形状', pr.get('pauli_string_labels') == ['z0', 'x0', 'chiral']
              and np.shape(pr.get('pauli_strings')) == (3,)),
             ('极化态 Z≈1', abs(pr['pauli_strings'][0] - 1.0) < 1e-6),
             ('极化态 X≈0', abs(pr['pauli_strings'][1]) < 1e-6),
             ('极化态手性项≈0', abs(pr['pauli_strings'][2]) < 1e-6)])

    # 经 build/run 产品路径：字段和 data_schema 必须出现。
    from src.core.manybody.eq_engine import build_equilibrium, run_equilibrium
    p = {'manybody.idmrg': _ising_spec(), 'manybody.eq_backend': 'idmrg',
         'manybody.chi_max': 16, 'manybody.max_sweeps': 4,
         'manybody.pauli_strings': p_specs}
    run = build_equilibrium(None, p, want='gs')
    out = run_equilibrium(run)
    C.check('产品路径返回 E_per_site/E_per_cell',
            'E_per_site' in out and 'E_per_cell' in out)
    C.check('产品路径 data_schema 含 E_per_site',
            'E_per_site' in out['data_schema']['quantities'])
    C.check('产品路径返回 Pauli（R1）',
            np.shape(out.get('pauli_strings')) == (3,)
            and out.get('pauli_string_labels') == ['z0', 'x0', 'chiral'])

    # Independent complex dimer: both finite charge-block solvers and native
    # environment initializers must give the same bulk energy and occupations.
    z = .3 + .4j
    dimer = {'cell': [{'site': 'left'}, {'site': 'right'}], 'terms': [
        dict(kind='pair', i=0, j=1, dx=0, op_i='P', op_j='M', coeff=z),
        dict(kind='pair', i=0, j=1, dx=0, op_i='M', op_j='P', coeff=z.conjugate()),
    ]}
    settings = dict(charge_sector=1, chi_max=8, max_sweeps=7, check_every=4,
                    environment_sweeps=1, mixer=False, verify_energy=True, cut=1)
    slow = idmrg_ground_state(dimer, mpo_method='tenpy', diag_method='ED_block',
                              initial_environment='iterative', **settings)
    fast = idmrg_ground_state(dimer, **settings)
    C.group('精确优化与复数二聚体解析解一致', [
        ('守恒子块最低本征对', abs(fast['E_per_site'] + abs(z)/2) < 1e-10
         and abs(fast['E_per_site'] - slow['E_per_site']) < 1e-10),
        ('保留局域占据和切口谱', np.allclose(fast['n_atom'], [.5, .5], atol=1e-10)
         and np.allclose(np.sort(fast['schmidt']['weights']),
                         np.sort(slow['schmidt']['weights']), atol=1e-10)),
        ('末批不越过 7 sweep 预算', fast['sweeps'] <= 7 and slow['sweeps'] <= 7),
        ('走到默认优化与独立能量回执',
         fast['performance']['mpo_method'] == 'exact_sparse'
         and fast['performance']['initial_environment'] == 'transfer'
         and fast['performance']['diag_method'] == 'lowest_block'
         and fast['error_report']['energy_estimator'] == 'mpo_expectation'),
    ])
    _check_local_lanczos(dimer)

    from src.core import protocol
    spec = {'cell': [{'site': 'a'}, {'site': 'b'}], 'terms': [
        {'kind': 'onsite', 'site': 0, 'op': 'N', 'coeff': -1.},
        {'kind': 'onsite', 'site': 1, 'op': 'N', 'coeff': 1.},
    ]}
    params = {'dynamic.mode': 2, 'manybody.want': 'gs', 'manybody.eq_backend': 'idmrg',
              'manybody.idmrg': dict(spec, cut=0, mixer=False), 'manybody.charge_sector': 1,
              'manybody.psi0': 'rg', 'manybody.chi_max': 4, 'manybody.max_sweeps': 2}
    with TemporaryDirectory() as folder, patch.dict(os.environ, {'EL_CHECKPOINT_DIR': folder}):
        run = protocol.build_run(None, dict(params, **{'manybody.checkpoint_out': 'initial.h5'}))
        first = protocol.evolve_run(run)
        rerun = dict(params, **{'manybody.psi0': None, 'manybody.psi0_checkpoint': 'initial.h5',
                               'manybody.idmrg': dict(params['manybody.idmrg'], resume=True),
                               'manybody.return_state': True})
        restored = protocol.evolve_run(protocol.build_run(None, rerun))
        C.group('RunSpec 无限态落盘与恢复', [
            ('文件拒绝混作有限 MPS', first['error_report']['checkpoint']['kind'] == 'infinite_mps'),
            ('同 H 恢复，E/cell=-1', restored['error_report']['warm_started']
             and abs(restored['E_per_cell']+1.) < 1e-10),
            ('有限维摘要不套用于无限态', protocol.result_summary(run, restored)['dim'] is None),
        ])
        try:
            idmrg_ground_state(dict(spec, cell=spec['cell'][::-1]), charge_sector=1,
                               psi0=restored['state'], chi_max=4, max_sweeps=2)
        except ValueError as exc:
            C.check('不同单胞站点顺序拒绝热启动', '不匹配' in str(exc))
        else:
            C.check('不同单胞站点顺序拒绝热启动', False)
        path_params = dict(params, **{'manybody.idmrg': dict(params['manybody.idmrg'],
            path=dict(phis=[0., 1.], reverse=False, checkpoint_prefix='path'))})
        path_run = protocol.build_run(None, path_params)
        path_result = protocol.evolve_run(path_run)
        path_summary = protocol.result_summary(path_run, path_result)
        C.group('RunSpec 泵浦路径和紧凑摘要', [
            ('恒定模型零输运', abs(path_summary['pump']['delta_Q']['forward_total']) < 1e-12),
            ('每点荷分布可读', all(r['schmidt']['side'] == 'left'
                                 for r in path_result['pump']['forward'])),
            ('数值结果无原生对象', all('state' not in r and 'psi' not in r
                                     for r in path_result['pump']['forward'])),
            ('回执列出最后一个已提交步',
             path_summary['pump']['checkpoint']['latest'] == 'path_000001.h5'),
        ])
    return 0 if C.summary() else 1


if __name__ == '__main__':
    sys.exit(main())
