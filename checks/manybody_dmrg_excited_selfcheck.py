# -*- coding: utf-8 -*-
"""DMRG 低激发态（manybody.n_excited）：升序/非负、乱序/重复告警、拒绝面。"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from checks.checklib import Checker

C = Checker('manybody_dmrg_excited')

try:
    import tenpy  # noqa: F401
except Exception:
    C.skip('DMRG 低激发态', 'TeNPy unavailable')
    sys.exit(0 if C.summary() else 1)

from src.core.manybody.assemble import build_H_sparse
from src.core.manybody.backends import ConfigConflict
from src.core.manybody.dmrg import dmrg_cluster, order_excited
from src.core.manybody import eq_engine
from src.core.manybody.results import describe_result
from src.core import runspec


def _chain(n=8, j=1.0):
    """**非简并**小链：J 交替 + δ 线性倾斜。

    简并谱会让逐级正交化的态在简并子空间里游走，TeNPy 的收敛标志可能为 False
    （能量仍然对）。这里要验的是"能隙算得对"，所以用非简并模型；简并情形的
    标志由 error_report.excited_converged 如实给出，不硬凑。
    """
    atoms = [dict(id=i, pos=[float(i), 0.0, 0.0]) for i in range(n)]
    pairs = [dict(i=i, j=i + 1, V=0.0, J=j - 0.12 * (i % 2), A=0.0)
             for i in range(n - 1)]
    calib = dict(atoms=atoms, pairs=pairs, terms=['I2'])
    delta = np.linspace(-0.55, 0.65, n)
    return calib, delta


def _check_cuda_product():
    try:
        import torch
    except ImportError:
        C.skip('有限 DMRG CUDA', 'PyTorch unavailable')
        return
    if not torch.cuda.is_available():
        C.skip('有限 DMRG CUDA', 'CUDA unavailable')
        return
    from scipy.sparse.linalg import eigsh
    from src.core.manybody.matrix_free import number_sector_basis
    from src.core.manybody.runtime import blas_thread_limit

    calib, delta = _chain(12)
    basis = number_sector_basis(12, 6)
    hamiltonian = build_H_sparse(calib, None, delta, ['I2'], basis_indices=basis)
    expected = np.sort(eigsh(hamiltonian, k=2, which='SA', return_eigenvectors=False))
    params = {'dynamic.mode': 2, 'manybody.calib': calib, 'manybody.delta_mhz': delta.tolist(),
              'manybody.want': 'gs', 'manybody.eq_backend': 'dmrg', 'manybody.charge_sector': 6,
              'manybody.dmrg_diag_method': 'cuda_lanczos', 'manybody.chi_max': 32,
              'manybody.n_excited': 1, 'manybody.max_sweeps': 12}
    run = runspec.build_run(None, params)
    with blas_thread_limit(default=1):
        result = runspec.evolve_run(run)
    report = runspec.result_summary(run, result)['performance']
    C.group('有限 DMRG 的 CUDA 基态和正交激发态', [
        ('实际执行 CUDA 局部更新', report['cuda_local_updates'] > 0),
        ('实模型保持 float64', result['error_report']['tensor_dtype'] == 'float64'),
        ('固定荷低谱与 ED 一致', np.allclose(result['evals'], expected, atol=1e-7, rtol=0)),
    ])


def main():
    # ---- A. 纯函数：排序 / 非负 / 乱序 / 重复态判据 ----
    evals, gaps, bad, degen, dup, warn = order_excited([0.0, 0.5, 0.4])
    C.group('排序与告警是纯函数', [
        ('evals 升序', evals == sorted(evals)),
        ('gaps 非负', all(g >= 0.0 for g in gaps)),
        ('乱序被抓到', bad == [1]),
        ('乱序有告警', any('未按变分顺序' in w for w in warn)),
    ])
    evals, gaps, bad, degen, dup, warn = order_excited(
        [0.0, 1.0, 1.0], overlaps={(1, 2): 1.0})
    C.group('同一态被找到两次才是正交化失效', [
        ('近简并对被记录', degen == [(1, 2)]),
        ('重叠≈1 记为重复', dup == [(1, 2)] and any('重叠' in w for w in warn)),
    ])
    _e, _g, _b, degen, dup, warn = order_excited(
        [0.0, 1.0, 1.0], overlaps={(1, 2): 0.0})
    C.group('物理简并不是重复态（不误报）', [
        ('仍记录近简并', degen == [(1, 2)]),
        ('不报重复/不告警', dup == [] and not warn),
    ])

    # ---- B. N=8 链：evals/gaps 对精确对角化 ----
    n = 8
    calib, delta = _chain()
    H = build_H_sparse(calib, None, delta, ['I2'])
    exact = np.linalg.eigvalsh(H.toarray())
    out = dmrg_cluster(calib, Om=np.zeros(n), delta=delta, chi_max=32,
                       truncerr=1e-12, max_sweeps=20, n_excited=2,
                       return_state=True)
    scale = max(1.0, abs(exact[0]))
    C.group('低激发态对精确对角化', [
        ('evals 相对误差 <1e-6',
         max(abs(out['evals'][k] - exact[k]) for k in range(3)) < 1e-6 * scale),
        ('gaps = evals[k]-E0',
         np.allclose(out['gaps'], np.asarray(out['evals'][1:]) - out['evals'][0],
                     atol=1e-12)),
        ('gaps 升序非负',
         all(g >= 0.0 for g in out['gaps'])
         and list(out['gaps']) == sorted(out['gaps'])),
        ('求解器收敛', all(out['error_report']['excited_converged'])),
        ('无乱序/无重复告警',
         not out['error_report']['excited_out_of_order']
         and not out['error_report']['excited_duplicates']),
    ])

    # ---- C. n_excited=0 与改前逐位一致（不生出新字段） ----
    plain = dmrg_cluster(calib, Om=np.zeros(n), delta=delta, chi_max=32,
                         truncerr=1e-12, max_sweeps=20)
    C.group('n_excited=0 时结果体积不变', [
        ('E0 逐位相同', plain['E0'] == out['E0']),
        ('没有 evals/gaps 字段', 'evals' not in plain and 'gaps' not in plain),
        ('error_report 没有激发态字段',
         'n_excited' not in plain['error_report']),
    ])

    # ---- D. 产品路径：RunSpec -> 结果 -> 摘要 ----
    params = {'dynamic.mode': 2, 'dynamic.time_ns': {'end': 1.0, 'samples': 3},
              'manybody.calib': calib, 'manybody.want': 'gs',
              'manybody.eq_backend': 'dmrg', 'manybody.chi_max': 32,
              'manybody.max_sweeps': 20, 'manybody.n_excited': 2}
    spec = eq_engine.build_equilibrium(None, params, want='gs')
    res = eq_engine.run_equilibrium(spec)
    summ = runspec.result_summary(dict(res, n_atoms=n, want='gs'), res)
    C.group('产品路径摘要', [
        ('spec 带着 n_excited', spec['dmrg']['n_excited'] == 2),
        ('结果有 evals/gaps/gap',
         len(res['evals']) == 3 and len(res['gaps']) == 2
         and abs(res['gap'] - res['gaps'][0]) < 1e-12),
        ('摘要给 gaps 读数', summ.get('gaps') == [round(float(g), 6)
                                                  for g in res['gaps']]),
    ])

    # ---- E. 拒绝面 ----
    rejects = []
    for label, p, want in (
            ('ed 后端', dict(params, **{'manybody.eq_backend': 'ed'}), 'gs'),
            ('auto 后端', dict(params, **{'manybody.eq_backend': 'auto'}), 'gs'),
            ('thermal', dict(params, **{'manybody.want': 'thermal',
                                        'manybody.eq_backend': 'ed'}),
             'thermal')):
        try:
            eq_engine.build_equilibrium(None, p, want=want)
            rejects.append((label, False))
        except ConfigConflict:
            rejects.append((label, True))
    C.group('拒绝面（不静默改路由）', rejects)

    # ---- F. data_schema：gs 的 gaps 不占 ramp 的 tau 轴 ----
    gs_like = describe_result(dict(evals=np.asarray([-1.0, -0.5]),
                                   gaps=np.asarray([0.5]), E0=-1.0))
    ramp_like = describe_result(dict(taus=np.asarray([0.0, 1.0]),
                                     gaps=np.asarray([1.0, 0.5])))
    C.group('gaps 的轴按请求形状声明', [
        ('gs 不声明可绘制的 gaps', 'gaps' not in gs_like['data_schema']['quantities']),
        ('ramp 的 gaps 轴是 tau',
         ramp_like['data_schema']['quantities']['gaps']['axes'] == ['tau']),
    ])
    _check_cuda_product()
    return 0 if C.summary() else 1


if __name__ == '__main__':
    sys.exit(main())
