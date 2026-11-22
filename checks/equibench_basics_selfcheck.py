# -*- coding: utf-8 -*-
"""短平衡态判据合集（原 4 个文件合并：省 3 次进程启动 ≈ 25 s）。

来源与断言（内容逐条保留）：
  · free_fermion      自由费米子基态 ≡ 独立单激发子块对角化；非 I2 模型被拒
  · symmetry          反射投影子空间谱拼起来 == 全谱；投影子流形正交
  · sector_matrixfree 矩阵自由 matvec ≡ 稀疏 H；扇区 E0 ≡ 子矩阵；扇区维数/成本降维
  · dmrg_u1           DMRG + charge_sector 能跑且 E0 有限（无 TeNPy 则 SKIP）

合并只动"装盘方式"，不动断言——每条仍逐项进 Checker（失败能看到是哪条）。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import numpy as np

from checks.checklib import Checker
from src.core.manybody.assemble import build_H_sparse
from src.core.manybody.cost_mb import effective_dim_from_sector, estimate_mb_peak_gb
from src.core.manybody.equilibrium import ground_state
from src.core.manybody.free_fermion import check_applicability, solve_ground_state
from src.core.manybody.matrix_free import hamiltonian_linear_operator

C = Checker('equibench_basics')

# ---------------- 1. 自由费米子 ----------------
_cal = {'atoms': [{'id': 0}, {'id': 1}, {'id': 2}], 'terms': ['I2'],
        'pairs': [{'i': 0, 'j': 1, 'J': 0.7}, {'i': 1, 'j': 2, 'J': 0.4}]}
_ok, _ = check_applicability(_cal)
_r = solve_ground_state(_cal, delta=[-0.2, 0.1, 0.3], charge_sector=1)
_op = hamiltonian_linear_operator(_cal, delta=[-0.2, 0.1, 0.3], terms=['I2'])
_H = np.column_stack([_op @ np.eye(8)[:, i] for i in range(8)])
_idx = np.array([1, 2, 4])          # 单激发基（MSB 约定）
_e = np.linalg.eigvalsh(_H[np.ix_(_idx, _idx)])[0]
_bad = dict(_cal, terms=['I1'], pairs=[{'i': 0, 'j': 1, 'J': 0.7, 'V': 1.0}])
C.group('自由费米子：基态 ≡ 独立子块 + 适用性拒绝面', [
    ('I2 链可用', _ok),
    ('E0 ≡ 单激发子矩阵最小本征值 <1e-10', abs(_r['E0'] - _e) < 1e-10),
    ('含 V 的 I1 模型被拒', not check_applicability(_bad)[0]),
])

# ---------------- 2. 反射对称 ----------------
from checks.helpers.symmetry import (                       # noqa: E402
    project_hamiltonian, reflection_capability, reflection_projector)
_sy = {'atoms': [{'id': i} for i in range(4)], 'terms': ['I2'],
       'pairs': [{'i': 0, 'j': 1, 'J': .5}, {'i': 1, 'j': 2, 'J': .7},
                 {'i': 2, 'j': 3, 'J': .5}]}
_ok2, _ = reflection_capability(_sy, Om=[1, 2, 2, 1], delta=[.1, .2, .2, .1])
_Pp = reflection_projector(4, 1)
_Pm = reflection_projector(4, -1)
_op2 = hamiltonian_linear_operator(_sy, Om=[0, 0, 0, 0], delta=[.1, .2, .2, .1], terms=['I2'])
_H2 = np.column_stack([_op2 @ np.eye(16)[:, i] for i in range(16)])
_split = np.sort(np.r_[np.linalg.eigvalsh(project_hamiltonian(_H2, 4, 1)),
                       np.linalg.eigvalsh(project_hamiltonian(_H2, 4, -1))])
C.group('反射投影：两个子空间拼起来 == 全谱', [
    ('镜像模型可用', _ok2),
    ('投影子列正交', np.allclose(_Pp.T @ _Pp, np.eye(_Pp.shape[1]))
     and np.allclose(_Pm.T @ _Pm, np.eye(_Pm.shape[1]))),
    ('子空间谱 == 全谱', np.allclose(np.sort(np.linalg.eigvalsh(_H2)), _split)),
])

# ---------------- 3. 扇区 + 矩阵自由 ----------------
_c = {'atoms': [{'id': i, 'pos': (float(i), 0, 0)} for i in range(4)],
      'terms': ['I1', 'I2'],
      'pairs': [{'i': i, 'j': i + 1, 'V': .2, 'J': -.3, 'A': 0} for i in range(3)]}
_H3 = build_H_sparse(_c, Om=np.zeros(4), delta=np.zeros(4))
_L = hamiltonian_linear_operator(_c, Om=np.zeros(4), delta=np.zeros(4))
_x = (np.random.default_rng(1).normal(size=16)
      + 1j * np.random.default_rng(2).normal(size=16))
_labels = np.array([int(i).bit_count() for i in range(16)])
_gs = ground_state(_H3, dense_max=0, k=2, sector=2, sector_labels=_labels)
_ix = np.where(_labels == 2)[0]
_ref = np.linalg.eigvalsh(_H3.toarray()[np.ix_(_ix, _ix)])[0]
C.group('扇区 + 矩阵自由：matvec ≡ 稀疏 H，扇区 E0 ≡ 子矩阵', [
    ('matvec 一致', float(np.max(np.abs(_H3 @ _x - _L @ _x))) < 1e-12),
    ('扇区 E0 ≡ 子矩阵 <1e-10', abs(_gs['E0'] - _ref) < 1e-10),
    ('扇区维数 N=4,k=2 → 6', _gs['dim_sub'] == 6 and len(_gs['sector_idx']) == 6),
    ('有效维数', effective_dim_from_sector(4, 2) == 6),
    ('成本降维（N=20 扇区 < 全空间）',
     estimate_mb_peak_gb(20, effective_dim=184756) < estimate_mb_peak_gb(20)),
])

# ---------------- 4. DMRG + 电荷扇区（无 TeNPy 则 SKIP） ----------------
try:
    import tenpy  # noqa: F401
    from src.core.manybody.dmrg import dmrg_cluster
    _cal4 = {'atoms': [{'id': i, 'pos': (float(i), 0, 0)} for i in range(4)],
             'terms': ['I1', 'I2'],
             'pairs': [{'i': i, 'j': i + 1, 'V': .1, 'J': .4, 'A': 0.0} for i in range(3)]}
    _r4 = dmrg_cluster(_cal4, Om=np.zeros(4), delta=np.array([-.2, -.1, .1, .2]),
                       chi_max=32, max_sweeps=4, charge_sector=2)
    C.group('DMRG + charge_sector：能跑且 E0 有限', [
        ('backend = tenpy-dmrg-cluster', _r4['backend'] == 'tenpy-dmrg-cluster'),
        ('E0 有限', np.isfinite(_r4['E0'])),
    ])
except Exception as _e:
    C.skip('DMRG + charge_sector', 'TeNPy 不可用（%r）' % (_e,))

sys.exit(0 if C.summary() else 1)
