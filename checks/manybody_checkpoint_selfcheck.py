# -*- coding: utf-8 -*-
"""原生态交接：HDF5 checkpoint 的读写、一致性校验与分段等价。"""
import os
import tempfile
import sys
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from checks.checklib import Checker

_TMP = tempfile.mkdtemp(prefix='el-ckpt-')
os.environ['EL_CHECKPOINT_DIR'] = _TMP

C = Checker('manybody_checkpoint')

from src.core import runspec
from src.core.manybody import runspec_mb, eq_engine
from src.core.manybody.backends import ConfigConflict
from src.core.manybody.state import (checkpoint_dir, load_state_checkpoint,
                                     save_state_checkpoint)


def _params(n, **kw):
    atoms = [dict(id=i, pos=[float(i), 0.0, 0.0]) for i in range(n)]
    pairs = [dict(i=i, j=i + 1, V=0.05, J=0.6, A=0.0) for i in range(n - 1)]
    base = {'dynamic.mode': 2,
            'manybody.calib': dict(atoms=atoms, pairs=pairs,
                                   terms=['I1', 'I2']),
            'manybody.chi_max': 32, 'manybody.max_step_ns': 0.05,
            'manybody.psi0': ['sup', [['grgrgg', 0.6], ['rgrgrg', 0.8]]]}
    base.update(kw)
    return base


def _run(params):
    return runspec.evolve_run(runspec_mb.build_run_manybody(None, params))


def main():
    n = 6
    for tag, solver in (('dense', 'tdvp-dense'), ('tenpy', 'tdvp')):
        first = _run(_params(n, **{'manybody.solver': solver, 'dynamic.time_ns': {'end': 0.3},
                                   'manybody.checkpoint_out': tag + '_a.h5'}))
        meta = first['error_report'].get('checkpoint') or {}
        whole = _run(_params(n, **{'manybody.solver': solver,
                                   'dynamic.time_ns': {'end': 0.6, 'samples': 3}}))
        rest = _run(_params(n, **{'manybody.solver': solver, 'dynamic.time_ns': {'end': 0.3},
                                  'manybody.psi0': None,
                                  'manybody.psi0_checkpoint': tag + '_a.h5'}))
        C.group('分段跑 = 一次跑通（%s）' % tag, [
            ('元信息齐全', meta.get('file') == tag + '_a.h5'
             and meta.get('n_atoms') == n and meta.get('backend') in
             ('tenpy', 'tdvp-dense')),
            ('末态布居 <1e-10',
             np.max(np.abs(rest['pops_atom'][-1] - whole['pops_atom'][-1])) < 1e-10),
            ('读回的原生态类型正确',
             load_state_checkpoint(tag + '_a.h5')['backend'] == meta['backend']),
        ])

    # ---- 一致性校验：order / charge / 互斥 / 后端 ----
    state = load_state_checkpoint('dense_a.h5')
    state['order'] = list(reversed(state['order']))
    save_state_checkpoint(state, 'bad_order.h5')
    checks = []
    try:
        runspec_mb.build_run_manybody(None, _params(
            n, **{'manybody.solver': 'tdvp-dense', 'dynamic.time_ns': {'end': 0.1},
                  'manybody.psi0': None,
                  'manybody.psi0_checkpoint': 'bad_order.h5'}))
        checks.append(('order 不匹配被拒', False))
    except ValueError as exc:
        checks.append(('order 不匹配被拒（不重排）', 'order' in str(exc)))
    # v4 B3：配置是持久的，残留 psi0 不该让下一跑直接失败；checkpoint 优先并告警。
    try:
        run_b3 = runspec_mb.build_run_manybody(None, _params(
            n, **{'manybody.solver': 'tdvp-dense', 'dynamic.time_ns': {'end': 0.1},
                  'manybody.psi0': 'grgrgg',
                  'manybody.psi0_checkpoint': 'dense_a.h5'}))
        checks.append(('残留 psi0 不阻塞（checkpoint 优先 + warning）',
                       any('残留的 psi0' in w for w in run_b3.get('warnings', []))))
    except ConfigConflict:
        checks.append(('残留 psi0 不阻塞（checkpoint 优先 + warning）', False))
    try:
        runspec_mb.build_run_manybody(None, _params(
            n, **{'manybody.solver': 'tdvp', 'dynamic.time_ns': {'end': 0.1},
                  'manybody.psi0': None,
                  'manybody.psi0_checkpoint': 'dense_a.h5'}))
        checks.append(('后端不匹配被拒', False))
    except ConfigConflict:
        checks.append(('后端不匹配被拒（不隐式转换）', True))
    try:
        runspec_mb.build_run_manybody(None, _params(
            n, **{'manybody.solver': 'ed', 'dynamic.time_ns': {'end': 0.1},
                  'manybody.psi0': None,
                  'manybody.psi0_checkpoint': 'dense_a.h5'}))
        checks.append(('ed 用 checkpoint 被拒', False))
    except ConfigConflict:
        checks.append(('ed 用 checkpoint 被拒', True))
    C.group('一致性校验', checks)

    # ---- 电荷一致性（带扇区的 tenpy 原生态） ----
    charge_params = _params(n, **{'manybody.want': 'gs',
                                  'manybody.eq_backend': 'dmrg',
                                  'manybody.chi_max': 32,
                                  'manybody.max_sweeps': 12,
                                  'manybody.charge_sector': 2,
                                  'manybody.psi0': None,
                                  'manybody.return_state': False})
    eq = eq_engine.run_equilibrium(
        eq_engine.build_equilibrium(None, charge_params, want='gs'))
    C.check('带电荷基态准备成功（E0=%.6f）' % eq['E0'], np.isfinite(eq['E0']))
    # 直接用 dmrg_cluster 取原生态落盘（RunSpec 的 return_state 不进摘要）
    from src.core.manybody.dmrg import dmrg_cluster
    calib = charge_params['manybody.calib']
    charged = dmrg_cluster(calib, Om=np.zeros(n),
                           delta=np.zeros(n), chi_max=32, truncerr=1e-12,
                           max_sweeps=12, charge_sector=2, return_state=True)
    save_state_checkpoint(charged['state'], 'charged.h5')
    charge_checks = []
    for label, extra in (('缺 charge_sector', {}),
                         ('charge_sector 不符', {'manybody.charge_sector': 3})):
        try:
            runspec_mb.build_run_manybody(None, _params(
                n, **dict({'manybody.solver': 'tdvp', 'dynamic.time_ns': {'end': 0.1},
                           'manybody.psi0': None,
                           'manybody.psi0_checkpoint': 'charged.h5'}, **extra)))
            charge_checks.append((label + ' 被拒', False))
        except (ValueError, ConfigConflict) as exc:
            charge_checks.append((label + ' 被拒（不假设扇区）',
                                  'charge_sector' in str(exc)))
    try:
        runspec_mb.build_run_manybody(None, _params(
            n, **{'manybody.solver': 'tdvp', 'dynamic.time_ns': {'end': 0.1},
                  'manybody.psi0': None, 'manybody.charge_sector': 2,
                  'manybody.psi0_checkpoint': 'charged.h5'}))
        charge_checks.append(('charge 一致时放行', True))
    except Exception as exc:                          # noqa: BLE001
        charge_checks.append(('charge 一致时放行', False))
    C.group('电荷一致性', charge_checks)

    # ---- 文件与路径纪律 ----
    path_checks = []
    try:
        runspec_mb.build_run_manybody(None, _params(
            n, **{'manybody.solver': 'tdvp-dense', 'dynamic.time_ns': {'end': 0.1},
                  'manybody.checkpoint_out': 'dense_a.h5'}))
        path_checks.append(('已存在拒绝覆盖', False))
    except ValueError:
        path_checks.append(('已存在拒绝覆盖', True))
    try:
        runspec_mb.build_run_manybody(None, _params(
            n, **{'manybody.solver': 'tdvp-dense', 'dynamic.time_ns': {'end': 0.1},
                  'manybody.checkpoint_out': '../escape.h5'}))
        path_checks.append(('越界路径被拒', False))
    except ValueError:
        path_checks.append(('越界路径被拒', True))
    Path(checkpoint_dir()).mkdir(parents=True, exist_ok=True)
    Path(checkpoint_dir(), 'not_hdf5.h5').write_text('not an hdf5 file',
                                                    encoding='utf-8')
    try:
        load_state_checkpoint('not_hdf5.h5')
        path_checks.append(('坏文件被拒', False))
    except ValueError:
        path_checks.append(('坏文件被拒', True))
    try:
        load_state_checkpoint('missing.h5')
        path_checks.append(('缺失文件被拒', False))
    except ValueError:
        path_checks.append(('缺失文件被拒', True))
    C.group('文件与路径纪律', path_checks)
    return 0 if C.summary() else 1


if __name__ == '__main__':
    sys.exit(main())