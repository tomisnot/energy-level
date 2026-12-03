# -*- coding: utf-8 -*-
"""多体接入集成自检（v2）：语义层全链（schema/校验/Gate 往返/build_run 路由/Result/Surface.run/线程拆分）。

用**真实** ElEngine（碰 ARC 标定，首跑建表可能 10–30 s）。守的是"manybody 作为
第 7 引擎家族接入 v2 语义层后，上层零改动即可驱动"这条主线：
  A schema 合并（config_schema/settable_keys 含 manybody.*，solve_schema 不膨胀）
  B engine_params 扫到 manybody 就地 Param（扫描器递归子包）
  C I6 交叉：runspec_mb 实读的 manybody.* 都在 schema（防漂）
  D v2 validate（make_validator）对 calib 真契约：拒非法结构、放行合法
  E Gate choke point 往返 → effective 快照（写经门、记事件）
  F build_run(mode=2) → 多体 RunSpec（携带紧凑 calib，不带 H）
  G evolve_run 唯一分派 → Result 契约 + result_summary/labels/summarize/check
  H estimate/preview/list_levels 走多体分支
  I Surface.run 端到端（run_output_required 契约校验：ok+method 缺一即红）
  J prepare(主线程碰 cache)/execute(工作线程纯数值) 线程拆分（B-1① 铁律）

v1 的 ops.run(use_cache=…) 内容寻址缓存在 v2 不存在（诚实退役，不假绿）；
产物缓存等真实调用方出现再按 ADR 流程加。
"""
import os
import json
import sys
import tempfile
import threading
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import numpy as np                                             # noqa: E402

from checks.checklib import Checker                            # noqa: E402
from src.core import protocol as CP                            # noqa: E402
from src.core import runspec as RS                             # noqa: E402
from src.core.manybody import assemble, compile_sparse, dmrg     # noqa: E402
from remote_compute.execution import prepare_inputs             # noqa: E402

from mecha_v2.engine import ElEngine, make_validator  # noqa: E402
from mecha_v2.bridge import V2Bridge                  # noqa: E402
from mecha.authority import Mode                                 # noqa: E402
from mecha.errors import MechaError                              # noqa: E402
from mecha.gate import Channel                                   # noqa: E402
from mecha.surface import ExecutionContext                       # noqa: E402

C = Checker('manybody_integration')

EL_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
engine = ElEngine(EL_ROOT, own_thread=False)   # cache 建在主线程（判据线程）

MB = {
    'dynamic.mode': 2,
    'dynamic.time_ns': {'end': 50.0, 'samples': 51},
    'manybody.calib': {
        'atoms': [
            {'id': 0, 'pos': [0., 0., 0.], 'Omega_mhz': 2 * np.pi * 2.0},
            {'id': 1, 'pos': [6., 0., 0.], 'Omega_mhz': 2 * np.pi * 2.0},
        ],
        'pairs': [{'i': 0, 'j': 1, 'V': 0.0, 'J': [0.5, 0.25], 'A': 0.0}],
    },
    'manybody.solver': 'auto',
    'manybody.psi0': None,
}

# ---------------- A. schema 合并 ----------------
cs = CP.config_schema()
sk = CP.settable_keys()
C.group('A manybody.* 进 config_schema/settable_keys（solve 不膨胀）', [
    ('config_schema 含 manybody.calib/solver/psi0',
     all(k in cs for k in ('manybody.calib', 'manybody.solver',
                           'manybody.psi0'))),
    ('settable_keys 含 manybody.calib', 'manybody.calib' in sk),
    ('多体配置键属于 config_schema', not any(k.startswith('manybody.') for k in CP.solve_schema())),
    ('manybody.calib 类型 = dict',
     cs['manybody.calib'].get('type') == 'dict'),
])

# ---------------- B. engine_params 扫到 manybody Param ----------------
ep = CP.engine_params()
C.group('B engine_params 扫到 manybody 就地 Param（扫描器递归子包）', [
    ('扫到 _MB_DENSE_MAX/_MB_FULLPOP_MAX/_MB_MAX_DIM',
     all(k in ep for k in ('_MB_DENSE_MAX', '_MB_FULLPOP_MAX', '_MB_MAX_DIM'))),
    ('扫到 MB_GUARD_MHZ/MB_ED_MAX_DIM/MB_N_WINDOW',
     all(k in ep for k in ('MB_GUARD_MHZ', 'MB_ED_MAX_DIM', 'MB_N_WINDOW'))),
    ('home 在 manybody.* 子包',
     all(ep[k]['home'].startswith('manybody.')
         for k in ('_MB_DENSE_MAX', 'MB_GUARD_MHZ'))),
])

# ---------------- C. I6 交叉 ----------------
lit, _dyn = CP.runspec_read_keys()
_declared = set(cs) | set(CP.solve_schema())
mb_lit = [k for k in lit if k.startswith('manybody.')]
C.group('C I6：runspec_mb 实读的 manybody.* 都在 schema（防漂）', [
    ('扫到 manybody.* 实读键 >= 8（含 mb_get 口）', len(mb_lit) >= 8),
    ('无漏声明（manybody.* 实读键都在 config+solve schema）',
     all(k in _declared for k in mb_lit)),
])

# ---------------- D. v2 validate 对 calib 真契约 ----------------
validate = make_validator(engine)


def _bad(v):
    try:
        validate('manybody.calib', v)
        return False
    except MechaError:                                          # noqa: BLE001
        return True


C.group('D v2 validate（make_validator）calib 真契约（拒非法结构）', [
    ('合法 calib 通过（不抛）', _bad(MB['manybody.calib']) is False),
    ('空 atoms 拒', _bad({'atoms': [], 'pairs': []})),
    ('pairs 缺 i/j 拒', _bad({'atoms': [{'id': 0, 'pos': [0, 0, 0]}],
                             'pairs': [{'J': 1.0}]})),
    ('pos 非三元组拒', _bad({'atoms': [{'id': 0, 'pos': [0, 0]}],
                            'pairs': []})),
    ('非 dict 拒', _bad(['x'])),
    ('Omega 非数值拒', _bad({'atoms': [{'id': 0, 'pos': [0, 0, 0],
                                      'Omega_mhz': 'big'}], 'pairs': []})),
])

# ---------------- E. Gate choke point 往返 ----------------
tmp = tempfile.TemporaryDirectory(prefix='mb_int_')
br = V2Bridge._assembled(el_root=EL_ROOT, data_root=tmp.name, data_dir_name='.mecha',
                         mode=Mode.OPEN, engine=engine, cache=engine._cache)
chan = Channel('gui', 'human')
br.write_many(MB, reason='mb integration')
snap = br.effective()
C.group('E Gate 往返 → effective 快照（choke point，写经门记事件）', [
    ('manybody.calib 写后原子数可读回',
     len((snap.get('manybody.calib') or {}).get('atoms') or []) == 2),
    ('dynamic.mode=2 落快照', snap.get('dynamic.mode') == 2),
    ('写入各产生事件（seq 递增）', br.history.last_seq >= len(MB)),
])

# ---------------- F. build_run(mode=2) 路由 ----------------
cache = engine._cache
run = RS.build_run(cache, snap)
C.group('F build_run(mode=2) → 多体 RunSpec', [
    ('nbody=many', run.get('nbody') == 'many'),
    ('method=ed（solver=auto 解析）', run.get('method') == 'ed'),
    ('dim=2^N=4, n_atoms=2', run.get('dim') == 4 and run.get('n_atoms') == 2),
    ('携带紧凑 calib（有 pairs）',
     'calib' in run and len(run['calib'].get('pairs') or []) >= 1),
    ('two_body=False（派生兼容 sweep/gui）', run.get('two_body') is False),
])

# ---------------- G. evolve_run 唯一分派 + 契约 ----------------
res = RS.evolve_run(run)
summ = RS.result_summary(run, res)
labels = RS.result_labels(run, res)
C.group('G evolve_run 唯一分派 → Result 契约 + 摘要', [
    ('Result 含 pops/states/method/backend',
     all(k in res for k in ('pops', 'states', 'method', 'backend'))),
    ('布居归一 <1e-9', float(np.abs(res['pops'].sum(1) - 1).max()) < 1e-9),
    ('result_summary ok', summ.get('ok') is True),
    ('result_labels 数 == pops 列数', len(labels) == res['pops'].shape[1]),
    ('summarize_run 报 nbody=many', RS.summarize_run(run).get('nbody') == 'many'),
    ('check_run 不误报"空演化"',
     not any('空演化' in str(x) for x in RS.check_run(run))),
])

# ---------------- H. estimate/preview/list_levels 分支 ----------------
est = CP.estimate(cache, snap)
prev = CP.preview(cache, snap)
lv = CP.list_levels(cache, snap)
C.group('H estimate/preview/list_levels 走多体分支', [
    ('estimate 报 dim=4 + ed_feasible', est.get('dim') == 4
     and est.get('ed_feasible') is True),
    ('estimate 给 est_sec', 'est_sec' in est),
    ('preview 报耦合对 + max_V', prev.get('n_pairs', 0) >= 1
     and 'max_V_mhz' in prev),
    ('list_levels 报 n_atoms=2 + psi0_hint',
     lv.get('n_atoms') == 2 and 'psi0_hint' in lv),
])

# ---------------- I. Surface.run 端到端（v2 ops 管道） ----------------
r_sync = engine.run(snap, context=ExecutionContext(), channel=chan)
C.group('I Surface.run 端到端（人机同路径；run_output_required 契约）', [
    ('run ok', r_sync.get('ok') is True),
    ('run 走 manybody（method=ed）', r_sync.get('method') == 'ed'),
    ('回执含 EL 声明的必填键（ok/method）',
     all(k in r_sync for k in engine.schema()['run_output_required'])),
])

# ---------------- J. prepare/execute 线程拆分 ----------------
prepared = br.ops.prepare(actor='gui', reason='mb prepare')
err = {}


def _worker():
    try:
        err['r'] = br.ops.execute(prepared, actor='gui', reason='mb execute')
    except Exception as e:                                      # noqa: BLE001
        err['e'] = '%s: %s' % (type(e).__name__, e)


th = threading.Thread(target=_worker)
th.start()
th.join()
C.group('J prepare(主线程碰 cache)/execute(工作线程纯数值) 线程拆分', [
    ('prepare 成功（calibrate 在主线程，产出 run handle）',
     bool(prepared.get('run'))),
    ('execute 在工作线程成功（不碰线程亲和的 ARC cache）%s'
     % ('' if 'e' not in err else ' [%s]' % err['e']), 'e' not in err),
    ('execute 结果 ok + artifact 落盘',
     bool(err.get('r')) and err['r'].get('ok') is True
     and bool(err['r'].get('artifact_id'))),
])


def tool(name, **kwargs):
    result = br.tools.execute(name, kwargs)
    assert not result['is_error'], result
    return result['value']


# The mocked pair matrix makes both J and discarded A genuinely complex. All
# model construction, config saves, queries and eigensolves use product code.
arc_atoms = [dict(g=[1, 0, .5, .5], r=[2, 1, .5, .5], pos=[x, 0, 0], delta_mhz=-.4 * x)
             for x in (0, 2)]
arc_build = dict(source='arc', atoms=arc_atoms, arc=dict(terms=['I1', 'I2']))
br.write_many({'manybody.calib': None, 'manybody.build': arc_build,
               'manybody.want': 'gs', 'manybody.eq_backend': 'ed', 'manybody.charge_sector': 1})
h4 = np.diag([0, 0, 0, 1.2]).astype(complex)
h4[1, 2], h4[2, 1] = .5 + .25j, .5 - .25j
h4[3, 0], h4[0, 3] = .7j, -.7j
fake_basis = [dict(n=i, l=i - 1, j=.5, mj=.5, E_mhz=float(i)) for i in (1, 2)]
with (patch.object(assemble._sp, 'single_atom_basis', return_value=fake_basis),
      patch.object(assemble._sp, '_dipole_sparse'),
      patch.object(assemble._sp, 'find_sublevel', side_effect=lambda basis, n, *q: int(n) - 1),
      patch.object(assemble, 'calibrate_pair', return_value={
          'H4': h4, 'info': {'n_guarded': 7, 'min_gap_mhz': float('inf')}}) as calibrate_pair):
    pending = tool('estimate_run')
    preview = tool('preview_run')
    levels = tool('query_levels')
    ready = tool('estimate_run')
    assert br.read('manybody.calib') is None
    built = tool('build_calib')
    original = br.effective()
    cal = original['manybody.calib']
    changed = {**arc_build, 'atoms': [dict(a, delta_mhz=4.2) for a in arc_atoms]}
    rebuilt = engine.build_calib({'build': changed})['calib']
    assert calibrate_pair.call_count == 1

with Path(tmp.name, 'model.json').open('w', encoding='utf-8') as stream:
    json.dump(cal, stream, allow_nan=False)
file_snap = {**original, 'manybody.calib': None,
             'manybody.build': {'source': 'file', 'file': 'model.json'}}
with patch.dict(os.environ, {'EL_CALIB_DIR': tmp.name}):
    file_preview = tool('preview_run', system=file_snap)
    solved = engine.run(file_snap, context=ExecutionContext(), channel=chan)
replay = br.el_results.cards.read_spec(solved['run_id'])
with patch.object(dmrg, '_require_tenpy') as require_tenpy:
    inline_run = CP.build_run(None, original)
    require_tenpy.assert_not_called()
replay_run = CP.build_run(None, replay)
pair = cal['pairs'][0]
C.group('K 同一模型经过 ARC、配置、文件提交和回放', [
    ('首次预估报告待标定和原子数', pending['model_state'] == 'pending' and pending['n_atoms'] == 2),
    ('查询使用已装配模型和有效维度', preview['dim'] == ready['dim'] == 2 and levels['atoms'][0]['g'] == arc_atoms[0]['g']),
    ('持久化复数和丢项诊断', 'terms' not in cal and pair['J'] == [.5, .25]
     and pair['A'] == 0 and pair['raw_A'] == [0, .7]
     and pair['info']['min_gap_mhz'] is None and preview['n_guarded'] == built['build_receipt']['n_guarded'] == 7),
    ('缓存复用耦合且采用本次驱动', cal['atoms'][1]['delta_mhz'] == -.8
     and rebuilt['atoms'][1]['delta_mhz'] == 4.2 and rebuilt['pairs'] == cal['pairs']),
    ('文件与回放保留有效基、指纹和矩阵', solved['ok'] and replay_run['dim'] == inline_run['dim'] == 2
     and file_preview['fingerprint'] == replay_run['calib_summary']['fingerprint'] == preview['fingerprint']
     and np.array_equal(compile_sparse(replay_run['hamiltonian_plan']).toarray(),
                        compile_sparse(inline_run['hamiltonian_plan']).toarray())),
])

infinite = {**file_snap, 'manybody.eq_backend': 'idmrg', 'manybody.idmrg': {
    'cell': [{}, {}], 'terms': [{'kind': 'onsite', 'site': 0, 'op': 'N', 'coeff': 1.0}]}}
C.check('L iDMRG 使用单胞并忽略有限模型的装配声明',
        CP.preview(None, infinite)['n_unit_cell_sites'] == 2
        and CP.estimate(None, infinite)['dim'] is None
        and CP.build_run(None, prepare_inputs(None, infinite))['n_atoms'] == 2)

br.close()
tmp.cleanup()
sys.exit(0 if C.summary() else 1)
