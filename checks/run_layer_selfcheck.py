# -*- coding: utf-8 -*-
"""运行层统一契约判据：kind / model / payload / basis / data_schema。

守什么（docs/运行统一-数据结构调查与提案-2026-11-21.md）：

A. **一个判别子**：run_kind 由快照唯一产出；nbody 是它的派生；旧 RunSpec（无 kind）可推断。
B. **一个模型槽**：四种 kind 都有 model；同一模型换初态/换时长 → 指纹不变；
   加一条波/改几何 → 指纹变；model 的四个操作（validate/fingerprint/summary/receipt）都在。
C. **同一份结果语义**：single=level、pair=configuration、many-time=configuration、
   many-eq=site；data_schema 对单/两体也生成（pops+loss 都在）。
D. **不再有并集占位**：多体 RunSpec 不带 fields/decays/n_waves/vdd_matrix/pair/field_loss。
E. **卡片吃到模型摘要**：input_view 有 kind + model_summary（多体与单/两体同一形状）。
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from checks.checklib import Checker                        # noqa: E402
from src.core import protocol as P                          # noqa: E402
from src.core import runspec as RS                          # noqa: E402
from src.core import run_model as RM                        # noqa: E402
from src.core import result_schema as RSCH                  # noqa: E402
from src.core.atomic_levels import make_levels, state_key   # noqa: E402
from mecha_v2.card_projection import input_view             # noqa: E402
from mecha_v2 import visualization as V                     # noqa: E402

C = Checker('run_layer')

# ---------------- A. 判别子 ----------------
C.group('A 一个判别子（run_kind）+ nbody 派生 + 旧数据可推断', [
    ('mode=0 → single', RM.run_kind({'dynamic.mode': 0}) == 'single'),
    ('mode=1 → pair', RM.run_kind({'dynamic.mode': 1}) == 'pair'),
    ('mode=2 无 want → many-time', RM.run_kind({'dynamic.mode': 2}) == 'many-time'),
    ('mode=2 want=gs → many-eq',
     RM.run_kind({'dynamic.mode': 2, 'manybody.want': 'gs'}) == 'many-eq'),
    ('nbody_of 映射', [RM.nbody_of(k) for k in RM.RUN_KINDS]
     == ['single', 'pair', 'many', 'many']),
    ('旧 RunSpec（无 kind）推断：nbody/two_body/equilibrium',
     RM.kind_of_run({'nbody': 'many'}) == 'many-time'
     and RM.kind_of_run({'two_body': True}) == 'pair'
     and RM.kind_of_run({'equilibrium': True}) == 'many-eq'
     and RM.kind_of_run({'two_body': False}) == 'single'),
])

# ---------------- 共用夹具 ----------------
cache = P.make_cache()
GROUPS = [dict(n=60, l=0, j=0.5, ms=[0.5]), dict(n=60, l=1, j=1.5, ms=[-0.5])]
STATES = make_levels(cache, [dict(kind='mJ', n=g['n'], l=g['l'], j=g['j'], m=g['ms'][0])
                             for g in GROUPS])
NU = STATES[1]['E_mhz'] - STATES[0]['E_mhz']
WAVE = {'name': 'mw', 'freq_mhz': NU, 'intensity_mwcm2': 1.0, 'pol': 'σ-',
        'offset_ns': 0.0, 'env': ('gauss', 50.0, 15.0, 1.0),
        'drive': None, 'elliptical': None}
BASE = {'groups.list': GROUPS, 'field.B_gauss': 21.7, 'field.E_vpcm': 0.0,
        'dynamic.method': 'mixed', 'dynamic.time_ns': {'end': 100.0, 'samples': 51},
        'dynamic.decay_index': 1, 'dynamic.psi_single': state_key(STATES[0]),
        'dynamic.psi_A': state_key(STATES[1]), 'dynamic.psi_B': state_key(STATES[0]),
        'dynamic.pair.R_um': 6.0, 'dynamic.pair.theta_deg': 30.0,
        'dynamic.pair.phi_deg': 0.0}
P_SINGLE = dict(BASE, **{'dynamic.mode': 0, 'dynamic.waves_single': [WAVE]})
P_PAIR = dict(BASE, **{'dynamic.mode': 1, 'dynamic.waves_A': [dict(WAVE)],
                       'dynamic.waves_B': []})
CAL = {'atoms': [{'id': 0, 'pos': [0, 0, 0], 'Omega_mhz': 1.0, 'delta_mhz': 0.0, 'gamma_mhz': 0.0},
                 {'id': 1, 'pos': [5, 0, 0], 'Omega_mhz': 1.0, 'delta_mhz': 0.0, 'gamma_mhz': 0.0}],
       'pairs': [{'i': 0, 'j': 1, 'V': 2.0, 'J': 0.5, 'A': 0.0}]}
P_MANY = {'dynamic.mode': 2, 'manybody.calib': CAL, 'manybody.solver': 'ed',
          'dynamic.time_ns': {'end': 10.0, 'samples': 11}, 'manybody.psi0': 'gg'}
P_EQ = dict(P_MANY, **{'manybody.want': 'gs', 'manybody.eq_backend': 'ed'})

RUNS = {
    'single': RS.build_run(cache, P_SINGLE),
    'pair': RS.build_run(cache, P_PAIR),
    'many-time': RS.build_run(None, P_MANY),
    'many-eq': RS.build_run(None, P_EQ),
}

# ---------------- B. 模型槽 ----------------
fp_single = RM.model_fingerprint(RUNS['single']['model'])
fp_pair = RM.model_fingerprint(RUNS['pair']['model'])
p_same = dict(P_SINGLE, **{'dynamic.time_ns': {'end': 250.0, 'samples': 101}})
run_same = RS.build_run(cache, p_same)
p_wave = dict(P_SINGLE, **{'dynamic.waves_single': [dict(WAVE, intensity_mwcm2=2.0)]})
run_wave = RS.build_run(cache, p_wave)
p_geo = dict(P_PAIR, **{'dynamic.pair.R_um': 8.0})
run_geo = RS.build_run(cache, p_geo)

C.group('B 模型槽（calib 的泛化）：四种 kind 都有 model，指纹只认模型', [
    ('四种 kind 都有 model', all(isinstance(RUNS[k].get('model'), dict) for k in RUNS)),
    ('model.kind 与 run.kind 一致',
     all(RM.kind_of_model(RUNS[k]['model']) == k for k in RUNS)),
    ('四个身份操作都可调用（四种 kind）',
     all(callable(getattr(RM, f))
         and isinstance(getattr(RM, f)(RUNS[k]['model']), (dict, str))
         for f in ('validate_model', 'model_fingerprint', 'model_summary',
                   'model_receipt') for k in RUNS)),
    ('换初态/换时长 → 指纹不变（模型 ≠ 载荷）',
     RM.model_fingerprint(run_same['model']) == fp_single),
    ('加/改一条波 → 指纹变', RM.model_fingerprint(run_wave['model']) != fp_single),
    ('改两体几何 R → 指纹变', RM.model_fingerprint(run_geo['model']) != fp_pair),
    ('两体模型带 geometry、单体不带',
     RUNS['pair']['model'].get('geometry') and 'geometry' not in RUNS['single']['model']),
    ('payload 各装各的：many-eq 有 want、含时有 time_ns',
     'want' in RUNS['many-eq']['payload']
     and 'time_ns' in RUNS['many-time']['payload']
     and 'want' not in RUNS['many-time']['payload']),
])

# ---------------- C. 结果语义 ----------------
RES = {k: RS.evolve_run(RUNS[k], cache=(cache if k in ('single', 'pair') else None))
       for k in RUNS}
C.group('C 结果层：run_kind + basis.semantics + data_schema（单/两体也有）', [
    ('结果都带 run_kind 且与 run 一致', all(RES[k].get('run_kind') == k for k in RES)),
    ('single → level', RES['single']['basis']['semantics'] == 'level'),
    ('pair → configuration', RES['pair']['basis']['semantics'] == 'configuration'),
    ('many-time → configuration（ED 构型）',
     RES['many-time']['basis']['semantics'] == 'configuration'),
    ('many-eq → site（列是原子）', RES['many-eq']['basis']['semantics'] == 'site'),
    ('多体 basis 的引擎字段没被覆盖（bit_order/dim 仍在）',
     RES['many-time']['basis'].get('bit_order') == 'site0-msb'
     and int(RES['many-time']['basis'].get('dim')) == 4),
    ('单/两体 data_schema 有 pops + loss',
     {'pops'} <= set(RES['single']['data_schema']['quantities'])
     and {'pops', 'loss_A'} <= set(RES['pair']['data_schema']['quantities'])),
    ('schema 的轴声明含 time + 本形态的列语义',
     'time' in RES['single']['data_schema']['axes']
     and 'level' in RES['single']['data_schema']['axes']
     and 'configuration' in RES['pair']['data_schema']['axes']),
    ('result_summary 走 schema（top 来自 summarize_result，不再是平均值兜底）',
     RS.result_summary(RUNS['single'], RES['single'], top_n=2).get('summary', {})
     .get('pops', {}).get('mode') == 'top'),
])

# ---------------- D. 不再有并集占位 ----------------
STUBS = ('fields', 'decays', 'n_waves', 'vdd_matrix', 'pair', 'field_loss')
C.group('D 多体 RunSpec 不再给别的形态占位（缺键好过假值）', [
    ('多体 RunSpec 无占位键', not (set(STUBS) & set(RUNS['many-time']))),
    ('单/两体仍带自己的键（fields/waves/vdd）',
     'fields' in RUNS['single'] and 'fields_A' in RUNS['pair']
     and 'vdd_matrix' in RUNS['pair']),
    ('缺键的通用路径不 KeyError（summarize/check 都跑过）',
     RS.summarize_run(RUNS['many-time']).get('kind') == 'many-time'
     and isinstance(RS.check_run(RUNS['many-eq']), list)),
])

# ---------------- E. 卡片吃到模型摘要 ----------------
VIEWS = {'single': input_view(RUNS['single'], P_SINGLE),
         'pair': input_view(RUNS['pair'], P_PAIR),
         'many-time': input_view(RUNS['many-time'], P_MANY)}
C.group('E 卡片：每种运行都有 kind + model_summary（同一形状）', [
    ('view.kind 与 run.kind 一致',
     all(VIEWS[k].get('kind') == k for k in VIEWS)),
    ('view.model_summary 都有 fingerprint',
     all((VIEWS[k].get('model_summary') or {}).get('fingerprint')
         for k in VIEWS)),
    ('单/两体摘要给能级数/波数，两体给几何',
     VIEWS['single']['model_summary']['n_levels'] == 2
     and VIEWS['pair']['model_summary']['geometry']['R_um'] == 6.0),
    ('多体摘要沿用 calib_summary（n_atoms/n_pairs）',
     VIEWS['many-time']['model_summary']['n_atoms'] == 2),
    ('卡片投影不炸（单/两体多 dataset）',
     len(V.project_result(RUNS['single'], RES['single'])['datasets']) >= 2
     and len(V.project_result(RUNS['pair'], RES['pair'])['datasets']) >= 4),
])

_ok = C.summary()
sys.stdout.flush()
os._exit(0 if _ok else 1)
