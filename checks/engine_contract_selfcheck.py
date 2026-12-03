# -*- coding: utf-8 -*-
"""引擎接口契约自洽（这一组不变式守的是"接口说的话是真的"）。

A. **分派表唯一**：`runspec._ENGINE_TABLE` 覆盖 6 个 (method, two_body) 组合，
   每个解析到真实可调用的引擎函数，未知组合明确报错。
B. **每个 `solve.*` 有接收者**：引擎形参、外态配置或原子跃迁求和。
C. **`torch` 不在 core 的导入链里**：`import src.core` 不得拉入 GPU 模块
   （它只有一个 torch 入口，且是函数体内惰性导入）。
D. **诊断归属可见**：只有 `mixed` 家族的引擎签名带 `diag`；`summarize(None)`
   的消息要点名引擎，不能再说"diag=True 才有"（那会让人以为是自己没传）。
"""
import inspect
import os
import sys
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from checks.checklib import Checker                            # noqa: E402
from src.core import diag as _diag                             # noqa: E402
from src.core import runspec as RS                             # noqa: E402

C = Checker('engine_contract')

# ---------------- A. 分派表唯一且自洽 ----------------
EXPECT = {('mixed', False), ('mixed', True), ('sambe', False), ('sambe', True),
          ('hard', False), ('hard', True)}
resolved = {}
for key in EXPECT:
    try:
        resolved[key] = RS.engine_fn(*key)
    except Exception as e:                                      # noqa: BLE001
        resolved[key] = None
        print('  [warn] engine_fn%s 失败：%s' % (key, e))

bad_unknown = False
try:
    RS.engine_fn('ip4', False)
except ValueError:
    bad_unknown = True
except Exception:                                               # noqa: BLE001
    pass

C.group('A 分派表唯一（`runspec._ENGINE_TABLE`）', [
    ('覆盖 6 个 (method, two_body) 组合：%d'
     % len([k for k in EXPECT if resolved.get(k)]),
     all(resolved.get(k) is not None for k in EXPECT)),
    ('每个都解析到可调用对象',
     all(callable(resolved.get(k)) for k in EXPECT)),
    ('未知 method 明确报错（不静默）', bad_unknown),
    ('六个函数互不重复（没有第二个同名实现）',
     len({id(f) for f in resolved.values() if f}) == 6),
])

# ---------------- B. 白名单 = 签名 ----------------
POSSIBLE = ['max_step', 'max_step_hard', 'per_freq_M', 'frozen_h_ns',
            'phase_budget', 'tol']
mismatch = []
for key, fn in resolved.items():
    if fn is None:
        continue
    sig = set(inspect.signature(fn).parameters)
    for k in POSSIBLE:
        # `_engine_accepts` 是唯一判据；它必须等于"签名里有这个形参"
        if RS._engine_accepts(fn, k) != (k in sig):
            mismatch.append('%s/%s' % (key, k))

# 按实际入口签名核对设置。记录 core 导入状态后再载入 Torch 求解器。
torch_loaded_by_core = 'torch' in sys.modules
external = {}
with patch.object(RS, 'engine_fn', return_value=resolved[('mixed', False)]):
    RS._engine_kwargs({f'solve.{key}': 2 for key in RS.SOLVE_KWARG}, 'grid2', False,
                      False, [], external=external)
tn = RS.engine_fn('tn', False)
solve_kwargs = set(RS.SOLVE_KWARG.values())
dead_solve = sorted(
    kw for kw in solve_kwargs
    if kw != 'bbr_n_max' and kw not in external and not any(
        RS._engine_accepts(fn, kw) for fn in (*resolved.values(), tn) if fn is not None))

# `_filter_kw` 实测：塞一个签名收的 + 一个不收的
_fn = resolved[('mixed', False)]
_keep, _drop = RS._filter_kw(_fn, {'tol': 1.0, 'frozen_h_ns': 2.0,
                                   '__不存在__': 3.0})
C.group('B 参数白名单 = 引擎签名（不是手抄表）', [
    ('`_engine_accepts` 与签名逐键一致（%d 项）' % (len(resolved) * len(POSSIBLE)),
     not mismatch),
    ('`_filter_kw` 实测：收 tol、丢 frozen_h_ns/不存在键',
     set(_keep) == {'tol'} and _drop == {'frozen_h_ns', '__不存在__'}),
    ('每个 solve.* 都有接收者（死键：%s）' % (dead_solve or '无'),
     not dead_solve),
])

# ---------------- C. torch 不在 core 的导入链里 ----------------
C.group('C torch 惰性（core 不拉 GPU 模块）', [
    ('`src.core.evolve_sambe_pair_gpu` 未被导入',
     'src.core.evolve_sambe_pair_gpu' not in sys.modules),
    ('`torch` 未被 core 拉入', not torch_loaded_by_core),
])

# ---------------- D. 诊断归属可见 ----------------
diag_engines = sorted(
    '%s/%s' % k for k, fn in resolved.items()
    if fn is not None and 'diag' in inspect.signature(fn).parameters)
_msg_hard = _diag.summarize(None, {'method': 'hard'}).get('msg', '')
_msg_bare = _diag.summarize(None).get('msg', '')
C.group('D 诊断归属可见（只有 mixed 家族产出）', [
    ('带 diag 形参的引擎恰为 mixed 家族：%s' % diag_engines,
     diag_engines == ['mixed/False', 'mixed/True']),
    ('消息点名引擎（method=hard）', 'hard' in _msg_hard),
    ('消息不再说"diag=True 才有"（那是在怪调用方）',
     'diag=True 才有' not in _msg_hard and 'diag=True 才有' not in _msg_bare),
])


sys.exit(0 if C.summary() else 1)
