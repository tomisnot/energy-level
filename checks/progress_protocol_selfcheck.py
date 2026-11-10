# -*- coding: utf-8 -*-
"""进度协议：一份阶段表、一份映射，算法→执行→监视层同源。"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from checks.checklib import Checker
from src.core.progress import (PHASES, PHASE_LABELS, label_of, overall,
                               phase_of, set_progress)

C = Checker('progress_protocol')

C.group('阶段表是唯一权重来源', [
    ('权重和 = 1', abs(sum(w for _, w in PHASES) - 1.0) < 1e-12),
    ('名字与标签表一致', tuple(n for n, _ in PHASES) == PHASE_LABELS),
    ('恰好三个阶段', len(PHASES) == 3),
])

arr = [0.0, 0, "", ""]
set_progress(arr, 0, 0.5, '准备模型')
C.group('阶段内进度 → 总进度', [
    ('准备 50% → 5%', abs(overall(arr) - 0.5 * PHASES[0][1]) < 1e-12),
    ('阶段名优先第 4 槽', label_of(arr) == '准备模型'),
])
set_progress(arr, 1, 0.5)
C.group('切换阶段', [
    ('计算 50% → 10%+41%', abs(overall(arr) - (0.10 + 0.82 * 0.5)) < 1e-12),
    ('label=None 回到阶段表名', label_of(arr) == '计算'),
])
set_progress(arr, 2, 1.0)
C.check('收尾 100% → 1.0', abs(overall(arr) - 1.0) < 1e-12)

# 边界：NaN / 越界 / 非法阶段
bad = [float('nan'), 0, 9, ""]
set_progress(bad, 9, 2.0)
C.group('边界不炸也不倒退', [
    ('越界分数夹到 1', bad[0] == 1.0),
    ('非法阶段回落到计算', phase_of(bad) == 1),
    ('总进度仍在 [0,1]', 0.0 <= overall(bad) <= 1.0),
])

# 旧式两槽数组：就是全局比例（GUI 旧调用方的语义不能变）
C.group('两槽兼容', [
    ('[0.4,0] → 0.4', overall([0.4, 0]) == 0.4),
    ('None → 0', overall(None) == 0.0),
])

# 未知阶段时由监视层决定默认阶段（建成 RunSpec 前是"准备"）
C.check('default=0 → 准备权重',
        abs(overall([1.0, 0, ""], 0) - PHASES[0][1]) < 1e-12)
C.check('default=1 → 计算权重',
        abs(overall([1.0, 0, ""], 1) - (PHASES[0][1] + PHASES[1][1])) < 1e-12)

# 监视层：同一个数组在 web 侧算出的百分比必须与协议一致
from mecha_v2.run_monitor import RunMonitorStore
store = RunMonitorStore()
rid = store.begin(config={})
store.attach_progress(rid, arr)
snap = store.snapshot()['runs'][0]
C.group('监视层与协议同源', [
    ('100%', abs(snap['progress'] - 100.0) < 0.05),
    ('阶段名直接透出', snap['stage'] == '收尾'),
])

# 真引擎冒烟：至少要有多次进度事件，不能整条只有一个点
import numpy as np
from src.core.manybody.engine_ed import evolve_manybody

n = 6
calib = dict(atoms=[dict(id=i, pos=[float(i), 0., 0.]) for i in range(n)],
             pairs=[dict(i=i, j=i + 1, J=.3, V=0., A=0.) for i in range(n - 1)],
             terms=['I2'])
prog = [0.0, 0, "", ""]
seen = []
orig = list.__setitem__


labels = []


class Spy(list):
    def __setitem__(self, i, v):
        orig(self, i, v)
        if i == 0:
            f = overall(self)
            if not seen or abs(f - seen[-1]) > 1e-9:
                seen.append(f)
        elif i == 3:
            labels.append(v)


prog = Spy([0.0, 0, "", ""])
evolve_manybody(calib, psi0='g' * n, t_grid=np.linspace(0, 2., 5),
                Om=np.zeros(n), delta=np.linspace(-1, 1, n),
                terms=['I2'], progress_arr=prog)
C.group('真引擎：进度不是单点', [
    ('事件数 ≥ 4', len(seen) >= 4),
    ('单调不减', all(b >= a - 1e-12 for a, b in zip(seen, seen[1:]))),
    ('收尾到 1.0', abs(overall(prog) - 1.0) < 1e-9),
    ('至少写过一次阶段名', any(x for x in labels)),
])
sys.exit(0 if C.summary() else 1)
