# -*- coding: utf-8 -*-
"""grid2 的**通用**高斯混合初态接口自检（合成数据，不含任何实验数值）。

验证：表结构/单位、权重归一化、几何矩、mirror_kz 对称展开、
network 初态解析高斯波包的矩，以及配置校验（thermal_K / k0 / state_labels）。
全程不跑三色线演化、不读任何实验分量表。
"""
import json
import os
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from checks.checklib import Checker                       # noqa: E402
from src.core.grid2 import gaussian_mixture as GM         # noqa: E402

C = Checker('grid2-gaussian-mixture')

# ---------------------------------------------------------------- 合成分量表
# 三分量，任意宽度/中心/动量/权重：故意与任何实验值无关。
ROWS = [
    [-0.35, 0.10, -0.20, 0.30, 0.42, 0.55, 1.3, -0.7, 2.1, 0.20],
    [0.05, -0.15, 0.25, 0.60, 0.25, 0.35, -0.4, 0.9, -1.2, 0.50],
    [0.40, 0.05, 0.00, 0.20, 0.35, 0.80, 0.2, 0.1, 0.3, 0.30],
]
DOC = dict(columns=list(GM.COLUMNS), rows=ROWS,
           units=dict(length='um', momentum='rad/um'),
           meta=dict(synthetic=True, note='unit test only'))

_tmpdir = tempfile.mkdtemp(prefix='el-gm-check-')
_PATH = os.path.join(_tmpdir, 'components.json')
with open(_PATH, 'w', encoding='utf-8') as fh:
    json.dump(DOC, fh)


def _write(path, doc):
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump(doc, fh)
    return path


# ---------------------------------------------------------------- A 表结构
table = GM.load_table(_PATH)
_bad_cols = _write(os.path.join(_tmpdir, 'bad_cols.json'),
                   dict(columns=list(GM.COLUMNS)[:-1], rows=ROWS))
_bad_w = _write(os.path.join(_tmpdir, 'bad_w.json'),
                dict(columns=list(GM.COLUMNS),
                     rows=[r[:-1] + [0.5] for r in ROWS]))
_bad_s = _write(os.path.join(_tmpdir, 'bad_s.json'),
                dict(columns=list(GM.COLUMNS),
                     rows=[r[:3] + [-0.1] + r[4:] for r in ROWS]))


def _rejects(path):
    try:
        GM.load_table(path)
        return False
    except ValueError:
        return True


C.group('A 外部表结构/单位/权重校验', [
    ('十列合成表可读且行数不限定', table['rows'].shape == (3, 10)),
    ('缺列被拒', _rejects(_bad_cols)),
    ('权重未归一化被拒', _rejects(_bad_w)),
    ('负宽度被拒', _rejects(_bad_s)),
])

# ---------------------------------------------------------------- B 解析矩
mom = GM.moments(table['rows'])
w = np.asarray(ROWS)[:, -1]
ref_c = (np.asarray(ROWS)[:, :3] * w[:, None]).sum(axis=0)
ref_v = (w[:, None] * (np.asarray(ROWS)[:, :3] ** 2
                        + np.asarray(ROWS)[:, 3:6] ** 2)).sum(axis=0)
ref_k = (w[:, None] * np.asarray(ROWS)[:, 6:9] ** 2).sum(axis=0)
C.group('B 几何矩 = 显式加权矩（无硬编码分量数/宽度）', [
    ('权重和 = 1', abs(mom['weight_sum'] - 1.0) < 1e-12),
    ('分量质心一致', np.allclose(mom['centre'], ref_c, rtol=0, atol=1e-12)),
    ('位置方差一致', np.allclose(mom['position_variance'], ref_v, rtol=0, atol=1e-12)),
    ('动量方差一致', np.allclose(mom['momentum_variance'], ref_k, rtol=0, atol=1e-12)),
])

# ---------------------------------------------------------------- C mirror_kz
mir = GM.expand_mirror_kz(table, True)


def _kz_pairs_ok():
    for row in np.asarray(ROWS):
        if abs(row[8]) < 1e-15:
            continue
        minus = row.copy(); minus[8] = -row[8]
        minus[-1] = row[-1]
        plus_half = row.copy(); plus_half[-1] = row[-1] * 0.5
        minus_half = minus.copy(); minus_half[-1] = row[-1] * 0.5
        if not (any(np.allclose(m, plus_half, atol=1e-12) for m in mir)
                and any(np.allclose(m, minus_half, atol=1e-12) for m in mir)):
            return False
    return True


C.group('C mirror_kz 对称展开（保权重）', [
    ('每条非零 kz 展开成一对', len(mir) == 2 * 3),
    ('权重和仍为 1', abs(float(mir[:, -1].sum()) - 1.0) < 1e-12),
    ('每条 ±kz 成对且各半权重', _kz_pairs_ok()),
])

# ---------------------------------------------------------------- D 波包矩
z = np.arange(-4.0, 4.0 + 1e-12, 0.002)
c, s, k = 0.35, 0.40, 1.7
psi = GM.packet_1d(z, c, s, k)
dens = np.abs(psi) ** 2
norm = float(np.sum(dens) * (z[1] - z[0]))
m1 = float(np.sum(dens * z) * (z[1] - z[0]))
m2 = float(np.sum(dens * z ** 2) * (z[1] - z[0]))
C.group('D 纯高斯波包解析归一化与矩', [
    ('∫|psi|² dz = 1', abs(norm - 1.0) < 1e-8),
    ('<z> = c', abs(m1 - c) < 1e-8),
    ('<z²> = c²+s²', abs(m2 - (c ** 2 + s ** 2)) < 2e-5),
])

# ---------------------------------------------------------------- E 配置校验
states = [dict(label='5S_fake', n=5, l=0, j=0.5),
          dict(label='6P_fake', n=6, l=1, j=1.5)]
internal = np.array([1.0, 0.0])
prep = dict(kind='gaussian_mixture', table_file=_PATH)
ext = {}
_, target, rows = GM.validate_spec(prep, ext, states, internal, method='grid2')
_bad_thermal = dict(ext, thermal_K=3.7e-6)
_bad_k0 = dict(ext, k0_xyz_per_um=[0.0, 0.0, 2.0])
_bad_labels = dict(prep, state_labels=['6P_fake', '5S_fake'])
_bad_recap = dict(ext, recapture=dict(phase_space={}))


def _raises(fn):
    try:
        fn()
        return False
    except ValueError:
        return True


C.group('E validate_spec：目标态唯一 + 不重复计动量', [
    ('psi_single 唯一 → target=0', target == 0),
    ('表行数→轨迹数（无 magic number）', len(rows) == len(ROWS)),
    ('thermal_K 被拒', _raises(lambda: GM.validate_spec(
        prep, _bad_thermal, states, internal, method='grid2'))),
    ('k0 被拒', _raises(lambda: GM.validate_spec(
        prep, _bad_k0, states, internal, method='grid2'))),
    ('多个 state_labels 被拒', _raises(lambda: GM.validate_spec(
        _bad_labels, ext, states, internal, method='grid2'))),
    ('非 grid2 被拒', _raises(lambda: GM.validate_spec(
        prep, ext, states, internal, method='mixed'))),
    ('recapture 被明确拒绝（不静默给错概率）', _raises(lambda: GM.validate_spec(
        prep, _bad_recap, states, internal, method='grid2'))),
])

sys.exit(0 if C.summary() else 1)
