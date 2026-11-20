# -*- coding: utf-8 -*-
"""静态位置无序驱动工具的小模型自检（确定性/零效应/回卷/统计，秒级完成）。"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from src.core.manybody.disorder import (
    SIGMA_GRID_fractions, sigma_grid_um, default_seeds,
    jitter_displacements, bond_displacements, wrap_and_wind,
    distortion_images, build_disordered_calib, sampler_from_seeds,
    binom_ci, classify_sample, sample_stats,
    STATUS_PASS, STATUS_PHYSICAL, STATUS_INCONCLUSIVE,
)

print('=== disorder selfcheck ===')

# 1. σ 网格与种子表
assert np.allclose(sigma_grid_um(8.0), [0.0, 0.04, 0.08, 0.16, 0.32])
assert SIGMA_GRID_fractions == (0.0, 0.005, 0.01, 0.02, 0.04)
assert default_seeds(100, 12) == list(range(100, 112))
print('PASS sigma grid / seed table')

# 2. 确定性种子、σ=0、协方差覆盖
d1 = jitter_displacements(6, seed=7, sigma_in=0.02, sigma_out=0.01)['displacements']
d2 = jitter_displacements(6, seed=7, sigma_in=0.02, sigma_out=0.01)['displacements']
d3 = jitter_displacements(6, seed=8, sigma_in=0.02, sigma_out=0.01)['displacements']
assert np.array_equal(d1, d2)
assert not np.allclose(d1, d3)
zero = jitter_displacements(5, seed=9, sigma_in=0.0, sigma_out=0.0)['displacements']
assert np.all(zero == 0.0), zero
cov = np.array([[0.04, 0.01, 0.0], [0.01, 0.09, 0.0], [0.0, 0.0, 0.25]])
big = jitter_displacements(20000, seed=11, covariance=cov)['displacements']
emp = np.cov(big, rowvar=False)
assert np.allclose(emp, cov, atol=0.01), emp
assert np.allclose(jitter_displacements(3, covariance=cov)['covariance_um2'], cov)
print('PASS deterministic seed / sigma=0 / measured covariance')

# 3. 刚性平移：整阵列同移，逐键位移差与绕行数、键长都不变
pos = np.array([[0.2, 0.5, 0.0], [9.8, 0.5, 0.0], [0.4, 9.7, 0.0]])
pairs = [{'i': 0, 'j': 1}, {'i': 0, 'j': 2}]
L = (10.0, 10.0)
base = jitter_displacements(3, seed=3, sigma_in=0.01)['displacements']
bd = bond_displacements(pairs, base)
for rec in bd:
    assert np.allclose(rec['disp_i'], base[rec['i']])
    assert np.allclose(rec['disp_j'], base[rec['j']])
shift = np.array([3.0, -2.0, 0.5])
rigid = jitter_displacements(3, seed=3, sigma_in=0.01, rigid_shift=shift)['displacements']
assert np.allclose((rigid[1] - rigid[0]), (base[1] - base[0]))
w0 = wrap_and_wind(pos, base, L, pairs=pairs, wrap=False)
w1 = wrap_and_wind(pos, rigid, L, pairs=pairs, wrap=False)
assert w0['windings'] == w1['windings'], (w0['windings'], w1['windings'])
assert np.allclose(w0['bond_lengths'], w1['bond_lengths'])
# 随机共用刚性位移（rigid_shift=True）同样零效应
rtrue = jitter_displacements(3, seed=3, sigma_in=0.01, rigid_shift=True)
assert np.allclose(rtrue['displacements'][1] - rtrue['displacements'][0],
                   base[1] - base[0])
w2 = wrap_and_wind(pos, rtrue['displacements'], L, pairs=pairs)
assert w2['windings'] == w0['windings']
assert np.allclose(w2['bond_lengths'], w0['bond_lengths'])
print('PASS rigid-translation null effect (windings + bond lengths)')

# 4. 回卷：把原子推出边界 → 坐标回到胞内，绕行数按畸变后重算
disp = np.zeros((3, 3))
disp[1, 0] = 0.5                      # 9.8 -> 10.3，越过 +x 边界
clean = wrap_and_wind(pos, np.zeros_like(pos), L, pairs=pairs, wrap=False)
cross = wrap_and_wind(pos, disp, L, pairs=pairs, wrap=True)
assert np.all((cross['positions'][:, :2] >= 0) & (cross['positions'][:, :2] < 10))
assert cross['cell_shift'][1, 0] == 1
assert clean['windings'][0] == [1, 0]
assert cross['windings'][0] == [1, 0]                 # 仍跨一次边界
assert abs(cross['bond_lengths'][0] - 0.1) < 1e-12    # 最短像由 0.4 变 0.1
# 与 assemble.geometry 的约定对齐
from src.core.manybody.assemble import geometry
for k, p in enumerate(pairs):
    R, _, _, w = geometry(pos[p['i']], pos[p['j']], periods_um=L, return_winding=True)
    assert w == clean['windings'][k] and abs(R - clean['bond_lengths'][k]) < 1e-12
print('PASS wrap-around / winding bookkeeping / geometry convention')

# 5. 镜像原子复用母亲位移
mother = np.array([0, 1, 0])
disp_m = np.array([[0.1, 0.2, 0.0], [0.3, 0.4, 0.1], [9.0, 9.0, 9.0]])
ww = wrap_and_wind(pos, disp_m, L, pairs=pairs, mother_of=mother)
assert np.allclose(ww['effective_displacements'][2], disp_m[0])
img = distortion_images(pos, disp_m, L, image_range=1, mother_of=mother)
assert img['n_images'] == 3 * 9
assert all(np.allclose(it['disp'], disp_m[it['mother']]) for it in img['images'])
assert all(np.allclose(img['images'][2 * 9 + 4]['disp'], disp_m[0]) for _ in [0])
assert abs(img['images'][1 * 9 + 0]['pos'][0] - (9.8 - 10.0)) < 1e-12
print('PASS mirror-image displacement reuse / enumeration')

# 6. calib 桥接与种子采样器
calib = {'atoms': [{'id': i, 'pos': list(p)} for i, p in enumerate(pos)],
         'pairs': [dict(p, J=1.0) for p in pairs], 'terms': ['I2']}
c0 = build_disordered_calib(calib, seed=21, sigma_in=0.02, periods_um=L,
                            mother_of=mother)
assert np.allclose([a['pos'] for a in c0['atoms']],
                   wrap_and_wind(pos, jitter_displacements(3, seed=21, sigma_in=0.02)[
                       'displacements'], L, mother_of=mother)['positions'])
raw_pos = c0['static_disorder']['raw_positions']
for k, p in enumerate(c0['pairs']):                                 # 回写绕行数自洽
    _, _, _, wk = geometry(raw_pos[p['i']], raw_pos[p['j']], periods_um=L,
                           return_winding=True)
    assert p['twist_winding'] == wk, (k, p['twist_winding'], wk)
assert calib['atoms'][0]['pos'] == list(pos[0])                     # 入参未改
assert c0['static_disorder']['seed'] == 21
sampler = sampler_from_seeds(calib, [1, 1, 2], sigma_in=0.02, periods_um=L)
s_first, s_second, s_third = sampler(), sampler(), sampler()
assert np.array_equal(s_first['static_disorder']['displacements'],
                      s_second['static_disorder']['displacements'])
assert not np.array_equal(s_first['static_disorder']['displacements'],
                          s_third['static_disorder']['displacements'])
# 显式绕行数必须优先于从回卷坐标反推（否则跨边界后零效应被破坏）
from src.core.manybody.topology import twist_pairs
tw = twist_pairs(c0['pairs'], [a['pos'] for a in c0['atoms']], L,
                 theta=[0.3, 0.4])
assert tw['windings'] == [p['twist_winding'] for p in c0['pairs']]
print('PASS calib bridge / deterministic seed sampler / explicit winding precedence')

# 7. 二项置信区间
ci = binom_ci(0, 10)
assert ci['p_hat'] == 0.0 and 0.0 <= ci['low'] < ci['high'] < 0.4
ci2 = binom_ci(10, 10)
assert ci2['p_hat'] == 1.0 and 0.6 < ci2['low'] < ci2['high'] <= 1.0
ci3 = binom_ci(5, 10, method='clopper_pearson')
assert ci3['low'] < 0.5 < ci3['high']
assert binom_ci(3, 5, method='wilson')['n'] == 5
print('PASS binomial CI (Wilson + Clopper-Pearson)')

# 8. 样本分类
ok = classify_sample(dict(delta_c=0.3, min_neutral_gap=0.12, R=0.84,
                          chern_refined=-1.02, min_overlap=0.6, converged=True))
assert ok['status'] == STATUS_PASS, ok
bad = classify_sample(dict(delta_c=-0.1, min_neutral_gap=0.02, R=1.4,
                           chern_refined=0.0, min_overlap=0.5, converged=True))
assert bad['status'] == STATUS_PHYSICAL, bad
unc = classify_sample(dict(delta_c=0.3, min_neutral_gap=0.001, R=0.5,
                           chern_refined=-1.0, min_overlap=1e-5, converged=True))
assert unc['status'] == STATUS_INCONCLUSIVE, unc
unc2 = classify_sample(dict(delta_c=0.3, min_neutral_gap=0.1, R=0.5,
                            chern_refined=-1.0, min_overlap=0.5, converged=False))
assert unc2['status'] == STATUS_INCONCLUSIVE
print('PASS sample classification (pass / physical / inconclusive)')

# 9. 容差曲线统计：Δc、最小隙、R 的分位数 + 通过比例/区间 + 未定范围
records = []
for seed, g, R, dc, ch, ov, conv in [
    (1, 0.12, 0.70, 0.30, -1.00, 0.8, True),
    (2, 0.10, 0.90, 0.28, -1.01, 0.7, True),
    (3, 0.02, 1.30, 0.05, 0.00, 0.7, True),
    (4, 0.11, 0.65, 0.31, -1.00, 1e-6, True),
]:
    rec = dict(sample_id=seed, seed=seed, delta_c=dc, min_neutral_gap=g, R=R,
               chern_refined=ch, min_overlap=ov, converged=conv)
    rec.update(classify_sample(rec))
    records.append(rec)
st = sample_stats(records)
assert st['n_samples'] == 4
assert st['counts'] == {STATUS_PASS: 2, STATUS_PHYSICAL: 1, STATUS_INCONCLUSIVE: 1}
assert abs(st['pass_ratio'] - 0.5) < 1e-12
assert st['pass_ratio_range'] == (0.5, 0.75)
assert st['pass_ci']['low'] < 0.5 < st['pass_ci']['high']
m = st['metrics']
assert m['R']['median'] > 0 and m['min_neutral_gap']['n'] == 4
assert abs(m['delta_c']['quantiles']['q0.5'] - np.median([0.30, 0.28, 0.05, 0.31])) < 1e-12
assert len(st['failures']) == 2 and st['failures'][1]['status'] == STATUS_INCONCLUSIVE
print('PASS sample stats: median Δc=%.4f, min_gap=%.4f, R=%.4f, pass=%.2f (CI %.2f-%.2f)'
      % (m['delta_c']['median'], m['min_neutral_gap']['median'], m['R']['median'],
         st['pass_ratio'], st['pass_ci']['low'], st['pass_ci']['high']))

print('=== ALL DISORDER SELFCHECKS PASSED ===')
