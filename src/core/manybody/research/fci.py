"""FCI-specific lattice analysis built on generic translation/gauge helpers.

This module owns benchmark cell constants, the BBA structure-factor convention,
torus shape matching and the legacy 06 twist convention.  It is deliberately
separate from the generic translation-symmetry core.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from ..observables import one_body_density, natural_orbital_occupations
from ..translation_symmetry import (_as_int_matrix, cell_translation_perm,
                                   translation_generator)

try:
    import scipy.sparse as sp
except Exception:  # pragma: no cover
    sp = None

__all__ = ['C24', 'C30', 'el_winding_from_06', 'winding_phase', 'twist_hoppings',
           'cell_density_structure_factor', 'competing_orders', 'torus_geometry',
           'shape_mismatch', 'match_torus_shapes', 'match_24_to_30']

C24 = np.array([[2, -1], [2, 3]], dtype=np.int64)
C30 = np.array([[3, -1], [1, 3]], dtype=np.int64)


def winding_phase(winding, theta, convention='el'):
    """06/EL-compatible phase; new code should use gauge.winding_phase."""
    w = np.asarray(winding, float).reshape(-1)
    th = np.asarray(theta, float).reshape(-1)
    if w.size != 2 or th.size != 2:
        raise ValueError('winding / theta 必须各为两个分量')
    if convention == 'el':
        return complex(np.exp(-1j * float(np.dot(th, w))))
    if convention == '06':
        return complex(np.exp(+1j * float(np.dot(th, w))))
    raise ValueError("convention 只能是 'el' 或 '06'")

def el_winding_from_06(winding):
    """06 的绕行 ``ℓ`` → EL ``twist_pairs`` 应传的绕行 ``w = -ℓ``。"""
    w = np.asarray(winding)
    if w.reshape(-1).size != 2:
        raise ValueError('winding 必须两个分量')
    return (-np.asarray(w, dtype=np.int64).reshape(-1)).tolist()


def _phase_cached(w0, w1, t0, t1, convention):
    return winding_phase((w0, w1), (t0, t1), convention)


def twist_hoppings(pairs, theta, convention='el', winding_key='twist_winding',
                   key='J', positions=None, periods=None, aggregated=False,
                   store_el_winding=True):
    """给逐键记录施加扭转，支持 EL/06 两种符号约定与已聚合复 J。

    * ``convention='el'``：``J *= exp(-i theta·w)``，与 ``topology.twist_pairs`` 一致。
    * ``convention='06'``：``J *= exp(+i theta·ℓ)``；内部按 ``w=-ℓ`` 计算，
      并在记录里附 ``el_winding``，便于直接喂给 EL 的 ``twist_pairs``。
    * ``aggregated=True``：``pairs`` 中的 ``key`` 已是 06 聚合好的复数 J，
      不再乘任何相位（``phase_factors=1``），用于彻底绕开符号分歧。

    ``winding_key`` 优先；若缺失且给了 ``positions``/``periods``，则按几何最小像
    推断绕行（与 ``topology.twist_pairs`` 一致）。
    """
    th = np.asarray(theta, float).reshape(-1)
    if th.size != 2 or not np.all(np.isfinite(th)):
        raise ValueError('theta 必须是两个有限数')
    if convention not in ('el', '06'):
        raise ValueError("convention 只能是 'el' 或 '06'")
    pos = None if positions is None else np.asarray(positions, float)
    L = None if periods is None else np.asarray(periods, float).reshape(-1)
    if pos is not None and (pos.ndim != 2 or pos.shape[1] < 2):
        raise ValueError('positions 需要形如 (N,2)')
    if L is not None and (L.size != 2 or np.any(L <= 0)):
        raise ValueError('periods 需要两个正数')

    out, windings, phases, el_windings = [], [], [], []
    for raw in pairs:
        p = dict(raw)
        if key not in p:
            raise ValueError('pair 缺少 hopping key=%r' % key)
        if aggregated:
            phase = 1.0 + 0.0j
            w = np.asarray(p.get(winding_key, [0, 0]), dtype=np.int64).reshape(-1)
            el_w = w.copy()
        else:
            if winding_key in p:
                w = np.asarray(p[winding_key], dtype=np.int64).reshape(-1)
            elif pos is not None and L is not None:
                i, j = int(p['i']), int(p['j'])
                if not (0 <= i < len(pos) and 0 <= j < len(pos)):
                    raise ValueError('pair 下标超出 positions')
                w = np.rint((pos[j, :2] - pos[i, :2]) / L).astype(np.int64)
            else:
                raise ValueError('缺少 winding；请提供 %s 或 positions/periods' % winding_key)
            if w.size != 2:
                raise ValueError('绕行必须是两个整数')
            phase = winding_phase(w, th, convention)
            el_w = np.asarray(el_winding_from_06(w), dtype=np.int64) if convention == '06' else w.copy()
            p[key] = complex(p[key]) * phase
        p[winding_key] = [int(w[0]), int(w[1])]
        if store_el_winding:
            p['el_winding'] = [int(el_w[0]), int(el_w[1])]
        out.append(p)
        windings.append([int(w[0]), int(w[1])])
        phases.append(complex(phase))
        el_windings.append([int(el_w[0]), int(el_w[1])])
    return dict(pairs=out, theta=th.copy(), convention=convention,
                windings=windings, el_windings=el_windings,
                phase_factors=phases, aggregated=bool(aggregated),
                el_equivalent='J *= exp(-i dot(theta, el_winding))')


def cell_density_structure_factor(basis, psi, n, C, generator=None, n_sub=3,
                                  site_cells=None, bits=None, prob=None,
                                  cell_perm=None):
    """按三站点 BBA 原胞的连通密度结构因子 ``S_m``（06 ``competition()`` 定义）。

    ``m=0`` 恒为 0（协方差已减去均值），返回 ``S[1:]`` 的最大值及按晶胞数
    归一化的 ``max(S[1:])/nc``。晶胞环形顺序用超胞平移生成元 ``generator``
    建立，必须与动量扇区的生成元一致。
    """
    basis = np.asarray(basis, dtype=np.int64)
    if cell_perm is None:
        cell_perm, _, _, _ = cell_translation_perm(C, generator)
    nc = len(cell_perm)
    if bits is None or prob is None:
        _, bits, prob = one_body_density(basis, psi, n)
    if site_cells is None:
        if n % int(n_sub):
            raise ValueError('n 必须能被 n_sub 整除')
        site_cells = np.arange(n, dtype=np.int64) // int(n_sub)
    else:
        site_cells = np.asarray(site_cells, dtype=np.int64)
    # 按 (晶胞, 子晶胞) 顺序索引站点占据，再对子晶胞求和
    order = np.argsort(site_cells, kind='stable')
    grouped = bits[:, order].reshape(len(basis), nc, int(n_sub))
    numbers = grouped.sum(axis=2)
    mean = prob @ numbers
    cov = (numbers.T * prob) @ numbers - np.outer(mean, mean)

    cyc = []
    i = 0
    while i not in cyc:
        cyc.append(i)
        i = int(cell_perm[i])
    if len(cyc) != nc:
        raise ValueError('cell_perm 不是单一循环')
    qpos = np.argsort(np.asarray(cyc, dtype=np.int64))
    S = []
    for m in range(nc):
        f = np.exp(2j * np.pi * m * qpos / nc)
        S.append(float((f.conj() @ cov @ f).real / nc))
    return dict(structure_factor=np.asarray(S), max_nonzero=float(max(S[1:])),
                max_per_cell=float(max(S[1:]) / nc),
                cell_mean_density=mean, cell_density_nonuniformity=float(np.ptp(mean)),
                cell_covariance=cov)


def competing_orders(basis, psi, n, C, ne, generator=None, n_sub=3):
    """一次返回自然轨道占据与晶胞连通结构因子（竞争序诊断汇总）。"""
    rho, bits, prob = one_body_density(basis, psi, n)
    no = natural_orbital_occupations(rho, ne)
    cell_perm, _, _, _ = cell_translation_perm(C, generator)
    sf = cell_density_structure_factor(basis, psi, n, C, cell_perm=cell_perm,
                                       n_sub=n_sub, bits=bits, prob=prob)
    return dict(natural_occupations=no, structure_factor=sf,
                trace_error=float(abs(np.trace(rho).real - ne)))


def torus_geometry(C, primitive=None):
    """环面形状指标：物理周期矢量、纵横比（条件数）、最短绕行长度。

    ``primitive`` 为 2x2 原胞矢量矩阵（每行为一个原胞矢量），默认单位阵，
    即结果以原胞晶格常数为长度单位；24 与 30 比较时必须给同一原胞。
    """
    C = _as_int_matrix(C)
    P = np.eye(2) if primitive is None else np.asarray(primitive, float)
    if P.shape != (2, 2) or not np.all(np.isfinite(P)):
        raise ValueError('primitive 必须是有限 2x2 矩阵')
    periods = C.astype(float) @ P           # 每行是一条超胞周期矢量
    s = np.linalg.svd(periods, compute_uv=False)
    if s[1] <= 1e-12:
        raise ValueError('周期矢量退化')
    aspect = float(s[0] / s[1])
    area = float(abs(np.linalg.det(periods)))
    R = int(min(16, max(3, int(np.ceil(aspect)) + 2)))
    ints = [(a, b) for a in range(-R, R + 1) for b in range(-R, R + 1)
            if (a, b) != (0, 0)]
    vecs = np.asarray(ints, float) @ periods
    lengths = np.linalg.norm(vecs, axis=1)
    j = int(np.argmin(lengths))
    g = translation_generator(C)
    return dict(periods=periods, singular_values=s, aspect=aspect,
                aspect_condition=aspect, area=area,
                n_cells=int(round(abs(np.linalg.det(C)))),
                generator=g.tolist(),
                shortest=dict(length=float(lengths[j]),
                              winding=[int(ints[j][0]), int(ints[j][1])]))


def shape_mismatch(g1, g2, weights=(1.0, 1.0)):
    """两个环面形状的对数失配：纵横比项 + 最短绕行长度项。"""
    w = np.asarray(weights, float).reshape(-1)
    if w.size != 2 or np.any(w < 0):
        raise ValueError('weights 必须两个非负权重')
    da = float(abs(np.log(g1['aspect'] / g2['aspect'])))
    ds = float(abs(np.log(g1['shortest']['length'] / g2['shortest']['length'])))
    return float(w[0] * da + w[1] * ds), dict(d_aspect=da, d_shortest=ds)


def match_torus_shapes(C_reference, primitive_reference, candidates,
                       primitive_candidate=None, weights=(1.0, 1.0)):
    """把候选超胞按与参考环面的形状相似度排序（越小越接近）。"""
    Pc = (primitive_reference if primitive_candidate is None
          else primitive_candidate)
    ref = torus_geometry(C_reference, primitive_reference)
    rows = []
    for idx, raw in enumerate(candidates):
        C = _as_int_matrix(raw)
        geo = torus_geometry(C, Pc)
        score, parts = shape_mismatch(geo, ref, weights)
        rows.append(dict(index=idx, C=C.tolist(), geometry=geo,
                         score=score, **parts))
    rows.sort(key=lambda r: r['score'])
    return dict(reference=ref, ranked=rows,
                best=(rows[0] if rows else None),
                metric='log-aspect + log-shortest-winding')


def match_24_to_30(primitive=None, candidates=None, weights=(1.0, 1.0)):
    """以便捷方式按形状匹配 24 站点候选环面与基准 30 站点 ``C30``。"""
    cands = [C24] if candidates is None else candidates
    return match_torus_shapes(C30, primitive, cands, primitive, weights)


