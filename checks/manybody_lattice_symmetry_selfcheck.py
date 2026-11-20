# -*- coding: utf-8 -*-
"""平移对称/规范/FCI 研究辅助的独立自检（全部判据不引用被测实现内部数值）。

覆盖：
1. 8 站点周期环 + 2 硬核玻色子：平移不变模型的动量本征态、分块谱与全谱一致；
2. 分块维数之和 = 总维数（含 24/4、30/6 两个实际扇区，后者只做轻量校验）；
3. 晶胞连通密度结构因子与 EL 投影基矢观测量交叉核验、自然轨道占据；
4. 06 的 exp(+iℓ·θ) 与 EL 的 exp(-iw·θ) 符号约定、聚合复 J 路径、规范往返。

默认数十秒内完成；``--full-30-6`` 才物化 30/6 的全部 10 个稀疏投影矩阵
（约 140 MB、十几秒），用于记录分块残差与内存。
"""
import sys
import time
import argparse
from pathlib import Path

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.manybody.matrix_free import number_sector_basis          # noqa: E402
from src.core.manybody.observables import spin_observables_basis       # noqa: E402
from src.core.manybody.topology import twist_pairs                     # noqa: E402
from src.core.manybody.observables import (one_body_density,             # noqa: E402
    natural_orbital_occupations)
from src.core.manybody.translation_symmetry import (TranslationSymmetry,    # noqa: E402
    SpectrumOptions, translation_permutation, cell_translation_perm, validate_partition)
from src.core.manybody.gauge import (Flux, boundary_to_uniform,             # noqa: E402
    twist_uniform_hamiltonian, decompose_twisted_state)
from src.core.manybody.research.fci import (C24, C30,                      # noqa: E402
    cell_density_structure_factor, competing_orders, winding_phase,
    el_winding_from_06, twist_hoppings, torus_geometry, shape_mismatch,
    match_torus_shapes, match_24_to_30)


def make_sym(basis, n, C, n_sub=1):
    nc = int(round(abs(np.linalg.det(np.asarray(C, dtype=float)))))
    site_map = np.column_stack((np.arange(n, dtype=np.int64) // int(n_sub),
                                np.arange(n, dtype=np.int64) % int(n_sub)))
    return TranslationSymmetry(basis, n=n, cell_matrix=C, site_map=site_map)

FAILED = []
T0 = time.monotonic()


def check(name, cond, detail=''):
    ok = bool(cond)
    print(('  [PASS] ' if ok else '  [FAIL] ') + name
          + (('   ' + str(detail)) if detail else ''))
    if not ok:
        FAILED.append(name)
    return ok


def section(title):
    print('\n== %s ==' % title)


def ring_hamiltonian(n, basis):
    """8 站点周期环的 -t Σ(b_i† b_{i+1} + h.c.) 稀疏矩阵（无独立 Peierls 相位）。"""
    idx = {int(s): k for k, s in enumerate(basis)}
    rows, cols = [], []
    for k, s in enumerate(basis):
        s = int(s)
        for i in range(n):
            j = (i + 1) % n
            mi = 1 << (n - 1 - i)
            mj = 1 << (n - 1 - j)
            if bool(s & mi) != bool(s & mj):
                dst = s ^ mi ^ mj
                rows.append(idx[dst]); cols.append(k)
    data = [-1.0] * len(rows)
    return sp.coo_matrix((data, (rows, cols)), shape=(len(basis),) * 2).tocsr()


def test_translation_momentum():
    section('1 · 平移不变模型：动量本征态与分块谱')
    n, ne = 8, 2
    C = np.array([[8, 0], [0, 1]], np.int64)   # 1D 环嵌入 2D 超胞，商群 Z8
    basis = number_sector_basis(n, ne)
    D = len(basis)
    t = time.monotonic()
    H = ring_hamiltonian(n, basis)
    sym = make_sym(basis, n, C, n_sub=1)
    check('生成元阶 = nc', sym.cell_perm.max() == sym.nc - 1
          and len(set(sym.cell_perm.tolist())) == sym.nc,
          'g=%s nc=%d' % (sym.generator.tolist(), sym.nc))
    check('置换是合法排列', np.array_equal(np.sort(sym.perm), np.arange(D)))
    check('块维数之和 = 总维数', sum(sym.dims) == D,
          'dims=%s sum=%d D=%d' % (sym.dims, sum(sym.dims), D))

    z = np.exp(2j * np.pi * np.arange(D) / D)
    comm = np.linalg.norm(H @ z[sym.inverse_perm] - (H @ z)[sym.inverse_perm])
    check('H 与平移对易', comm < 1e-9, 'comm=%.3g' % comm)

    w_full, V_full = np.linalg.eigh(H.toarray())
    blocks = []
    rng = np.random.default_rng(11)
    max_eig_res = 0.0
    for m in range(sym.nc):
        w = sym.block_spectrum(H, m)
        blocks.append(w)
        # 对任意扇区内系数，P_m c 必须携带确定的平移动量（不依赖具体本征态）
        c = rng.normal(size=sym.dims[m]) + 1j * rng.normal(size=sym.dims[m])
        r = sym.check_translation_eigenstate(c, m)
        max_eig_res = max(max_eig_res, r['residual'])
    blocks = np.concatenate(blocks)
    blocks.sort()
    err = float(np.max(np.abs(blocks - w_full)))
    check('分块谱并集 = 全空间谱', err < 1e-8, 'max|ΔE|=%.3g' % err)
    check('P_m c 是 T 的本征态', max_eig_res < 1e-8,
          'max residual=%.3g' % max_eig_res)

    dec = sym.decompose(V_full[:, 0])
    check('分解权重和为 1', abs(dec['weights_sum'][0] - 1) < 1e-9,
          'sum=%.12f dominant_m=%d' % (dec['weights_sum'][0], dec['dominant'][0]))
    recon = sum(sym.reconstruct_block(dec['coeffs'][m], m)
                for m in range(sym.nc))
    check('分解-重建无损', np.linalg.norm(recon.reshape(-1) - V_full[:, 0]) < 1e-9,
          'err=%.3g' % np.linalg.norm(recon.reshape(-1) - V_full[:, 0]))

    # No crystal-specific constants are needed to project an explicit
    # translation in a uniform gauge. The two lowest eigenvalues can stay sparse.
    explicit = TranslationSymmetry.from_site_permutation(
        basis, (np.arange(n) + 1) % n, gauge='uniform')
    check('显式生成元与超胞平移一致', np.array_equal(explicit.perm, sym.perm))
    phase = np.exp(0.31j)
    directed = sp.lil_matrix(H.shape, dtype=complex)
    for col, state in enumerate(basis.tolist()):
        for j in range(n):
            i = (j + 1) % n
            mi, mj = 1 << (n - 1 - i), 1 << (n - 1 - j)
            if state & mj and not state & mi:
                row = int(np.searchsorted(basis, state ^ mi ^ mj))
                directed[row, col] += phase
    uniform = (directed + directed.conj().T).tocsr()
    all_eigen = np.linalg.eigvalsh(uniform.toarray())
    all_blocks = np.sort(np.concatenate([explicit.block_spectrum(uniform, m)
                                        for m in range(n)]))
    check('均匀扭转的动量块保留复振幅', np.max(np.abs(all_eigen - all_blocks)) < 1e-9)
    check('稀疏低谱与完整块谱一致',
          np.allclose(explicit.block_spectrum(uniform, 0, SpectrumOptions(k=2)),
                      explicit.block_spectrum(uniform, 0)[:2]))
    impurity = sp.diags([0.013] + [0.] * (len(basis) - 1))
    try:
        explicit.block_spectrum(uniform + impurity, 0, SpectrumOptions(k=2))
    except ValueError as exc:
        check('无序下建议退回完整扇区', '完整固定荷扇区' in str(exc))
    else:
        check('无序下建议退回完整扇区', False)

    print('  [INFO] 8 环 2 玻色子构造耗时 %.2f s' % (time.monotonic() - t))


def test_block_dimensions(full_30_6=False):
    section('2 · 分块维数之和（24/4 与 30/6）')
    t = time.monotonic()
    sym24 = make_sym(number_sector_basis(24, 4), 24, C24, n_sub=3)
    v24 = sym24.validate()
    check('24/4 置换与投影正交', v24['perm_is_permutation']
          and v24['max_projector_orthogonality_error'] < 1e-9,
          'dims=%s orth=%.2g' % (v24['dims'], v24['max_projector_orthogonality_error']))
    check('24/4 dims 和', v24['sum_matches'],
          '%d / %d' % (v24['block_sum'], v24['total_dim']))
    print('  [INFO] 24/4 全投影校验 %.2f s' % (time.monotonic() - t))

    t = time.monotonic()
    sym30 = make_sym(number_sector_basis(30, 6), 30, C30, n_sub=3)
    D = sym30.partition['total_dim']
    check('30/6 总维数 = C(30,6) = 593775', D == 593775, 'D=%d' % D)
    check('30/6 dims 和', sym30.partition['sum_matches'] and sym30.partition['block_sum'] == D,
          'dims=%s sum=%d' % (sym30.partition['dims'], sym30.partition['block_sum']))
    check('30/6 置换是合法排列',
          np.array_equal(np.sort(sym30.perm), np.arange(D)))
    nnz = D
    print('  [INFO] 30/6 轻量分块 %.2f s；投影矩阵若物化 ~%.1f MB (complex128+int32)'
          % (time.monotonic() - t, nnz * 24 / 1e6))

    if full_30_6:
        t = time.monotonic()
        m = 0
        P = sym30.projector(m)
        # 列支撑互不相交 ⇒ P†P 应严格对角；用稀疏 Gram 检查，避免 52 GiB 稠密化
        G = (P.conj().T @ P).tocsr()
        orth = float(np.max(np.abs(G.diagonal() - 1.0)))
        check('30/6 m=0 投影正交（稀疏 Gram）',
              G.nnz == sym30.dims[m] and orth < 1e-9,
              'nnz=%d dim=%d max|diag-1|=%.2g' % (G.nnz, sym30.dims[m], orth))
        print('  [INFO] 30/6 单个投影物化 %.2f s, nnz=%d'
              % (time.monotonic() - t, P.nnz))
        del P, G


def test_observables():
    section('3 · 竞争序：自然轨道占据与晶胞连通结构因子')
    n, ne = 24, 2
    basis = number_sector_basis(n, ne)
    rng = np.random.default_rng(20261118)
    v = rng.normal(size=len(basis)) + 1j * rng.normal(size=len(basis))
    v /= np.linalg.norm(v)
    t = time.monotonic()

    rho, bits, prob = one_body_density(basis, v, n)
    ref = spin_observables_basis(v, basis, n)['xy_corr'].T
    err = float(np.max(np.abs(rho - ref)))
    check('monomer rho 与 EL 观测量一致', err < 1e-12, 'max|Δrho|=%.3g' % err)
    check('rho 厄米且迹 = Np',
          float(np.max(np.abs(rho - rho.conj().T))) < 1e-12
          and abs(np.trace(rho).real - ne) < 1e-10,
          'trace=%.10f' % np.trace(rho).real)
    occ = natural_orbital_occupations(rho, ne)
    check('自然占据降序且最大占比 ≤ 1',
          np.all(np.diff(occ['occupations']) <= 1e-12)
          and 0 < occ['largest_fraction'] <= 1 + 1e-12,
          'lambda_max/Np=%.6f' % occ['largest_fraction'])

    sym = make_sym(number_sector_basis(n, ne), n, C24, n_sub=3)
    sf = cell_density_structure_factor(basis, v, n, C24,
                                       generator=sym.generator,
                                       n_sub=3, bits=bits, prob=prob)
    S = sf['structure_factor']
    nc = sym.nc
    check('S[0] = 0', abs(S[0]) < 1e-9, 'S0=%.3g' % S[0])
    check('结构因子为实数、非负（协方差二次型）',
          np.all(np.abs(S.imag) < 1e-12) and np.min(S) > -1e-9,
          'max S=%.6f' % np.max(S))
    check('Smax/Ncell 与定义一致',
          abs(sf['max_per_cell'] - max(S[1:]) / nc) < 1e-12,
          'Smax/Ncell=%.6f' % sf['max_per_cell'])

    # 独立逐点重算 cov 与 S_m（不复用被测实现的向量化公式）
    site_cells = np.arange(n) // 3
    numbers = np.zeros((len(basis), nc))
    for s in range(len(basis)):
        for i in range(n):
            numbers[s, site_cells[i]] += bits[s, i]
    mean_bf = np.array([sum(prob[s] * numbers[s, c] for s in range(len(basis)))
                        for c in range(nc)])
    cov_bf = np.zeros((nc, nc))
    for c in range(nc):
        for d in range(nc):
            cov_bf[c, d] = (sum(prob[s] * numbers[s, c] * numbers[s, d]
                                for s in range(len(basis))) - mean_bf[c] * mean_bf[d])
    cp, _, _, _ = cell_translation_perm(C24, sym.generator)
    cyc, i = [], 0
    while i not in cyc:
        cyc.append(i); i = int(cp[i])
    qpos = np.argsort(np.asarray(cyc))
    S_bf = []
    for m in range(nc):
        val = 0.0
        for c in range(nc):
            for d in range(nc):
                val += (np.exp(-2j * np.pi * m * qpos[c] / nc)
                        * cov_bf[c, d]
                        * np.exp(2j * np.pi * m * qpos[d] / nc))
        S_bf.append(float(val.real / nc))
    check('结构因子与逐点重算一致',
          np.max(np.abs(S - np.asarray(S_bf))) < 1e-9,
          'max|ΔS|=%.3g' % np.max(np.abs(S - np.asarray(S_bf))))

    co = competing_orders(basis, v, n, C24, ne, generator=sym.generator, n_sub=3)
    check('竞争序汇总无迹误差', abs(co['trace_error']) < 1e-10
          and co['natural_occupations']['largest_fraction'] > 0)

    # 平移本征态的每晶胞平均密度应严格均匀（= ne/nc）
    m = 3
    c = sym.project_to_block(v, m)
    psi_m = sym.reconstruct_block(c, m)
    rho_m, bits_m, prob_m = one_body_density(basis, psi_m, n)
    nm = np.zeros((len(basis), nc))
    for i in range(n):
        nm[:, site_cells[i]] += bits_m[:, i]
    mean_m = prob_m @ nm
    norm_m = float(np.vdot(psi_m, psi_m).real)   # 投影态未重新归一化
    expected = ne * norm_m / nc
    check('动量本征态晶胞密度均匀',
          np.max(np.abs(mean_m - expected)) < 1e-9
          and abs(mean_m.sum() - ne * norm_m) < 1e-9,
          'max|n_c - Np‖ψ‖²/nc|=%.3g' % np.max(np.abs(mean_m - expected)))
    print('  [INFO] 24/2 观测量构造耗时 %.2f s' % (time.monotonic() - t))


def test_twist_conventions():
    section('4 · 扭转规范：06 exp(+iℓ·θ) 与 EL exp(-iw·θ)')
    theta = (0.43, 0.71)
    windings = [(1, 0), (0, 1), (2, -1), (-1, 3)]
    js = [0.8 + 0.2j, -0.5 + 0.1j, 0.3 - 0.6j, 0.1 + 0.7j]
    pairs = [dict(i=2 * k, j=2 * k + 1, J=js[k], twist_winding=list(windings[k]))
             for k in range(len(windings))]

    # EL 路径必须传 w = -ℓ 才与 06 的 +ℓ 等价
    pairs_el_winding = []
    for p in pairs:
        q = dict(p)
        q['twist_winding'] = el_winding_from_06(p['twist_winding'])
        pairs_el_winding.append(q)
    out06 = twist_hoppings(pairs, theta, convention='06')
    outel = twist_hoppings(pairs_el_winding, theta, convention='el')
    rel = max(abs(a['J'] - b['J']) for a, b in zip(outel['pairs'], out06['pairs']))
    check("EL(w=-ℓ) 与 06(+ℓ) 给出相同复 J", rel < 1e-12, 'max|ΔJ|=%.3g' % rel)
    for k, w in enumerate(windings):
        p06 = winding_phase(w, theta, '06')
        pel = winding_phase(el_winding_from_06(w), theta, 'el')
        check('相位符号 ℓ=%s' % (w,), abs(p06 - pel) < 1e-12
              and abs(p06 - np.conj(winding_phase(w, theta, 'el'))) < 1e-12)
    check('2π 闭合',
          abs(winding_phase((2, -1), (0.43 + 2 * np.pi, 0.71), '06')
              - winding_phase((2, -1), theta, '06')) < 1e-10)

    # 与 EL 官方 twist_pairs 的正面对照（显式给出等价 EL 绕行）
    pairs_el = []
    for p in pairs:
        q = dict(p); q['twist_winding'] = el_winding_from_06(p['twist_winding'])
        pairs_el.append(q)
    el_official = twist_pairs(pairs_el,
                              positions=[[float(i), 0.0, 0.0] for i in range(8)],
                              periods=(4.0, 4.0), theta=theta)
    err = max(abs(a['J'] - b['J']) for a, b in
              zip(el_official['pairs'], out06['pairs']))
    check('与 topology.twist_pairs 官方实现一致', err < 1e-12,
          'max|ΔJ|=%.3g' % err)

    # 聚合复 J：不再乘相位
    agg = twist_hoppings(out06['pairs'], theta, convention='06', aggregated=True)
    err = max(abs(a['J'] - b['J']) for a, b in zip(agg['pairs'], out06['pairs']))
    check('聚合复 J 路径不改变耦合', err < 1e-12 and agg['aggregated'],
          'max|ΔJ|=%.3g' % err)

    # 边界规范 ↔ 均匀矢势规范往返
    n = 8
    frac = np.array([[i / n, 0.0] for i in range(n)])
    basis = number_sector_basis(n, 2)
    rng = np.random.default_rng(7)
    psi = rng.normal(size=len(basis)) + 1j * rng.normal(size=len(basis))
    psi /= np.linalg.norm(psi)
    D, Q = boundary_to_uniform(basis, frac, theta)
    Dinv, _ = boundary_to_uniform(basis, frac, theta, inverse=True)
    check('规范变换往返为恒等',
          np.linalg.norm(Dinv * D - 1) < 1e-12
          and np.linalg.norm(Dinv * (D * psi) - psi) < 1e-12,
          '|D†D-1|=%.3g' % np.max(np.abs(Dinv * D - 1)))
    H = ring_hamiltonian(n, basis)
    Hu = twist_uniform_hamiltonian(H, basis, frac, theta)
    check('规范变换保持厄米', np.max(np.abs(Hu - Hu.conj().T)) < 1e-12)
    check('均匀规范迹守恒',
          abs(np.sum(Hu.diagonal()) - np.sum(H.diagonal())) < 1e-9)
    sym8 = make_sym(basis, n, np.array([[8, 0], [0, 1]], np.int64), n_sub=1)
    res = decompose_twisted_state(sym8, psi, frac, Flux(tuple(np.asarray(theta, float))))
    w_u = res['weights']
    check('扭转动量分解在均匀规范内自洽',
          abs(np.sum(w_u) - 1) < 1e-9 and res['gauge'] == 'uniform vector potential'
          and len(w_u) == sym8.nc,
          'sum(w)=%.12f' % np.sum(w_u))


def test_shape_matching():
    section('5 · 形状配对：纵横比与最短绕行长度')
    # 取原胞使 C30 周期矢量恰为单位方环面，便于检验距离度量
    P = np.linalg.inv(C30.astype(float))
    g30 = torus_geometry(C30, P)
    g24 = torus_geometry(C24, P)
    check('C30 参考形状为正方', abs(g30['aspect'] - 1) < 1e-9
          and abs(g30['shortest']['length'] - 1) < 1e-9,
          'aspect=%.6f shortest=%.6f' % (g30['aspect'], g30['shortest']['length']))
    expected_area = 8.0 * abs(np.linalg.det(P))
    check('C24 周期矢量面积 = 8·|det P|', abs(g24['area'] - expected_area) < 1e-9
          and g24['n_cells'] == 8, 'area=%.6f expected=%.6f' % (g24['area'], expected_area))
    s01, parts = shape_mismatch(g30, g24)
    s10, _ = shape_mismatch(g24, g30)
    check('失配度量对称且非负', abs(s01 - s10) < 1e-12 and s01 >= 0
          and abs(parts['d_aspect'] - abs(np.log(g30['aspect'] / g24['aspect']))) < 1e-12,
          'score=%.6f d_aspect=%.6f d_shortest=%.6f' %
          (s01, parts['d_aspect'], parts['d_shortest']))
    cands = [C24, np.array([[2, -1], [2, 3]], np.int64),
             np.array([[1, -2], [4, 1]], np.int64)]
    ranked = match_torus_shapes(C30, P, cands, P)
    check('候选排序确定性', ranked['best']['index'] == ranked['ranked'][0]['index']
          and all(ranked['ranked'][k]['score'] <= ranked['ranked'][k + 1]['score']
                  for k in range(len(ranked['ranked']) - 1)),
          'scores=%s' % [round(r['score'], 5) for r in ranked['ranked']])
    conv = match_24_to_30(primitive=P, candidates=[C24])
    check('24→30 便捷入口可用', conv['best']['C'] == C24.tolist()
          and np.isfinite(conv['best']['score']))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--full-30-6', action='store_true',
                    help='物化 30/6 的 m=0 稀疏投影矩阵并记录残差/内存')
    args = ap.parse_args()

    print('numpy / scipy lattice symmetry selfcheck')
    test_translation_momentum()
    test_block_dimensions(full_30_6=args.full_30_6)
    test_observables()
    test_twist_conventions()
    test_shape_matching()

    print('\n== 汇总 ==')
    print('耗时 %.2f s，失败项 %d' % (time.monotonic() - T0, len(FAILED)))
    if FAILED:
        print('失败：' + ', '.join(FAILED))
        return 1
    print('ALL PASS')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
