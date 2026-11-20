# -*- coding: utf-8 -*-
"""静态位置无序（逐原子抖动）驱动工具 —— 实验 4 的几何与统计层。

职责边界
--------
- 只产生/记账**几何数据**：位移、回卷坐标、键绕行数、镜像原子集；不构造哈密顿量，
  不跑 ED / Chern。Peierls 扭转可直接把 ``pairs[*]['twist_winding']`` 交给
  ``topology.twist_pairs(winding_key='twist_winding')``，与洁净路径同一规范。
- 每个样本由**单个种子**确定；同一 seed 的位移对所有扭转点、所有键、所有镜像原子
  共用，杜绝“每个扭转点重新抽一次噪声”这种把无序误当统计误差的做法。
- 协方差采样接受实测协方差矩阵（µm²）；``sigma_in/sigma_out``（σ/a）只是硬件数据
  到位前的占位参数。σ 是**每个笛卡尔分量**的标准差，a 默认 8 µm。
- 刚性平移是零效应对照：整阵列同移一个矢量，键长/绕行数/能谱都不应改变。
- 统计层把结果分成 ``pass`` / ``physical_counterexample`` / ``numerical_inconclusive``，
  通过比例分母列全体已抽样样本，并给出未定样本造成的比例范围。

写入范围：本文件为新增独立模块，不修改任何既有 manybody 文件。
"""
from __future__ import annotations

import copy

import numpy as np

__all__ = [
    'SIGMA_GRID_fractions', 'sigma_grid_um', 'default_seeds',
    'jitter_displacements', 'bond_displacements', 'wrap_and_wind',
    'distortion_images', 'build_disordered_calib', 'sampler_from_seeds',
    'binom_ci', 'classify_sample', 'sample_stats',
    'STATUS_PASS', 'STATUS_PHYSICAL', 'STATUS_INCONCLUSIVE',
]

#: 交接方案首批灵敏度扫描用的 σ/a（σ 为面内每分量标准差，a=8 µm）。
SIGMA_GRID_fractions = (0.0, 0.005, 0.01, 0.02, 0.04)

STATUS_PASS = 'pass'
STATUS_PHYSICAL = 'physical_counterexample'
STATUS_INCONCLUSIVE = 'numerical_inconclusive'

_DEFAULT_THRESHOLDS = {
    # R = max(E1-E0) / min(E2-E1)；R<1 表示“低两态保持隔离”。
    'max_R': 1.0,
    # 最小中性隔离隙的绝对下限，单位与调用方的能量单位一致（Jref 或 MHz）。
    'min_gap_floor': 1e-3,
    # 相邻扭转点子空间最小重叠下限；低于此值视为数值未定。
    'min_overlap': 1e-3,
    # 网格复核后的目标陈数。
    'chern_target': -1.0,
    # 陈数取整容差。
    'chern_tol': 0.15,
}


# ---------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------
def sigma_grid_um(a_um=8.0, fractions=SIGMA_GRID_fractions):
    """σ/a 分数 → 绝对标准差（µm），便于把交接方案表格转成采样参数。"""
    a = float(a_um)
    if not np.isfinite(a) or a <= 0:
        raise ValueError('sigma_grid_um: a_um 须为正有限数')
    return np.asarray(tuple(fractions), float) * a


def default_seeds(base_seed=0, n=12):
    """预定义的种子表；“要估算通过比例，须对预先确定的一组种子统一施加诊断”。"""
    n = int(n)
    if n < 1:
        raise ValueError('default_seeds: n 须 >= 1')
    return [int(base_seed) + i for i in range(n)]


def _as_positions(positions):
    pts = np.asarray(positions, float)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError('positions 须是 (N,3) 的点云（µm），收到 %r' % (pts.shape,))
    if pts.shape[0] == 0:
        raise ValueError('positions 不能为空')
    if not np.all(np.isfinite(pts)):
        raise ValueError('positions 含非有限值')
    return pts


def _as_periods(periods_um):
    L = np.asarray(periods_um, float).reshape(-1)
    if L.size != 2 or not np.all(np.isfinite(L)) or np.any(L <= 0):
        raise ValueError('periods_um 须为两个正数 (Lx,Ly)')
    return L


def _mother_indices(n, mother_of):
    if mother_of is None:
        return np.arange(n)
    m = np.asarray(mother_of, int).reshape(-1)
    if m.size != n or np.any(m < 0) or np.any(m >= n):
        raise ValueError('mother_of 须为长度 %d、取值在 [0,%d) 的索引表' % (n, n))
    return m


def _covariance_matrix(cov, n_atoms, seed, sigma_in, sigma_out, a_um):
    """返回 (3x3 协方差, 分解因子 fac)，cov = fac @ fac.T。"""
    if cov is None:
        sxy = float(sigma_in) * a_um
        sz = float(sigma_out) * a_um
        if not np.isfinite(sxy) or sxy < 0 or not np.isfinite(sz) or sz < 0:
            raise ValueError('sigma_in/sigma_out 须为非负有限的 σ/a 分数')
        cov = np.diag([sxy ** 2, sxy ** 2, sz ** 2])
    else:
        cov = np.asarray(cov, float)
        if cov.shape != (3, 3) or not np.all(np.isfinite(cov)):
            raise ValueError('covariance 须为有限 3x3 矩阵（µm²）')
        if not np.allclose(cov, cov.T, atol=1e-12):
            raise ValueError('covariance 须对称')
    vals, vecs = np.linalg.eigh(cov)
    if vals.min() < -1e-9:
        raise ValueError('covariance 非半正定（最小本征值 %.3g）' % vals.min())
    vals = np.clip(vals, 0.0, None)
    fac = vecs @ np.diag(np.sqrt(vals))
    return cov, fac


# ---------------------------------------------------------------------
# 一、单样本几何
# ---------------------------------------------------------------------
def jitter_displacements(n_atoms, *, seed=0, sigma_in=0.0, sigma_out=0.0,
                         a_um=8.0, covariance=None, rigid_shift=None):
    """单个种子 → 每原子一次三维位移抽样（所有扭转点共用这一套坐标）。

    参数
    ----
    n_atoms : int
        母亲站点数（镜像原子不单独抽样，见 ``distortion_images``）。
    seed : int
        随机种子；同一 seed 永远给出同一位移数组。
    sigma_in, sigma_out : float
        面内（x、y 各分量）/ 面外（z）标准差，单位为 σ/a 的**分数**；
        绝对标准差 = sigma * a_um。默认 sigma_out=0（先做纯面内抖动）。
    a_um : float
        晶格常数基线，默认 8 µm。
    covariance : array_like (3,3) | None
        实测协方差矩阵，**绝对单位 µm²**；给定时覆盖 sigma_* 参数，
        可编码面内/面外差异与相关性。必须对称半正定。
    rigid_shift : None | True | array_like(3)
        整阵列刚性平移向量（µm）。``True`` 表示从同一分布再抽一个**共用**矢量，
        用作零效应对照；None 表示不加。

    返回
    ----
    dict: ``displacements`` (n,3)、``seed``、``covariance_um2``、``fac``、
          ``rigid_shift`` 与参数回执。
    """
    n = int(n_atoms)
    if n < 1:
        raise ValueError('jitter_displacements: n_atoms 须 >= 1')
    a = float(a_um)
    if not np.isfinite(a) or a <= 0:
        raise ValueError('jitter_displacements: a_um 须为正有限数')
    cov, fac = _covariance_matrix(covariance, n, seed, sigma_in, sigma_out, a)
    rng = np.random.default_rng(int(seed))
    z = rng.standard_normal((n, 3))
    disp = z @ fac.T                       # N(0, cov)，零协方差时精确为 0

    shift = None
    if rigid_shift is not None:
        if rigid_shift is True:
            shift = rng.standard_normal(3) @ fac.T
        else:
            shift = np.asarray(rigid_shift, float).reshape(-1)
            if shift.size != 3 or not np.all(np.isfinite(shift)):
                raise ValueError('rigid_shift 须为有限三维矢量或 True')
        disp = disp + shift[None, :]

    return {
        'displacements': disp, 'n_atoms': n, 'seed': int(seed),
        'sigma_in': float(sigma_in), 'sigma_out': float(sigma_out), 'a_um': a,
        'covariance_um2': cov, 'fac': fac,
        'rigid_shift': None if shift is None else np.asarray(shift, float),
        'covariance_from_measurements': covariance is not None,
    }


def bond_displacements(pairs, displacements, mother_of=None):
    """逐键回执：每条键两端使用的位移取自**同一原子位移表**（相连键共享）。"""
    pairs = list(pairs)
    disp = np.asarray(displacements, float)
    if disp.ndim != 2 or disp.shape[1] != 3:
        raise ValueError('displacements 须为 (N,3)')
    idx = _mother_indices(disp.shape[0], mother_of)
    eff = disp[idx]
    out = []
    for p in pairs:
        i, j = int(p['i']), int(p['j'])
        if not (0 <= i < len(eff) and 0 <= j < len(eff)):
            raise ValueError('pair 下标越界：%r' % ((i, j),))
        out.append({'i': i, 'j': j, 'disp_i': eff[i].copy(),
                    'disp_j': eff[j].copy()})
    return out


def wrap_and_wind(positions, displacements, periods_um, *, pairs=None,
                  mother_of=None, wrap=True):
    """施加位移、跨超胞边界回卷，并重算每条键的绕行数。

    约定与 ``assemble.geometry(..., return_winding=True)`` 一致：
    ``w = round((r_j - r_i)/L)``，最短像 ``d = (r_j - r_i) - w*L``。无序把原子
    推出边界时会改变 w，因此必须从**畸变后的坐标**重算，不能沿用洁净表的绕行数。

    ⚠ 绕行数在**未回卷**的 ``raw = pos + disp`` 上求，而不是回卷到 [0,L) 后的坐标：
    后者依赖超胞原点选取，整阵列刚性平移会改变 w 标签（虽物理键相同），从而污染
    零效应对照。用 raw 差值则刚性平移在 ``raw_j - raw_i`` 中精确抵消，w 与键长都不变；
    回卷坐标只是存储用的规范（``cell_shift`` 记录原点偏移）。

    镜像原子（``mother_of``）复用母亲位移；周期取整个无序超胞。
    """
    pos = _as_positions(positions)
    disp = np.asarray(displacements, float)
    if disp.shape != pos.shape:
        raise ValueError('displacements 形状须与 positions 一致 %r' % (pos.shape,))
    L = _as_periods(periods_um)
    idx = _mother_indices(len(pos), mother_of)
    eff = disp[idx]                       # 镜像原子复用母亲位移

    raw = pos + eff
    cell_shift = np.zeros((len(pos), 2), int)
    wrapped = raw.copy()
    if wrap:
        cell_shift = np.floor(raw[:, :2] / L).astype(int)
        wrapped[:, :2] = raw[:, :2] - cell_shift * L

    windings, bond_lengths = [], []
    for rec in bond_displacements(pairs or [], disp, mother_of=mother_of):
        i, j = rec['i'], rec['j']
        d = raw[j] - raw[i]                  # 未回卷差值：刚性平移在此抵消
        w = np.rint(d[:2] / L).astype(int)
        dmin = d.copy()
        dmin[:2] = d[:2] - w * L
        windings.append([int(w[0]), int(w[1])])
        bond_lengths.append(float(np.linalg.norm(dmin)))

    return {
        'positions': wrapped, 'raw_positions': raw,
        'effective_displacements': eff, 'cell_shift': cell_shift,
        'windings': windings, 'bond_lengths': np.asarray(bond_lengths, float),
        'periods_um': L, 'wrapped': bool(wrap),
        'min_bond_length': (float(np.min(bond_lengths)) if bond_lengths else None),
    }


def distortion_images(positions, displacements, periods_um, *, image_range=1,
                      mother_of=None):
    """枚举畸变镜像：每个超胞平移像（ ix,iy ∈ [-k,k]²）复用母亲位移。

    返回 ``images`` 列表，每项含 ``site``（原站点下标）、``mother``（位移来源）、
    ``cell``、``pos``（含平移的坐标）、``disp``（与母亲相同的位移副本）。
    """
    pos = _as_positions(positions)
    disp = np.asarray(displacements, float)
    if disp.shape != pos.shape:
        raise ValueError('displacements 形状须与 positions 一致')
    L = _as_periods(periods_um)
    k = int(image_range)
    if k < 0:
        raise ValueError('image_range 须 >= 0')
    idx = _mother_indices(len(pos), mother_of)
    images = []
    for site in range(len(pos)):
        mother = int(idx[site])
        for ix in range(-k, k + 1):
            for iy in range(-k, k + 1):
                images.append({
                    'site': site, 'mother': mother, 'cell': (ix, iy),
                    'pos': [float(pos[site, 0] + ix * L[0]),
                            float(pos[site, 1] + iy * L[1]),
                            float(pos[site, 2])],
                    'disp': disp[mother].copy(),
                })
    return {'images': images, 'n_images': len(images), 'image_range': k,
            'periods_um': L, 'n_sites': len(pos)}


def build_disordered_calib(calib, *, seed=0, sigma_in=0.0, sigma_out=0.0,
                           a_um=8.0, covariance=None, rigid_shift=None,
                           periods_um=None, mother_of=None,
                           winding_key='twist_winding'):
    """把一个 EL calib 变成“单种子静态无序”calib（原子坐标写回 + 绕行数记账）。

    不修改入参：返回深拷贝。若给 ``periods_um``，则按 calib 的 pairs 逐条重算
    winding 并写到 ``pair[winding_key]``，供 ``topology.twist_pairs`` 直接使用；
    若 pairs 本身带绕行数，显式记账优先于几何推断（与 topology 的约定相同）。
    """
    if not isinstance(calib, dict) or 'atoms' not in calib:
        raise ValueError('calib 须为含 atoms 的 dict')
    atoms = calib['atoms']
    pos = _as_positions([a['pos'] for a in atoms])
    n = len(atoms)
    jr = jitter_displacements(n, seed=seed, sigma_in=sigma_in, sigma_out=sigma_out,
                              a_um=a_um, covariance=covariance,
                              rigid_shift=rigid_shift)
    pairs = calib.get('pairs') or []
    ww = wrap_and_wind(pos, jr['displacements'], periods_um, pairs=pairs,
                       mother_of=mother_of) if periods_um is not None else None

    out = copy.deepcopy(calib)
    final_pos = ww['positions'] if ww is not None else pos + jr['displacements']
    for i, atom in enumerate(out['atoms']):
        atom['pos'] = [float(x) for x in final_pos[i]]
    if ww is not None and pairs:
        for k, pair in enumerate(out.get('pairs', [])):
            pair[winding_key] = ww['windings'][k]
    out['static_disorder'] = {
        'seed': int(seed), 'sigma_in': float(sigma_in),
        'sigma_out': float(sigma_out), 'a_um': float(a_um),
        'covariance_um2': jr['covariance_um2'],
        'displacements': jr['displacements'],
        'rigid_shift': (None if jr['rigid_shift'] is None
                        else np.asarray(jr['rigid_shift'], float)),
        'periods_um': None if ww is None else ww['periods_um'],
        'windings': None if ww is None else ww['windings'],
        # 回卷坐标（atoms[*].pos）是存储规范；绕行数按未回卷 raw 坐标记账，
        # 二者在跨边界后不等价。下游扭转必须用显式 twist_winding，不能用
        # geometry(回卷坐标) 反推，否则刚性平移就不再零效应。
        'raw_positions': None if ww is None else ww['raw_positions'],
        'convention': 'one seed -> one coordinate set shared by all twists',
    }
    return out


def sampler_from_seeds(calib, seeds, **kwargs):
    """把种子表包成 ``run_ensemble`` 可用的 ``sampler(rng) -> calib``。

    忽略传入的 rng：每次调用消费一个**预定种子**，保证一个种子只对应一套三维
    坐标；该 calib 随后被所有扭转点复用。这样误差按种子而非扭转点统计。
    """
    seeds = tuple(int(s) for s in seeds)
    it = iter(seeds)

    def sampler(rng=None):
        try:
            seed = next(it)
        except StopIteration:
            raise StopIteration('种子表已用尽') from None
        return build_disordered_calib(calib, seed=seed, **kwargs)

    sampler.seeds = list(seeds)
    return sampler


# ---------------------------------------------------------------------
# 二、样本统计
# ---------------------------------------------------------------------
def binom_ci(k, n, *, confidence=0.95, method='wilson'):
    """通过比例的二项置信区间。

    ``method='wilson'``（默认，小样本/k=0 或 n 时也稳健）或 ``'clopper_pearson'``
    （精确区间，需 scipy）。返回 ``low/high`` 已截断到 [0,1]。
    """
    k, n = int(k), int(n)
    if n < 1 or k < 0 or k > n:
        raise ValueError('binom_ci: 须满足 0 <= k <= n 且 n >= 1')
    c = float(confidence)
    if not (0 < c < 1):
        raise ValueError('binom_ci: confidence 须在 (0,1)')
    p = k / n
    method = str(method).lower()
    if method == 'wilson':
        try:
            from scipy.stats import norm
            z = float(norm.ppf(1.0 - (1.0 - c) / 2.0))
        except ImportError:                                   # 无 scipy 时用 95% 常量
            if abs(c - 0.95) > 1e-9:
                raise ValueError('无 scipy 时仅支持 confidence=0.95') from None
            z = 1.959963984540054
        den = 1.0 + z * z / n
        center = (p + z * z / (2.0 * n)) / den
        half = z * np.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / den
        low, high = center - half, center + half
    elif method == 'clopper_pearson':
        try:
            from scipy.stats import beta
        except ImportError as exc:
            raise ImportError('clopper_pearson 需要 scipy') from exc
        a = (1.0 - c) / 2.0
        low = 0.0 if k == 0 else float(beta.ppf(a, k, n - k + 1))
        high = 1.0 if k == n else float(beta.ppf(1.0 - a, k + 1, n - k))
    else:
        raise ValueError('binom_ci: 未知 method=%r' % method)
    low, high = float(np.clip(low, 0.0, 1.0)), float(np.clip(high, 0.0, 1.0))
    return {'k': k, 'n': n, 'p_hat': float(p), 'low': low, 'high': high,
            'ci': (low, high), 'confidence': c, 'method': method}


def classify_sample(diag, thresholds=None):
    """单样本分类：成功 / 物理反例 / 数值未定。

    ``diag`` 推荐键：``delta_c``（加减粒子隙）、``min_neutral_gap``
    （min over twists of E2−E1）、``R``（max(E1−E0)/min(E2−E1)）、
    ``chern_refined``（网格复核陈数）、``min_overlap``（相邻子空间最小重叠）、
    ``converged``（本征/MPS 求解是否收敛）。全部数值须为有限值。

    判据顺序（先排除数值未定，再谈物理）：
    1. 缺字段 / 未收敛 / min_overlap 过小 / 无网格复核陈数 → 数值未定；
    2. R < max_R 且 min_neutral_gap > min_gap_floor 且 chern_refined 取整为目标
       → pass；
    3. 其余（已收敛且有复核陈数）→ physical_counterexample。
    """
    th = dict(_DEFAULT_THRESHOLDS)
    if thresholds:
        th.update(thresholds)
    need = ('delta_c', 'min_neutral_gap', 'R', 'chern_refined', 'min_overlap')
    missing = [key for key in need if diag.get(key) is None]
    reasons = []
    if missing:
        reasons.append('缺字段:' + ','.join(missing))
    for key in ('delta_c', 'min_neutral_gap', 'R', 'min_overlap', 'chern_refined'):
        val = diag.get(key)
        if val is not None and not np.isfinite(float(val)):
            reasons.append('%s 非有限' % key)
    if diag.get('converged') is False:
        reasons.append('求解未收敛')
    ov = diag.get('min_overlap')
    if ov is not None and np.isfinite(float(ov)) and float(ov) < th['min_overlap']:
        reasons.append('子空间重叠 %.3g < %.3g' % (float(ov), th['min_overlap']))
    if not reasons:
        g, R, ch = (float(diag['min_neutral_gap']), float(diag['R']),
                    float(diag['chern_refined']))
        bad = []
        if not (g > th['min_gap_floor']):
            bad.append('min_gap=%.4g <= floor=%.4g' % (g, th['min_gap_floor']))
        if not (R < th['max_R']):
            bad.append('R=%.4g >= %.4g' % (R, th['max_R']))
        if abs(ch - th['chern_target']) > th['chern_tol']:
            bad.append('C=%.3f != %.3f' % (ch, th['chern_target']))
        if not bad:
            return {'status': STATUS_PASS, 'reason': '低两态隔离且网格复核 C 达标',
                    'failed_criteria': []}
        return {'status': STATUS_PHYSICAL, 'reason': '已收敛的明确反例：' + '; '.join(bad),
                'failed_criteria': bad}
    return {'status': STATUS_INCONCLUSIVE, 'reason': '数值未定：' + '; '.join(reasons),
            'failed_criteria': reasons}


def sample_stats(records, *, confidence=0.95,
                 quantiles=(0.05, 0.25, 0.5, 0.75, 0.95), thresholds=None):
    """一批样本的容差曲线汇总（每个 σ 调用一次）。

    ``records`` 每项可已含 ``status``，也可只给 ``classify_sample`` 的 diag 字段
    （会自动分类）。返回：
    - ``metrics``：Δc / min_neutral_gap / R 的有限值个数、中位数与分位数；
    - ``counts``：pass / physical / inconclusive / total；
    - ``pass_ratio`` 与 ``pass_ci``：分母为全体已抽样样本；
    - ``pass_ratio_range``：未定样本全算失败/全算成功时的比例区间；
    - ``failures``：逐样本失败原因（供审计）。
    """
    records = list(records)
    if not records:
        raise ValueError('sample_stats: records 不能为空')
    th = dict(_DEFAULT_THRESHOLDS)
    if thresholds:
        th.update(thresholds)
    qs = np.asarray(tuple(quantiles), float)
    if np.any(qs < 0) or np.any(qs > 1):
        raise ValueError('quantiles 须在 [0,1]')
    metrics = {}
    for key in ('delta_c', 'min_neutral_gap', 'R'):
        vals = np.asarray([float(r[key]) for r in records
                           if r.get(key) is not None and np.isfinite(float(r[key]))],
                          float)
        if vals.size:
            q = np.quantile(vals, qs)
            stat = {'n': int(vals.size), 'median': float(np.median(vals)),
                    'min': float(vals.min()), 'max': float(vals.max()),
                    'quantiles': {('q%.3g' % qq): float(vv) for qq, vv in zip(qs, q)}}
        else:
            stat = {'n': 0, 'median': None, 'min': None, 'max': None,
                    'quantiles': {}}
        metrics[key] = stat

    counts = {STATUS_PASS: 0, STATUS_PHYSICAL: 0, STATUS_INCONCLUSIVE: 0}
    failures = []
    for i, r in enumerate(records):
        label = r.get('status')
        if label not in counts:
            c = classify_sample(r, thresholds=th)
            label, reason = c['status'], c['reason']
        else:
            reason = r.get('reason', '')
        counts[label] += 1
        if label != STATUS_PASS:
            failures.append({'sample_id': r.get('sample_id', i),
                             'seed': r.get('seed'), 'status': label,
                             'reason': reason})
    n = len(records)
    k = counts[STATUS_PASS]
    n_inc = counts[STATUS_INCONCLUSIVE]
    return {
        'n_samples': n, 'metrics': metrics, 'counts': counts,
        'pass_ratio': k / n,
        'pass_ci': binom_ci(k, n, confidence=confidence),
        'pass_ratio_range': (k / n, (k + n_inc) / n),
        'failures': failures,
        'thresholds': th,
    }
