# -*- coding: utf-8 -*-
"""TN 初态：三轴对称的 **chirped 高斯混合**。

接口
----
``build(pot, T_K, tol, box_um)`` → :class:`Head`

* ``pot``：任何带 ``V(x, y, z)`` 的势（``GaussianBeam`` / ``CallablePotential``）。
* ``T_K``：Gibbs 温度。
* ``tol``：**唯一数值旋钮**（每个轴的高斯混合 L1 误差上限）。
* ``box_um``：轴向解域（``sigma`` 随解域对数发散，必须声明）。

三个轴走**同一个循环**，每轴的分量数由该轴实测非谐度导出
（``N_a = ceil(sqrt(eta_a/tol))``，谐振轴自动 1 个）。代码里没有"轴向/径向"分支。

为什么每个分量带二次相位（chirp）
----------------------------------
热态的动量边缘宽度 ``sigma_k = sqrt(m kT)/hbar`` 与位置宽度**无关**。纯高斯的
最小不确定度给 ``sigma_k = 1/(2 sigma_x)``，通常远小于热值（蓝线：0.54 vs 25.7）。
给分量加二次相位 ``exp(i a (x-d)^2)`` 可把动量宽度抬到任意大而不动位置宽度：

    sigma_k^2 = 1/(4 s^2) + 4 a^2 s^2      =>   a = sqrt((sigma_k^2 - 1/(4s^2)) / (4 s^2))

于是**同一个分量的位置边缘与动量边缘同时精确**。多分量线性叠加后，
两条边缘都精确（这就是必须用系综、而不是把分量相干相加的原因：
相干相加会引入交叉项，位置边缘就不再是 sum(w|G|^2)）。

每条轨迹一个纯高斯 ⇒ MPS 秩 1，成本 ``O(N)``；轨迹数 = ``prod(N_a)``
（蓝线 37，而旧 ``el_table(n_mom=8)`` 是 296）。

已知边界
--------
* 张量积：不表示 ``sigma_r(z)`` 关联（``w(z)`` 效应）。要补见
  ``TN深度实现方案.md`` 的 P3。
* ``sigma`` 随解域对数发散，没有收敛值，必须按盒子声明。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product

import numpy as np
from scipy.optimize import nnls

from . import head_general as _hg

__all__ = ["Comp", "Head", "build", "chirp_for"]

H_PLANCK = _hg.H
HBAR = _hg.HBAR
KB = _hg.KB
M_KG = _hg.M_KG
KIN = _hg.KIN


@dataclass
class Comp:
    """一个 chirped 高斯分量（≡ 一条纯态轨迹的一个轴因子）。"""
    d: float          # 中心（um）
    s: float          # 位置宽度（um，密度标准差）
    a: float          # 二次相位系数（rad/um^2）
    w: float          # 权重（每轴内归一）

    def psi(self, x, sign=1):
        """该分量的复波函数（未归一，归一化由调用方按网格做）。

        ``sign`` 给二次相位的符号：轨迹按 ``+a`` / ``-a`` 成对生成，使
        系综平均的对称化 <xp> 严格为 0（热态 Wigner 是圆的，没有 x-p 关联）。
        """
        dx = np.asarray(x, float) - self.d
        return np.exp(-dx ** 2 / (4.0 * self.s ** 2)
                      + 1j * (sign * self.a) * dx ** 2)


@dataclass
class Head:
    axes: list                    # list[list[Comp]]，长度 3
    sigma_k: float                # rad/um，三轴相同（自由粒子动量边际与势无关）
    T_K: float
    tol: float
    box_um: tuple
    certificates: dict = field(default_factory=dict)

    # -- 元信息 --------------------------------------------------------
    @property
    def n_axis(self):
        return [len(a) for a in self.axes]

    def sigma(self):
        """混合态的位置边缘标准差（解析，不依赖网格）。"""
        out = []
        for comps in self.axes:
            w = np.array([c.w for c in comps])
            w = w / w.sum()
            m = float(w @ np.array([c.d for c in comps]))
            var = float(w @ (np.array([c.s for c in comps]) ** 2)
                        + w @ (np.array([c.d for c in comps]) ** 2) - m ** 2)
            out.append(np.sqrt(max(var, 0.0)))
        return np.array(out)

    # -- 轨迹 ----------------------------------------------------------
    def _cdf(self, a):
        w = np.array([c.w for c in self.axes[a]])
        return np.cumsum(w / w.sum())

    def sample_params(self, n_traj=800, seed=0):
        """准蒙特卡洛抽样出 ``(sigma, centre, k0, weight)``，三轴对称。

        每条轨迹 = 一个**纯高斯波包**：位置中心 ``d`` 与宽度 ``s`` 来自该轴的
        混合分量，动量中心 ``k`` 从 ``N(0, sigma_k^2 - 1/(4 s^2))`` 抽（``±k``
        成对，故 ``<k> = 0``）。于是

            系综动量方差 = Var(k) + 1/(4 s^2) = sigma_k^2   （精确）

        这一点很关键：**不能**用二次相位（chirp）去加宽单条波包的动量——
        那样每条的平均动量仍为 0，而回俘获的锐判据 ``k^2 kc < depth`` 用的是
        每条的平均 k，会把全部原子误判为俘获（实测 RR 偏高 0.3）。
        """
        from scipy.special import ndtri
        N = int(n_traj)
        bases = (2, 3, 5)
        mom_bases = (7, 11, 13)
        cdfs = [np.cumsum([c.w for c in self.axes[a]]
                          / np.sum([c.w for c in self.axes[a]]))
                for a in range(3)]
        out = []
        for i in range(N):
            sig, cen, k0 = [], [], []
            sign = 1.0 if (i % 2 == 0) else -1.0
            for a in range(3):
                u = _vdc(i + 1 + int(seed), bases[a])
                k = min(int(np.searchsorted(cdfs[a], u)),
                        len(self.axes[a]) - 1)
                c = self.axes[a][k]
                sig.append(c.s)
                cen.append(c.d)
                um = _vdc((i // 2) + 1 + int(seed), mom_bases[a])
                z = float(ndtri(min(max(um, 1e-9), 1 - 1e-9)))
                var_k = max(self.sigma_k ** 2 - 1.0 / (4.0 * c.s ** 2), 0.0)
                k0.append(sign * z * np.sqrt(var_k))
            out.append((sig, cen, k0, 1.0 / N))
        return out

    def trajectories(self, x, n_traj=None, seed=0):
        """逐条给出 ``(cores, weight)``。

        默认是**三轴笛卡尔积**（``prod(N_a)`` 条）：精确、无抽样噪声，边缘
        分布逐点等于各轴混合。给 ``n_traj`` 时改用 van der Corput 准蒙特
        卡洛抽样（条数可控，但边缘有 ~1% 的抽样误差，N=800 仍未完全收敛）。

        每条是 chirped 纯高斯 ⇒ MPS 秩 1。
        """
        xs = [np.asarray(v, float) for v in x]
        dxs = [float(v[1] - v[0]) for v in xs]
        # 每条轨迹**单独**归一（|c.psi|^2 的积分是 sqrt(2 pi) s，不是 1）
        unit = []
        for a in range(3):
            unit.append([1.0 / np.sqrt(max(float(np.sum(
                np.abs(c.psi(xs[a], 1)) ** 2) * dxs[a]), 1e-300))
                for c in self.axes[a]])
        cvec = np.zeros(1, complex)
        cvec[0] = 1.0
        ccore = cvec.reshape(1, 1, 1)
        if n_traj is None:
            total = int(np.prod(self.n_axis))
            for combo in product(*[range(n) for n in self.n_axis]):
                w = 1.0
                for a in range(3):
                    w *= self.axes[a][combo[a]].w
                for sign in (1, -1):
                    cores = []
                    for a in range(3):
                        c = self.axes[a][combo[a]]
                        v = c.psi(xs[a], sign) * unit[a][combo[a]]
                        cores.append(v.reshape(1, -1, 1).astype(complex))
                    yield cores + [ccore], 0.5 * w / 1.0
            return
        N = int(n_traj)
        bases = (2, 3, 5)
        cdfs = [np.cumsum([c.w for c in self.axes[a]]
                          / np.sum([c.w for c in self.axes[a]]))
                for a in range(3)]
        for i in range(N):
            cores = []
            for a in range(3):
                u = _vdc(i + 1 + int(seed), bases[a])
                k = min(int(np.searchsorted(cdfs[a], u)),
                        len(self.axes[a]) - 1)
                c = self.axes[a][k]
                sign = 1 if ((i // 2) % 2 == 0) else -1
                v = c.psi(xs[a], sign) * unit[a][k]
                cores.append(v.reshape(1, -1, 1).astype(complex))
            yield cores + [ccore], 1.0 / N

    @property
    def n_traj(self):
        return 2 * int(np.prod(self.n_axis))


def _vdc(n, base):
    """van der Corput 基 ``base`` 的 radical inverse（低差异序列）。"""
    v, den = 0.0, 1.0
    while n > 0:
        n, r = divmod(n, base)
        den *= base
        v += r / den
    return v


# ----------------------------------------------------------------------
def chirp_for(s, sigma_k):
    """使 chirped 高斯的动量宽度等于 ``sigma_k`` 的二次相位系数。

    ``sigma_k^2 = 1/(4 s^2) + 4 a^2 s^2``。若目标已小于该宽度能给出的下限
    （``sigma_x`` 太宽），返回 0 并**不给**虚假的窄动量——那说明该轴的位置
    宽度与热动量不相容，属于参数问题，由调用方的报告暴露。
    """
    base = 1.0 / (4.0 * float(s) ** 2)
    tgt = float(sigma_k) ** 2
    if tgt <= base:
        return 0.0
    return float(np.sqrt((tgt - base) / (4.0 * float(s) ** 2)))


def _gauss1d(x, c, w):
    return np.exp(-(x - c) ** 2 / (2.0 * w ** 2)) / (np.sqrt(2 * np.pi) * w)


def fit_1d(s, dens, tol, n_max=64, n_widths=9, n_pos=81):
    """一维密度 → 高斯混合，用 **OMP**（正交匹配追踪）选分量。

    OMP 每步取与当前残差最相关的字典列，再在已选集合上做非负最小二乘，
    因此 L1 **单调下降**；``n`` 取第一个使 L1 ≤ tol 的值。这比"取 nnls 系数
    最大的前 k 个"可靠——后者会选到一堆相邻重叠的列，组合效果反而不如单个
    宽高斯。
    """
    s = np.asarray(s, float)
    dens = np.asarray(dens, float)
    ds = s[1] - s[0]
    ref = dens / max(np.sum(dens) * ds, 1e-300)
    sig = float(np.sqrt(np.sum(ref * s ** 2) * ds))
    widths = sig * np.linspace(0.45, 2.2, int(n_widths))
    centres = np.linspace(-3.2 * sig, 3.2 * sig, int(n_pos))
    cols, info = [], []
    for w in widths:
        for c in centres:
            cols.append(_gauss1d(s, c, w))
            info.append((float(c), float(w)))
    A = np.asarray(cols).T
    n_dict = A.shape[1]
    AtA = A.T @ A
    Atr = A.T @ ref
    chosen = []
    best = None
    for k in range(min(int(n_max), n_dict)):
        # 与残差的相关系数：AtA[:, chosen] @ c 已含已选列，用解析更新
        if not chosen:
            corr = Atr.copy()
        else:
            corr = Atr - AtA[:, chosen] @ best[1]
        corr[chosen] = -np.inf
        j = int(np.argmax(corr))
        chosen.append(j)
        c2, _ = nnls(A[:, chosen], ref)
        model = A[:, chosen] @ c2
        l1 = float(np.sum(np.abs(model - ref)) * ds)
        best = (list(chosen), c2, model, l1)
        if l1 <= float(tol):
            break
    sub, c2, model, l1 = best
    comps = [(float(info[i][0]), float(info[i][1]), float(c))
             for i, c in zip(sub, c2) if c > 1e-14]
    ws = np.array([c[2] for c in comps])
    ws = ws / ws.sum()
    comps = [(d, w, float(x)) for (d, w, _), x in zip(comps, ws)]
    sigma = float(np.sqrt(np.sum(model * s ** 2) * ds))
    return dict(comps=comps, n=len(comps), l1=l1, sigma_um=sigma)


def _axis_comps(pot, axis, T_K, tol, box_um, npts, sigma_k):
    """单轴：精确 1D Gibbs → 自写高斯混合拟合 → 每分量 chirp。三轴共用。"""
    st = _hg.thermal_1d(pot, axis, box_um=box_um, npts=npts, T_K=T_K)
    fit = fit_1d(st["s"], st["dens"], tol)
    comps = [Comp(d=float(d), s=float(wd), a=chirp_for(wd, sigma_k), w=float(wt))
             for (d, wd, wt) in fit["comps"]]
    return comps, dict(sigma_um=float(st["sigma"]),
                       sigma_k=float(sigma_k),
                       n=int(fit["n"]), l1=float(fit["l1"]),
                       n_bound=int(st["n_bound"]),
                       tail=float(st["tail"]),
                       fit_sigma_um=float(fit["sigma_um"]))


_CACHE = {}


def build(pot, T_K=3.6967767434511654e-06, tol=1e-4,
          box_um=(4.0, 4.0, 4.0), npts=4096):
    """三轴对称地构造初态。``tol`` 是唯一数值旋钮。

    结果按 (势参数, T, tol, box) 缓存：OMP 拟合每轴 ~10 s，同一装置重复
    run 时不该重算。
    """
    key = (type(pot).__name__,
           tuple(sorted((k, float(v)) for k, v in
                        dict(getattr(pot, "__dict__", {})).items()
                        if isinstance(v, (int, float)))),
           float(T_K), float(tol), tuple(float(v) for v in box_um),
           int(npts))
    if key in _CACHE:
        return _CACHE[key]
    tol = float(tol)
    if not (0.0 < tol < 1.0):
        raise ValueError("[tn.head] tol 须在 (0,1) 内，得到 %r" % (tol,))
    box = tuple(float(v) for v in box_um)
    if len(box) != 3:
        raise ValueError("[tn.head] box_um 须给三个方向")
    sigma_k = float(_hg.sigma_k(float(T_K)))

    axes, per_axis = [], []
    for a in range(3):
        comps, info = _axis_comps(pot, a, float(T_K), tol, box[a], npts,
                                  sigma_k)
        axes.append(comps)
        per_axis.append(info)

    cert = dict(
        tol=tol, T_K=float(T_K), box_um=list(box),
        sigma_k=float(sigma_k),
        axis_n=[len(c) for c in axes],
        axis_l1=[p["l1"] for p in per_axis],
        axis_sigma_um=[p["sigma_um"] for p in per_axis],
        axis_sigma_k=[p["sigma_k"] for p in per_axis],
        axis_n_bound=[p["n_bound"] for p in per_axis],
        axis_tail=[p["tail"] for p in per_axis],
        n_traj=int(2 * np.prod([len(c) for c in axes])),
    )
    out = Head(axes=axes, sigma_k=sigma_k, T_K=float(T_K), tol=tol,
               box_um=box, certificates=cert)
    _CACHE[key] = out
    return out
