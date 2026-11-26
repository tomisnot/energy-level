# -*- coding: utf-8 -*-
"""吉布斯初态的半玻尔兹曼抽样（Lanczos，无束缚模枚举）。

为什么需要它
------------
``prepare.kind="gibbs"`` 的精确做法是解出全部束缚模再按 ``p_n ∝ e^{-E_n/kT}``
叠加。``grid_bound.bound_modes`` 在一次 32×(32,32,40) 的玩具阱上已经 **183 s**，
真实 840 nm 深阱只会更慢（模更多、盒子更大）。所以换成"随机向量 + 谱滤波"：

    ψ = θ(−H) · e^{−H/2kT} · ξ          ξ ~ 实高斯随机向量

一条轨迹一个 ξ；``n_traj`` 条就是 ``n_traj`` 个独立实现。集合平均给出的密度矩阵
就是截断吉布斯态（交叉项期望为零），而单条轨迹不需要再背权重。

数值实现（与"枚举全部模"完全是同一个算符，只是不用对角化）
------------------------------------------------------------
两个滤波都是 ``H`` 的函数，因此**可以在同一个 Krylov 子空间里一次做完**：

    H Q_K = Q_K T + β_K q_{K+1} e_K^T        （Lanczos 三对角）
    ψ ≈ Q_K · V · diag[ θ(−E) · e^{−(β/2)(E−E₀)} ] · V^T e₁
        （T = V diag(E) V^T；θ 为 E<0 的阶跃；E₀ 取最低 Ritz 值 ⇒ 指数不溢出）

⚠ 与工单的一处**有意偏离**：工单建议 ``θ(−H)`` 用 Chebyshev 多项式。原因是
阶跃宽度 δ=1e-3 MHz 相对谱宽 ~40 MHz 是 2.5e-5，Chebyshev 要 ~10⁵ 阶才压得住
振铃（每阶一次 FFT matvec）；而指数因子已经把 |E| ≳ kT(=0.077 MHz) 的分量
压到 e^{-1} 以下，阶跃只需要在 ±0.08 MHz 这条缝上分得清——Krylov 子空间的
Ritz 值正好覆盖这条缝（Lanczos 在谱两端收敛最快）。所以这里把两个滤波都放在
Krylov 基里做，K 自适应（K 与 2K 的 ψ 差 < tol 即收敛），并把残差报出来。
"""
import numpy as np
import torch

HBAR = 1.054571817e-34
KB = 1.380649e-23
H_PLANCK = 6.62607015e-34


def kT_mhz(temperature_K):
    """k_B T / h，单位 MHz（3.6968 µK ⇒ 0.0770 MHz）。"""
    t = float(temperature_K)
    if not np.isfinite(t) or t <= 0.0:
        raise ValueError('吉布斯初态需要正温度')
    return KB * t / H_PLANCK / 1e6


def dressed_potential_mhz(diag, raising, target, profile, table_n=96):
    """目标通道的**带符号**光移势 U(r)（MHz），由局域哈密顿量的本征值给出。

    与 ``grid_phase_space`` 的 ``depth_per_point_mhz`` 同源（同一张 shift 表），
    但**不截到正**：吉布斯态要的是带符号的势（0 以上是连续谱）。
    """
    from src.core.grid_phase_space import _shift_table
    table = np.linspace(0.0, 1.0, max(int(table_n), 8))
    shift = _shift_table(np.asarray(diag, float), raising, int(target), table)
    return np.interp(np.abs(np.asarray(profile, complex)), table, shift)


class HalfBoltzmannGibbs:
    """半玻尔兹曼抽样器：H = K + U(r)（单体单通道，MHz 单位）。

    参数
    ----
    kin_mhz   : (nx,ny,nz) 动能谱（``kinetic_coefficient * k²``）
    U_mhz     : (nx,ny,nz) 带符号光移势
    kT        : k_B T / h（MHz）
    K_max     : Lanczos 最大阶数
    tol       : 收敛判据（K 与 2K 的 ψ 差）
    """

    def __init__(self, kin_mhz, U_mhz, kT, *, K_max=120, tol=1e-5,
                 device='cpu', dtype=None, log=None):
        self.device = torch.device(device) if isinstance(device, str) else device
        self.real = torch.float64 if dtype is None else dtype
        self.kin = torch.as_tensor(np.ascontiguousarray(kin_mhz),
                                   dtype=self.real, device=self.device)
        self.U = torch.as_tensor(np.ascontiguousarray(U_mhz),
                                 dtype=self.real, device=self.device)
        self.shape = tuple(int(v) for v in np.shape(kin_mhz))
        self.N = int(np.prod(self.shape))
        self.kT = float(kT)
        self.K_max = int(K_max)
        self.tol = float(tol)
        self.log = log or (lambda *a: None)
        self.info = {}
        self.step_filter = True

    # -- 算符作用 ----------------------------------------------------
    def matvec(self, psi):
        """H ψ = ifftn(kin·fftn ψ) + U·ψ（ψ 为同形状实张量）。"""
        out = torch.fft.ifftn(self.kin * torch.fft.fftn(psi))
        return out.real + self.U * psi

    # -- Lanczos（全重正交） ----------------------------------------
    def _lanczos(self, xi, K):
        Q = torch.zeros((K, self.N), dtype=self.real, device=self.device)
        q = xi.reshape(-1).clone()
        q = q / torch.linalg.norm(q)
        Q[0] = q
        alpha = torch.zeros(K, dtype=self.real, device=self.device)
        beta = torch.zeros(K, dtype=self.real, device=self.device)
        for j in range(K):
            w = self.matvec(Q[j].reshape(self.shape)).reshape(-1)
            alpha[j] = torch.dot(w, Q[j])
            w = w - alpha[j] * Q[j]
            if j:
                w = w - beta[j - 1] * Q[j - 1]
            # 全重正交两遍（Krylov 基的舍入会让 T 出现鬼影）
            for _ in range(2):
                proj = Q[:j + 1] @ w
                w = w - proj @ Q[:j + 1]
            nb = torch.linalg.norm(w)
            if j + 1 < K:
                if float(nb) <= 1e-14:
                    K = j + 1
                    Q = Q[:K]
                    alpha = alpha[:K]
                    beta = beta[:K]
                    break
                beta[j] = nb
                Q[j + 1] = w / nb
        return Q, alpha, beta

    # -- 抽样 --------------------------------------------------------
    def _filtered(self, Q, alpha, beta, n):
        """在 K=n 的 Krylov 基里做两个谱滤波（返回归一化 ψ 与诊断量）。"""
        T = (torch.diag(alpha[:n]) + torch.diag(beta[:n - 1], 1)
             + torch.diag(beta[:n - 1], -1))
        E, V = torch.linalg.eigh(T)
        E0 = float(E[0])
        w = torch.exp(-(0.5 / self.kT) * (E - E0))
        step = ((E < 0.0).to(self.real) if self.step_filter
                else torch.ones_like(E))
        weights = step * w
        coeff = V @ (weights * V[0, :])
        psi = (coeff @ Q[:n]).reshape(self.shape)
        psi = psi / torch.linalg.norm(psi)
        return psi, dict(K=int(n), E_bottom_mhz=E0, E_top_mhz=float(E[-1]),
                         krylov_residual=float(beta[n - 1]) if n > 1 else 0.0,
                         weights_sum=float(weights.pow(2).sum()))

    def sample(self, xi):
        """一条轨迹的 ψ（Euclidean 归一；调用侧按 dv 再归一）。

        只跑**一次** Lanczos 到 ``K_max``，然后在前半/全长的子空间各评估一次做
        收敛判据（三对角矩阵的前导子阵就是较短 K 的 T，不用重跑）。
        """
        K = self.K_max
        while True:
            Q, alpha, beta = self._lanczos(xi, K)
            n = Q.shape[0]
            half = max(16, n // 2)
            psi_half, info_half = self._filtered(Q, alpha, beta, half)
            psi, info = self._filtered(Q, alpha, beta, n)
            diff = float(torch.linalg.norm(psi - psi_half))
            if diff < self.tol or n >= self.K_max * 4:
                self.info = dict(info, kT_mhz=self.kT, convergence_diff=diff,
                                 E_bottom_half_mhz=info_half['E_bottom_mhz'],
                                 step_width='Ritz (Krylov)', converged=bool(diff < self.tol))
                return psi
            K = min(n * 2, self.K_max * 4)

    def sample_many(self, xi_list):
        return [self.sample(x) for x in xi_list]
