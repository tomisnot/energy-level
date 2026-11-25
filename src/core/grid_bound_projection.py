"""Equal-time bound projection without constructing individual trap modes."""
from dataclasses import dataclass
from numbers import Integral

import numpy as np
from scipy.sparse.linalg import LinearOperator

from .spectral_projector import estimate_projector


@dataclass(frozen=True)
class BoundSpectrum:
    columns: np.ndarray
    gauge: np.ndarray
    inverse: LinearOperator
    threshold: float
    complement_weight: float
    primary_dimension: int
    #: 每个**物理内态**自身的无场自由底（相对该块算符的能量帧，MHz）。
    #: 由 ``bound_modes`` 按 ``geometry['diag']`` 的中心光子块给出。跨通道把
    #: 能窗锚在最高目标时，低通道的自由底会落在锚点以下；此时若末态主要住在
    #: 那个低通道，就不能再用“低于最高锚点”这个跨通道阈值，而要换成该通道
    #: 自己的自由底（``estimate`` 里的“主态阈值”）。
    state_thresholds: np.ndarray = None
    #: ``inverse_mode="schur_far"`` 被消去、因而**不在** probe 列里的远通道；
    #: 它们的 probe 权重会在 ``estimate`` 里作为被截断的残差加进区间上沿。
    extra_columns: np.ndarray = None
    extra_gauge: np.ndarray = None
    #: 远块忽略 ``T_f + V_ff`` 带来的能量误差上界（MHz）。区间要覆盖它：
    #: 阈值两侧各挪这么多，取该窗内的谱权重作为保守余量。
    threshold_shift: float = 0.


class BoundSpectralProjector:
    def __init__(self, spec, geometry, grid, time_ns, n_states, check_cancel, backend=None):
        if not isinstance(spec, dict):
            raise ValueError('grid recapture.projector 须为字典')
        orders = spec.get('orders', [32, 64])
        if (not isinstance(orders, (list, tuple)) or not orders
                or any(isinstance(n, bool) or not isinstance(n, Integral) or n < 2 for n in orders)):
            raise ValueError('grid recapture.projector.orders 须为大于等于 2 的整数列表')
        self.orders = tuple(sorted(set(int(n) for n in orders)))
        try:
            self.tolerance = float(spec.get('tolerance', 0.005))
        except (TypeError, ValueError, OverflowError):
            raise ValueError('grid recapture.projector.tolerance 须为 (0,1) 内的概率误差') from None
        if not 0. < self.tolerance < 1.:
            raise ValueError('grid recapture.projector.tolerance 须为 (0,1) 内的概率误差')
        self.n_states = n_states
        # `dynamic.external.backend`: 'torch' 时 Lanczos 递推走 torch、'cupy' 时走
        # cupy（算符由平方根/FFT 归一化提供，见 grid_torch / grid_cupy）。
        self.backend = None if str(backend or '').strip().lower() in ('', 'auto', 'numpy') \
            else str(backend).strip().lower()
        self.debug = bool(spec.get('debug', False))
        self.dv = grid['dv']
        self.phase = np.exp(-1j * (geometry['nphase']
                                   - geometry['nphase'][geometry['p_center']]) * time_ns)
        self.check_cancel = check_cancel

    def install(self, blocks):
        self.blocks = [block for block in blocks if block is not None]
        self.gram_error = 0.
        if not self.blocks:
            return
        columns = np.concatenate([block.columns for block in self.blocks])
        if np.unique(columns).size != columns.size:
            raise ValueError('grid recapture.projector 的目标态共享 Floquet 连通块。请使用显式束缚模')

        # R reconstructs the laboratory state. Repeated physical states
        # contribute off-diagonal terms in R†R, bounded by multiplicity.
        primary = np.concatenate([block.columns[:block.primary_dimension] for block in self.blocks])
        complement = np.concatenate([block.columns[block.primary_dimension:] for block in self.blocks])
        p_count = np.bincount(primary % self.n_states, minlength=self.n_states)
        q_count = np.bincount(complement % self.n_states, minlength=self.n_states)
        alpha = max(block.complement_weight for block in self.blocks)
        self.gram_error = float(max(0, p_count.max() - 1)
                                + 2. * alpha * np.sqrt((p_count * q_count).max())
                                + alpha**2 * max(0, q_count.max() - 1))
        if self.gram_error >= 1.:
            raise ValueError('grid recapture.projector 无法界定光子通道相干重构的误差。'
                             '请使用显式束缚模')

    def estimate(self, wave, physical_ids, norm):
        estimates = np.zeros(len(self.orders))
        low = high = 0.
        slots = {state: i for i, state in enumerate(physical_ids)}
        interior = wave[1:, 1:, 1:]
        covered = 0
        # 记录“末态在该块的活跃分量上为零”的块数：紧凑布局下那只说明该块
        # 的振幅没被保留（恒等于 0），投影权重就是 0，不是错误。
        orthogonal = 0
        for block in self.blocks:
            self.check_cancel()
            photons, states = np.divmod(block.columns, self.n_states)
            shared = [(i, slots[state]) for i, state in enumerate(states) if state in slots]
            if not shared:
                orthogonal += 1
                continue
            covered += 1
            probe = np.zeros(block.gauge.shape, dtype=complex)
            for column, slot in shared:
                probe[..., column] = (interior[..., slot] * block.gauge[..., column].conj()
                                      * self.phase[photons[column]].conj())

            # ---- 主阈值 --------------------------------------------------
            # 默认沿用跨通道能窗锚点（算子阈值，对应 E < 0）。若该块带上了
            # 每个物理内态自身的自由底，并且末态主要住在一个**低于锚点**的
            # 通道里，那么“最高目标阈值以下”会把那个低通道的盒内自由态算成
            # 束缚（anchor="highest" 的老问题）；此时改用该主态自己的自由底。
            # 判据只依赖 probe 的范数份额，阈值仍是同一个 Lanczos 递推里的
            # 另一个阈值，多出来的只是一次 tridiagonal 对角化。
            main = float(block.threshold)
            main_energy = 0.
            penalty = 0.
            col_norm2 = np.sum(np.abs(probe) ** 2, axis=(0, 1, 2))
            total = float(col_norm2.sum())
            if block.state_thresholds is not None and total > 0.:
                per_state = np.zeros(self.n_states)
                for column, state in enumerate(states):
                    per_state[state] += col_norm2[column]
                dominant = int(np.argmax(per_state))
                own = float(block.state_thresholds[dominant])
                # 1e-6 MHz = 1 Hz：只把真正的跨通道偏置当成缺陷，简并目标
                # （浮点噪声量级）仍走历史路径。
                if own < -1e-6:
                    main = own
                    main_energy = own
                    # 其余内态的分量按 Bessel + 相干干涉上界进区间：它们
                    # 可能在自己的自由底以下被算成束缚，最多贡献各自的范数份额。
                    share = per_state[dominant] / total
                    other = max(0., 1. - share)
                    penalty = 2. * np.sqrt(share * other) + other

            idx_plus = idx_minus = None
            shift = float(block.threshold_shift or 0.)
            # 算符是 -1/(H-σ)，其特征值 λ(E)=1/(σ-E) 随 E 单调升。能量阈值
            # 必须换算成 λ 阈值；E=0 恰好给出 block.threshold = 1/σ。
            sigma = 1.0 / float(block.threshold)
            main_op = (block.threshold if sigma - main_energy == 0.
                       else 1.0 / (sigma - main_energy))
            thresholds = [main_op]
            if shift > 0. and block.threshold < 0.:
                # 远块被 D_f^-1 近似：真实谱整体可移动 ≤ shift。用
                # E ∈ (±shift) 窗口内的谱权重作保守余量。
                idx_plus, idx_minus = 1, 2
                thresholds += [1.0 / (sigma - (main_energy + shift)),
                               1.0 / (sigma - (main_energy - shift))]

            values, norms, bounds = estimate_projector(
                block.inverse, probe.reshape(-1, 1), self.orders, thresholds,
                self.check_cancel, return_bounds=True,
                backend=self.backend or 'cpu',
                debug=self.debug)
            weight = float(norms[0]) * self.dv / norm
            window = 0.
            if idx_plus is not None:
                window = max(0., max(float(values[o][idx_plus, 0] - values[o][idx_minus, 0])
                                     for o in self.orders))
            # schur_far 把远通道从 probe 列里整个丢掉了：那部分 probe 权重
            # 可能落在束缚谱里。真实权重与近块结果之差 ≤ 2√(w_n w_f)+w_f
            # （Bessel + 相干干涉上界）；只进区间，不改点估计。
            dropped = 0.
            if block.extra_columns is not None and len(block.extra_columns):
                near_cdf = max(float(bounds[o][1][0, 0]) for o in self.orders) \
                    if self.orders else 0.
                dropped = self._dropped_weight(block, interior, slots,
                                               near_cdf, self.dv / norm)
            if self.debug:
                print('[proj] cols=%d shared=%d probe_norm2=%.6g dv=%.6g norm=%.6g '
                      'weight=%.6g thr=%.12g main=%.12g penalty=%.4g drop=%.4g P=%s '
                      'bounds=%s'
                      % (len(block.columns), len(shared), float(norms[0]), self.dv,
                         norm, weight, block.threshold, main, penalty, dropped,
                         [float(values[o][0, 0]) for o in self.orders],
                         [(float(bounds[o][0][0, 0]), float(bounds[o][1][0, 0]))
                          for o in self.orders]), flush=True)
            estimates += weight * np.array([values[order][0, 0] for order in self.orders])
            low += (weight * max(bounds[order][0][0, 0] for order in self.orders)
                    - weight * (penalty + window) - dropped)
            high += (weight * min(bounds[order][1][0, 0] for order in self.orders)
                     + weight * (penalty + window) + dropped)

        # 末态与目标块正交（紧凑布局里没有交集）：权重恒 0，区间 [0,0]。
        # 这不是“投影探针没造出来”的错误——整套投影在末态活跃分量上就是零。
        if not covered:
            if self.debug:
                print('[proj] %d blocks fully orthogonal to final state -> 0 [0,0]'
                      % orthogonal, flush=True)
            return 0.0, (0.0, 0.0), estimates
        # If ||P(R†R-I)P|| <= e, the orthogonal projector onto R ran(P)
        # has weights between the uncorrected weights divided by 1 ± e.
        lo = max(0., low / (1. + self.gram_error) - 1e-9)
        hi = min(1., high / (1. - self.gram_error) + 1e-9)
        if lo > hi:
            raise RuntimeError('grid recapture.projector 的 Lanczos 区间不相容')
        return float(np.clip(estimates[-1], lo, hi)), (lo, hi), estimates

    def _dropped_weight(self, block, interior, slots, near_cdf, scale):
        """被 schur_far 丢掉的远通道 probe 权重给出的保守区间余量。

        远列根本不在 ``columns`` 里，所以近块的 Lanczos 看不到它们的谱权重。
        全 probe（近+远）与近 probe 的束缚权重之差是
        ``w_f + 2Re⟨近|P|远⟩``，其中交叉项 ≤ 2√(C_near·w_f)（Cauchy–Schwarz；
        ``C_near`` 是近 probe 在阈值以下的累积权重，``w_f`` 是远列的范数²）。
        返回物理权重单位。
        """
        extra = np.zeros(block.extra_gauge.shape[:3] + (len(block.extra_columns),),
                         dtype=complex)
        ephotons, estates = np.divmod(block.extra_columns, self.n_states)
        for column, state in enumerate(estates):
            if state in slots:
                extra[..., column] = (interior[..., slots[state]]
                                      * block.extra_gauge[..., column].conj()
                                      * self.phase[ephotons[column]].conj())
        far_norm = float(np.sum(np.abs(extra) ** 2))
        if far_norm <= 0.:
            return 0.
        cross = 2. * np.sqrt(max(near_cdf, 0.) * far_norm)
        return float((far_norm + cross) * scale)

    def report(self, probability, bounds, order_scan):
        lower, upper = bounds.mean(axis=0)
        error = max(probability - lower, upper - probability)
        if error > self.tolerance:
            raise ValueError('grid recapture.projector 估计区间 [%.6g, %.6g] 超出误差预算 %.6g。'
                             '请增加 Lanczos 阶数或使用显式束缚模'
                             % (lower, upper, self.tolerance))
        return dict(orders=self.orders, order_scan=order_scan.mean(axis=0).tolist(),
                    lower=float(lower), upper=float(upper), absolute_error=float(error),
                    tolerance=self.tolerance,
                    gram_error=self.gram_error)

