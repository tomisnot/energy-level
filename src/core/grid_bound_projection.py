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
        for block in self.blocks:
            self.check_cancel()
            photons, states = np.divmod(block.columns, self.n_states)
            shared = [(i, slots[state]) for i, state in enumerate(states) if state in slots]
            if not shared:
                continue
            covered += 1
            probe = np.zeros(block.gauge.shape, dtype=complex)
            for column, slot in shared:
                probe[..., column] = (interior[..., slot] * block.gauge[..., column].conj()
                                      * self.phase[photons[column]].conj())
            values, norms, bounds = estimate_projector(
                block.inverse, probe.reshape(-1, 1), self.orders,
                [block.threshold], self.check_cancel, return_bounds=True,
                backend=self.backend or 'cpu',
                debug=self.debug)
            weight = float(norms[0]) * self.dv / norm
            if self.debug:
                print('[proj] cols=%d shared=%d probe_norm2=%.6g dv=%.6g norm=%.6g '
                      'weight=%.6g thr=%.12g P=%s bounds=%s'
                      % (len(block.columns), len(shared), float(norms[0]), self.dv,
                         norm, weight, block.threshold,
                         [float(values[o][0, 0]) for o in self.orders],
                         [(float(bounds[o][0][0, 0]), float(bounds[o][1][0, 0]))
                          for o in self.orders]), flush=True)
            estimates += weight * np.array([values[order][0, 0] for order in self.orders])
            low += weight * max(bounds[order][0][0, 0] for order in self.orders)
            high += weight * min(bounds[order][1][0, 0] for order in self.orders)

        # If ||P(R†R-I)P|| <= e, the orthogonal projector onto R ran(P)
        # has weights between the uncorrected weights divided by 1 ± e.
        if not covered:
            raise ValueError(
                'grid recapture.projector 的目标态不在末态活跃物理分量中'
                '（%d 个目标块全部无交集）——这不是"重捕获概率为零"，而是没有可投影的探针。'
                '请关闭 subspace 的紧凑布局或改用显式束缚模'
                % len(self.blocks))
        lo = max(0., low / (1. + self.gram_error) - 1e-9)
        hi = min(1., high / (1. - self.gram_error) + 1e-9)
        if lo > hi:
            raise RuntimeError('grid recapture.projector 的 Lanczos 区间不相容')
        return float(np.clip(estimates[-1], lo, hi)), (lo, hi), estimates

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
