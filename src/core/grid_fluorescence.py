"""Photon-count readout of already realized grid trajectories."""
from numbers import Integral

import numpy as np


class GridFluorescence:
    def __init__(self, spec, states, times, channels, spontaneous_rates):
        if not isinstance(spec, dict):
            raise ValueError('dynamic.external.fluorescence 须为字典')
        try:
            window = np.asarray(spec.get('window_ns'), dtype=float)
        except (TypeError, ValueError, OverflowError):
            raise ValueError('fluorescence.window_ns 须为演化时窗内的 [开始, 结束]') from None
        if (window.shape != (2,) or not np.all(np.isfinite(window))
                or not times[0] <= window[0] < window[1] <= times[-1]):
            raise ValueError('fluorescence.window_ns 须为演化时窗内的 [开始, 结束]')
        self.start, self.stop = (float(t) for t in window)
        try:
            efficiency = float(spec.get('efficiency', np.nan))
        except (TypeError, ValueError, OverflowError):
            raise ValueError('fluorescence.efficiency 须为 [0,1] 内的探测概率') from None
        if not 0 <= efficiency <= 1:
            raise ValueError('fluorescence.efficiency 须为 [0,1] 内的探测概率')
        threshold = spec.get('count_threshold', 1)
        if isinstance(threshold, bool) or not isinstance(threshold, Integral) or threshold < 1:
            raise ValueError('fluorescence.count_threshold 须为正整数')
        self.threshold = int(threshold)
        self.axis = None
        cone = spec.get('cone')
        if cone is not None:
            if not isinstance(cone, dict):
                raise ValueError('fluorescence.cone 须为字典')
            try:
                axis = np.asarray(cone.get('axis'), dtype=float)
                angle = float(cone.get('half_angle_deg', np.nan))
            except (TypeError, ValueError, OverflowError):
                raise ValueError('fluorescence.cone 需要有限非零的轴和 (0,180] 度半角') from None
            scale = float(np.max(np.abs(axis))) if axis.shape == (3,) else 0.
            if (not np.isfinite(scale) or scale == 0 or not 0 < angle <= 180):
                raise ValueError('fluorescence.cone 需要有限非零的轴和 (0,180] 度半角')
            axis = axis / scale
            if angle < 180:
                self.axis = axis / np.linalg.norm(axis)
            self.cos_limit = np.cos(np.deg2rad(angle))

        selected = spec.get('transitions')
        pairs = None
        if selected is not None:
            if not isinstance(selected, (list, tuple)) or not selected:
                raise ValueError('fluorescence.transitions 须为非空的 [起态, 终态] 列表')
            labels = [state.get('label') for state in states]
            pairs = set()
            for pair in selected:
                if (not isinstance(pair, (list, tuple)) or len(pair) != 2
                        or any(not isinstance(label, str) or labels.count(label) != 1
                               for label in pair)):
                    raise ValueError('fluorescence.transitions 须使用基组内的完整唯一态名')
                pairs.add(tuple(labels.index(label) for label in pair))
            resolved = {(source, target) for (source, target, *_), rate in
                        zip(channels, spontaneous_rates) if rate > 0}
            if not pairs <= resolved:
                missing = ', '.join('%s → %s' % (labels[a], labels[b])
                                    for a, b in sorted(pairs - resolved))
                raise ValueError('荧光选线未找到解析的自发辐射跃迁：' + missing)
        self.efficiencies = np.array([
            efficiency * spontaneous / rate
            if pairs is None or (source, target) in pairs else 0.
            for (source, target, rate, *_), spontaneous in zip(channels, spontaneous_rates)])
        self.samples = []

    def start_trajectory(self):
        self.mass = np.ones(1)
        self.mean = 0.
        self.shot_variance = 0.
        self.unresolved = False

    def emitted(self, channel, time, direction):
        if not self.start < time <= self.stop:
            return
        probability = self.efficiencies[channel]
        if probability == 0:
            return
        if self.axis is not None and direction @ self.axis < self.cos_limit:
            return
        self.mean += probability
        self.shot_variance += probability * (1. - probability)
        # Last bin, once reached, absorbs every outcome at or above the threshold.
        if len(self.mass) <= self.threshold:
            self.mass = np.pad(self.mass, (0, 1))
            self.mass[1:] = self.mass[1:] * (1. - probability) + self.mass[:-1] * probability
        else:
            self.mass[-1] += self.mass[-2] * probability
            self.mass[1:-1] = self.mass[1:-1] * (1. - probability) + self.mass[:-2] * probability
        self.mass[0] *= 1. - probability

    def lost(self, time):
        if time <= self.stop:
            self.unresolved = True

    def finish_trajectory(self):
        bright = self.mass[self.threshold] if len(self.mass) > self.threshold else 0.
        self.samples.append((bright, self.mean, self.shot_variance, self.unresolved))

    def result(self):
        bright, counts, shot_variance, unresolved = np.asarray(self.samples).T
        n = len(bright)
        return dict(
            window_ns=[self.start, self.stop], count_threshold=self.threshold,
            bright_probability=float(bright.mean()), mean_counts=float(counts.mean()),
            bright_stderr=float(bright.std(ddof=1) / np.sqrt(n)) if n > 1 else None,
            mean_counts_stderr=float(counts.std(ddof=1) / np.sqrt(n)) if n > 1 else None,
            count_variance=float(shot_variance.mean() + counts.var()),
            unresolved_loss_probability=float(unresolved.mean()),
            bright_upper_from_unresolved_loss=float(np.where(unresolved, 1., bright).mean()),
        )
