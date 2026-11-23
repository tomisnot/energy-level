"""Position and internal-state projector on a physical grid."""
import numpy as np


class GridDetector:
    def __init__(self, spec, grid, states):
        if not isinstance(spec, dict):
            raise ValueError('dynamic.external.detector 须为字典')
        region = spec.get('region_um')
        if not isinstance(region, (list, tuple)) or len(region) != 3:
            raise ValueError('detector.region_um 须按 x、y、z 给出三个区间')
        slices = []
        for axis, bounds in zip('xyz', region):
            if bounds is None:
                slices.append(slice(None))
                continue
            if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
                raise ValueError('detector.region_um 的各轴须为 [下界, 上界] 或 null')
            try:
                lo, hi = map(float, bounds)
            except (TypeError, ValueError):
                raise ValueError('detector.region_um 的上下界须为数字') from None
            coords = grid[axis]
            box_lo, box_hi = coords[0], coords[-1] + grid['d' + axis]
            if not np.all(np.isfinite([lo, hi])) or lo >= hi:
                raise ValueError('detector.region_um 的区间须有限且严格递增')
            tolerance = 8 * np.finfo(float).eps * max(1.0, abs(box_lo), abs(box_hi))
            if lo < box_lo - tolerance or hi > box_hi + tolerance:
                raise ValueError('detector.region_um 的 %s 区间超出计算盒' % axis)
            start, stop = np.searchsorted(coords, [lo, hi])
            if start == stop:
                raise ValueError('detector.region_um 的 %s 区间没有网格样点' % axis)
            slices.append(slice(start, stop))
        self.region = tuple(slices)
        self.allowed = None
        labels = spec.get('state_labels')
        if labels is not None:
            if (not isinstance(labels, (list, tuple)) or not labels
                    or any(not isinstance(label, str) for label in labels)
                    or len(set(labels)) != len(labels)):
                raise ValueError('detector.state_labels 须为非空的唯一态名列表')
            actual = [state.get('label') for state in states]
            if any(actual.count(label) != 1 for label in labels):
                raise ValueError('detector.state_labels 须匹配当前基组中的完整唯一态名')
            self.allowed = np.isin(actual, labels)

    def selection(self, physical_ids):
        if self.allowed is None:
            columns = slice(None)
        else:
            allowed = self.allowed if physical_ids is None else self.allowed[physical_ids]
            columns = np.flatnonzero(allowed)
        return (columns,) + self.region
