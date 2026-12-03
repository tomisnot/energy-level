"""The observation times and end of a time-dependent run, in ns."""
from collections.abc import Mapping
from numbers import Integral, Real

import numpy as np


def parse_time_axis(value):
    """Return (end, samples, explicit times or None) without expanding uniform axes."""
    if isinstance(value, Mapping):
        if 'end' not in value or value.keys() - {'end', 'samples'}:
            raise ValueError('dynamic.time_ns 的均匀时间轴须为 {end, samples?}')
        end = value['end']
        samples = value.get('samples', 2)
        if (not isinstance(end, Real) or isinstance(end, (bool, np.bool_))
                or not np.isfinite(float(end)) or end <= 0.):
            raise ValueError('dynamic.time_ns.end 须为有限正数（ns）')
        if not isinstance(samples, Integral) or isinstance(samples, (bool, np.bool_)) or samples < 2:
            raise ValueError('dynamic.time_ns.samples 须为大于等于 2 的整数')
        return float(end), int(samples), None

    times = np.asarray(value)
    if (times.ndim != 1 or len(times) < 2 or times.dtype.kind not in 'iuf'
            or (isinstance(value, (list, tuple))
                and any(isinstance(item, (bool, np.bool_)) for item in value))):
        raise ValueError('dynamic.time_ns 须为 {end, samples?} 或至少两项的 ns 数值序列')
    times = times.astype(float, copy=False)
    if times[0] != 0. or not np.all(np.isfinite(times)) or np.any(times[1:] <= times[:-1]):
        raise ValueError('dynamic.time_ns 的显式时刻须从 0 开始、有限且严格递增')
    return float(times[-1]), len(times), times


def sample_times(value):
    """Resolve the user specification to the times passed to the solver."""
    end, samples, explicit = parse_time_axis(value)
    if explicit is not None:
        return explicit
    times = np.linspace(0., end, samples)
    if np.any(times[1:] <= times[:-1]):
        raise ValueError('dynamic.time_ns 的采样间隔小于浮点时间分辨率')
    return times
