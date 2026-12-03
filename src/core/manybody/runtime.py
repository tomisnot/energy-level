"""Shared time-grid validation and cooperative progress/cancellation."""
import numpy as np


def time_grid(t):
    t = np.asarray(t, float)
    if t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all() or np.any(np.diff(t) < 0):
        raise ValueError('t_grid 必须包含至少两个有限、单调不减的时间点')
    return t


class RunCancelled(RuntimeError):
    """协作式取消（引擎在安全点抛出；调用方应保留已完成的部分结果）。"""


class CancelToken:
    """取消信号：可以包装 threading.Event、共享内存数组或任意 is_set() 对象。

    取消**不再依赖进度数组**：长任务（MCP job / GUI worker / 直接 Python 调用）
    各自给令牌；progress_arr 的第 1 槽仍被读，作为旧调用方的兼容通道。
    """

    __slots__ = ('_event', '_flag')

    def __init__(self, event=None, flag=None):
        self._event = event
        self._flag = flag

    def is_set(self):
        if self._flag is not None:
            try:
                if float(self._flag) != 0.0:
                    return True
            except (TypeError, ValueError):
                pass
        event = self._event
        if event is None:
            return False
        if hasattr(event, 'is_set'):
            return bool(event.is_set())
        return bool(event)

    @property
    def cancelled(self):
        return self.is_set()


class StateInvariantError(RuntimeError):
    """局域传播/规范把态写坏（范数、有限性等）——必须中止，不许当结果返回。"""


def guard_local_norms(site_norms, *, backend, t_ns, chi, tol):
    """按局域 <I> 检查态是否仍是归一 MPS；失守即抛错（带复现所需上下文）。"""
    arr = np.asarray(site_norms, float)
    dev = float(np.max(np.abs(arr - 1.0))) if arr.size else 0.0
    if not np.isfinite(dev) or dev > float(tol):
        raise StateInvariantError(
            '%s 在 t=%g ns 处局域范数失守：max|<I>-1|=%.3g（阈值 %.1g，chi=%d）。'
            '这不是物理损失：局域传播子/规范已坏。先把 max_step_ns 减半重跑；'
            '仍失败则换 dtype=float64 并保留这份配置用于复现。'
            % (backend, float(t_ns), dev, float(tol), int(chi)))
    return dev


def blas_thread_limit(env_name='EL_DMRG_BLAS_THREADS', *, default=None):
    """BLAS thread cap (process-global); an explicit environment value overrides the default.

    Small tensor-network matrices are often faster with 1 thread; large ones
    with more.  The caller owns the policy through the environment variable.
    """
    import os
    from contextlib import nullcontext
    raw = os.environ.get(env_name, default)
    if not raw:
        return nullcontext()
    try:
        from threadpoolctl import threadpool_limits
        n = int(raw)
        if n <= 0:
            return nullcontext()
        return threadpool_limits(limits=n)
    except Exception:                                     # noqa: BLE001
        return nullcontext()


def check_cancel(progress_arr=None, cancel=None):
    """任一通道请求取消就抛出 RunCancelled（协作式，在安全点调用）。"""
    if progress_arr is not None and float(progress_arr[1]) != 0:
        raise RunCancelled('用户取消')
    if cancel is not None and cancel.is_set():
        raise RunCancelled('用户取消')


def report_progress(progress_arr, fraction, label=None):
    """写"计算"阶段内的进度（可带阶段名）。

    ⚠ 显式写阶段号 1：调用方可能刚从"准备"(0) 过来，只写 arr[0] 会让这个
    分数被当成"准备阶段的 90%"，进度条反而倒退。
    """
    check_cancel(progress_arr)
    if progress_arr is not None:
        from ..progress import set_progress
        set_progress(progress_arr, 1, fraction, label)


def progress_range(progress_arr, start, stop):
    """Compose subtask progress while forwarding the shared cancel flag."""
    if not 0 <= start < stop <= 1:
        raise ValueError('Progress range must satisfy 0 <= start < stop <= 1')
    if progress_arr is None:
        return None
    class Range:
        # 三槽进度协议要求 len()（set_progress 据此决定是否写阶段号/阶段名）。
        # 少了它，任何“压进子区间”的进度视图都会在第一次上报时 TypeError。
        def __len__(self):
            return len(progress_arr)
        def __getitem__(self,index):
            return ((progress_arr[0]-start)/(stop-start) if index==0 else progress_arr[index])
        def __setitem__(self,index,value):
            if index==0:progress_arr[0]=start+(stop-start)*float(value)
            else:progress_arr[index]=value
    return Range()


def reject_options(options):
    if options:
        raise TypeError('不支持的多体引擎选项：%s' % ', '.join(sorted(options)))


def atom_to_mps(values, order):
    """Reorder atom-indexed local values into the explicit MPS order."""
    return [values[int(a)] for a in order]


def mps_to_atom(values, order):
    """Reorder MPS-site values back to atom order (one declaration)."""
    vals = np.asarray(values)
    out = np.empty(len(order), dtype=vals.dtype)
    out[np.asarray(order, dtype=int)] = vals
    return out


def is_compact_drive(segments):
    """紧凑驱动规格（dict）与旧整表（list）的判别。"""
    return isinstance(segments, dict)


def segment_intervals(a, b, segments):
    """Split an output interval at every piecewise-constant drive boundary.

    Compact analytic specs are **continuous**: they must not be split at
    control points, otherwise the control-point density re-couples to the
    integrator step (the v5 D1 failure mode).
    """
    if is_compact_drive(segments):
        return [(float(a), float(b))]
    boundaries = [float(a)] + sorted({float(s['t0']) for s in segments or []
                                     if a < float(s['t0']) < b}) + [float(b)]
    return zip(boundaries[:-1], boundaries[1:])


def _linear_value(points, t):
    pts = sorted((float(x), float(y)) for x, y in points)
    if t <= pts[0][0]:
        return pts[0][1]
    if t >= pts[-1][0]:
        return pts[-1][1]
    for (t0, v0), (t1, v1) in zip(pts, pts[1:]):
        if t0 <= t <= t1:
            if t1 == t0:
                return v1
            return v0 + (v1 - v0) * (t - t0) / (t1 - t0)
    return pts[-1][1]


def compact_drive(t, spec, n):
    """Evaluate a compact spec at time t -> (complex Om[N], delta[N]).

    Contract (v5 D1): ``delta_i(t) = 2 * delta0(t) * eta[i]``; Omega is a
    constant scalar shared by all atoms (the CSL ramp only needs delta).
    """
    kind = spec.get('kind')
    eta = np.asarray(spec['eta'], float).reshape(-1)
    if kind == 'exp':
        tau = float(spec['tau_ns'])
        t0 = float(spec.get('t0_ns') or 0.0)
        dt = max(float(t) - t0, 0.0)
        d0 = float(spec['delta0_mhz']) * (np.exp(-dt / tau) if tau > 0 else 1.0)
    elif kind == 'linear':
        d0 = _linear_value(spec['points'], float(t))
    else:
        raise ValueError('compact drive 的 kind 只支持 exp/linear，得到 %r' % (kind,))
    om0 = complex(spec.get('omega_mhz') or 0.0)
    phase = float(spec.get('phase_rad') or 0.0)
    om = np.full(n, om0 * np.exp(1j * phase), complex)
    return om, 2.0 * d0 * eta


def _segment_arrays(segment, n):
    om = np.asarray(segment.get('Om', np.zeros(n)), float).reshape(-1)
    phase = np.asarray(segment.get('phase', np.zeros(n)), float).reshape(-1)
    de = np.asarray(segment.get('delta', np.zeros(n)), float).reshape(-1)
    if om.size != n or phase.size != n or de.size != n:
        raise ValueError('segment_drive: 每段的 Om/phase/delta 长度必须等于 n')
    return om * np.exp(1j * phase), de


def time_steps(a, b, segments=None, max_step_ns=None):
    """Internal step grid shared by MPS/dense time evolvers.

    Splits at piecewise-constant boundaries, then at ``max_step_ns`` inside
    each piece.  Keeping this in one place prevents the ED/MPS/dense paths
    from drifting on their step construction.
    """
    steps = []
    pieces = segment_intervals(a, b, segments) if segments else [(float(a), float(b))]
    for left, right in pieces:
        span = float(right) - float(left)
        nsub = (1 if max_step_ns is None or float(max_step_ns) <= 0 else
                max(1, int(np.ceil(span / float(max_step_ns)))))
        grid = np.linspace(float(left), float(right), nsub + 1)
        steps.extend(zip(grid[:-1], grid[1:]))
    return steps


def segment_drive(t, segments, n, *, interp='left'):
    """Resolve a piecewise-constant drive at time ``t``.

    ``interp='left'`` is the historical, bit-identical rule (latest ``t0``).
    ``interp='midpoint'`` treats the entries as control points of a linear
    ramp and returns the value at the **midpoint of the containing segment
    interval** (the average of its two endpoint values; the last interval uses
    its right endpoint).  This is a midpoint rule for a smooth ramp and keeps
    one model per segment, so the existing engine rebuild schedule is intact.
    """
    if not segments:
        return None
    if interp not in ('left', 'midpoint'):
        raise ValueError('drive_interp 须为 left/midpoint，得到 %r' % (interp,))
    if is_compact_drive(segments):
        return compact_drive(t, segments, n)
    ordered = sorted(segments, key=lambda s: float(s['t0']))
    index = 0
    for k, s in enumerate(ordered):
        if float(s['t0']) <= t:
            index = k
    om, de = _segment_arrays(ordered[index], n)
    if interp == 'midpoint' and index < len(ordered) - 1:
        om2, de2 = _segment_arrays(ordered[index + 1], n)
        om = 0.5 * (om + om2)
        de = 0.5 * (de + de2)
    return om, de


def _finite(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) else None


def describe_drive(segments, Om, delta, n, t_max, *, n_trace=160, max_traces=3,
                   interp='left'):
    """One definition of the **effective many-body drive** for web/MCP/card.

    Returns a bounded, JSON-facing view: static vs segmented, a compact segment
    table, and (optionally) a few real traces.  ``segment_drive`` remains the
    only place that knows how a segment resolves at a time.
    """
    n = int(n)
    Om = (np.zeros(n, complex) if Om is None
          else np.asarray(Om, complex).reshape(-1))
    delta = (np.zeros(n, float) if delta is None
             else np.asarray(delta, float).reshape(-1))
    if Om.size != n or delta.size != n:
        raise ValueError('describe_drive: Om/delta 长度必须等于 n')
    compact = is_compact_drive(segments)
    if compact:
        eta = np.asarray(segments.get('eta'), float).reshape(-1)
        if eta.size != n:
            raise ValueError('describe_drive: compact eta 长度必须等于 n')
        if segments.get('kind') == 'linear':
            delta0_max = max(abs(float(value)) for _, value in segments['points'])
        else:
            delta0_max = abs(float(segments.get('delta0_mhz') or 0.0))
        out = {'kind': 'compact:%s' % (segments.get('kind'),),
               'n_segments': 1, 'interp': 'analytic',
               'segments': [{'t0': float(segments.get('t0_ns') or 0.0),
                             'delta0_mhz': segments.get('delta0_mhz'),
                             'tau_ns': segments.get('tau_ns'),
                             't_max_ns': segments.get('t_max_ns'),
                             'eta_nonzero': int(np.count_nonzero(eta)),
                             'omega_max': abs(float(segments.get('omega_mhz') or 0.0)),
                             'delta_max': 2.0 * delta0_max * float(np.max(np.abs(eta), initial=0.0)),
                             'phase_max': abs(float(segments.get('phase_rad') or 0.0))}],
               'traces': []}
    else:
        segments = list(segments or [])
        out = {'kind': 'segments' if segments else 'static',
               'n_segments': len(segments), 'interp': interp,
               'segments': [], 'traces': []}
    if segments and not compact:
        for s in sorted(segments, key=lambda x: float(x['t0'])):
            om = np.asarray(s.get('Om', np.zeros(n)), float).reshape(-1)
            de = np.asarray(s.get('delta', np.zeros(n)), float).reshape(-1)
            ph = np.asarray(s.get('phase', np.zeros(n)), float).reshape(-1)
            if om.size != n or de.size != n or ph.size != n:
                raise ValueError('describe_drive: segment 的 Om/delta/phase 长度必须等于 n')
            out['segments'].append(dict(
                t0=float(s['t0']),
                omega_max=float(np.max(np.abs(om))) if n else 0.0,
                delta_max=float(np.max(np.abs(de))) if n else 0.0,
                phase_max=float(np.max(np.abs(ph))) if n else 0.0))
    end = _finite(t_max)
    if end is None or end <= 0 or not n or n_trace <= 0:
        return out
    t = np.linspace(0.0, end, int(max(2, n_trace)))
    drive = ([segment_drive(float(x), segments, n, interp=interp) for x in t]
             if segments else [None] * len(t))
    for site in range(min(n, int(max_traces))):
        out['traces'].append(dict(
            label='Ω · 原子 %d' % site,
            x=[_finite(x) for x in t],
            values=[_finite(abs(v[0][site]) if v is not None else abs(Om[site]))
                    for v in drive],
            unit='MHz'))
        if segments or np.any(delta):
            out['traces'].append(dict(
                label='δ · 原子 %d' % site,
                x=[_finite(x) for x in t],
                values=[_finite(v[1][site]) if v is not None else _finite(delta[site])
                        for v in drive],
                unit='MHz'))
    return out
