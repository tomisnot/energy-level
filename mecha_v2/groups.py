"""One scan manifest, with each point executed by the ordinary run command."""
import re
import secrets
import time
from itertools import product
from math import isfinite
from threading import RLock, Timer

from mecha.errors import MechaError
from mecha.operations import operation
from mecha.persistence import atomic_json, read_json
from mecha.providers.jobs import JobOutcome, JobState

#: 已知编排形态：给定默认轴名与取哪个量。自定义编排可以只传 metric，不传 plan。
PLANS = {
    'rr_curve': dict(label='RR 曲线',
                     axis=dict(name='hold_us', unit='µs'),
                     metric=dict(path='recapture_probability', key=None,
                                 label='重捕获概率', unit='1')),
    'stirab': dict(label='STIRAP 迁移',
                   axis=dict(name='rabi_mhz', unit='MHz'),
                   metric=dict(path='final_top_pop', key=None,
                               label='末态布居', unit='1')),
}


def merge_objects(base, patch):
    """Overlay partial JSON objects. Arrays are atomic values."""
    out = dict(base)
    for key, value in patch.items():
        old = out.get(key)
        out[key] = merge_objects(old, value) if isinstance(old, dict) and isinstance(value, dict) else value
    return out


def grid_points(axes):
    """Expand named, optionally nested configuration axes to ordinary point patches."""
    if not isinstance(axes, list) or not axes:
        raise MechaError('axes 须为非空参数轴列表', kind='bad_group')
    paths, names, values = [], [], []
    for axis in axes:
        if not isinstance(axis, dict) or axis.keys() - {'key', 'path', 'values', 'name'}:
            raise MechaError('参数轴须为 {key,values,path?,name?}', kind='bad_group')
        key, path = axis.get('key'), axis.get('path', [])
        if (not isinstance(key, str) or not key or not isinstance(path, list)
                or any(not isinstance(part, str) or not part for part in path)
                or not isinstance(axis.get('values'), list) or not axis['values']):
            raise MechaError('参数轴需要非空 key、values 和可选的字段名 path 列表', kind='bad_group')
        target = (key, *path)
        name = axis.get('name', '.'.join(target))
        if (not isinstance(name, str) or not name or name in names
                or any(target[:len(other)] == other or other[:len(target)] == target for other in paths)):
            raise MechaError('参数轴名称或写入路径重叠', kind='bad_group')
        paths.append(target)
        names.append(name)
        values.append(axis['values'])
    points = []
    for i, row in enumerate(product(*values)):
        patch = {}
        for path, value in zip(paths, row):
            nested = value
            for part in reversed(path):
                nested = {part: nested}
            patch = merge_objects(patch, nested)
        coords = dict(zip(names, row))
        x = row[0] if len(row) == 1 and type(row[0]) in (int, float) else i
        points.append(dict(x=x, coords=coords, spec_patch=patch))
    return points


def new_id(prefix="g"):
    return "%s-%s-%s" % (prefix, time.strftime("%Y%m%d%H%M%S"), secrets.token_hex(2))


def _num(value):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if out == out and abs(out) != float("inf") else None


def metric_value(summary, metric):
    """从一次运行的摘要里取标量（路径 + 可选键；缺键取最大；列表取末值）。"""
    if not isinstance(summary, dict):
        return None
    node = summary
    for key in str((metric or {}).get("path") or "").split("."):
        if not key:
            continue
        if not isinstance(node, dict) or key not in node:
            return None
        node = node[key]
    want = (metric or {}).get("key")
    if isinstance(node, dict):
        if want is not None:
            return _num(node.get(want))
        vals = [_num(v) for v in node.values()]
        vals = [v for v in vals if v is not None]
        return max(vals) if vals else None
    # 序列取末值：时间曲线（如 recapture_probability）是 numpy 数组，
    # 不是 list/tuple——漏掉 ndarray 会让 float(数组) 抛 TypeError，
    # 于是 group 清单里每点的 y 都是 null（曲线在卡片上出不来）。
    if isinstance(node, (list, tuple)) or (hasattr(node, "__len__")
                                           and hasattr(node, "__getitem__")
                                           and not isinstance(node, (str, bytes, dict))):
        try:
            return _num(node[-1]) if len(node) else None
        except (TypeError, ValueError, IndexError):
            return None
    return _num(node)


def manifest(name, axis, metric, points, *, plan=None, group_id=None, note=None,
             state="running"):
    """组清单：成员点 + 计数。points 每项 {x,label,run_id,status,y,yerr,error}。

    status 取值：queued / running / completed / failed / cancelled。
    ``queued`` 单独计数——"还没开始"和"正在跑"混在一起时，取消后很难看出
    到底停在哪一格。
    """
    return {"id": group_id or new_id(), "label": name, "plan": plan,
            "axis": dict(axis or {}), "metric": dict(metric or {}),
            "points": list(points), "counts": _counts(points), "note": note,
            "state": state, "created": int(time.time())}


def _counts(points):
    counts = {"done": 0, "failed": 0, "running": 0, "queued": 0}
    for p in points:
        status = str(p.get("status") or "queued")
        if status == "completed":
            counts["done"] += 1
        elif status in ("failed", "cancelled"):
            counts["failed"] += 1
        elif status == "queued":
            counts["queued"] += 1
        else:
            counts["running"] += 1
    return counts


def save(root, group):
    """组清单落盘（``<data>/groups/<id>.json``）：进程重启后仍能读。"""
    path = _path(root, group["id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(path, group)
    return path


def read(root, gid):
    return read_json(_path(root, gid))


def _path(root, gid):
    from pathlib import Path
    ident = str(gid)
    if not re.fullmatch(r"[\w.-]+", ident) or ".." in ident:
        raise MechaError("非法组 id", kind="bad_group")
    return Path(root) / (ident + ".json")


class ScanGroups:
    def __init__(self, root, jobs, commands, submit_run):
        self.root, self.jobs, self.commands = root, jobs, commands
        self.submit_run = submit_run
        self._lock = RLock()

    def submit(self, points, configs, *, name=None, axis=None, metric=None, plan=None,
               group_id=None, note=None, max_wall_s=None, device="local"):
        if max_wall_s is not None:
            max_wall_s = float(max_wall_s)
            if not isfinite(max_wall_s) or max_wall_s <= 0.:
                raise MechaError("max_wall_s 须为有限正数", kind="bad_group")
        deadline = None if max_wall_s is None else time.monotonic() + max_wall_s
        with self._lock:
            old = self._read(group_id) if group_id else None
            if old is not None:
                if old["state"] in ("queued", "running"):
                    raise MechaError("组结束后可以追加扫描点", kind="group_busy")
                changes = (("axis", axis), ("metric", metric), ("plan", plan))
                if any(value is not None and value != old[key] for key, value in changes):
                    raise MechaError("追加时沿用组的参数轴、观测量和预设", kind="bad_group")
                axis, metric, plan = (old[key] for key, _ in changes)
            preset = PLANS.get(plan) or {}
            metric = metric if metric is not None else preset.get("metric", {
                "path": "final_top_pop", "label": "末态最大布居", "unit": "1"})
            if not metric.get("path"):
                raise MechaError("metric.path 须指定结果字段", kind="bad_group")
            rows = list(old["points"]) if old else []
            first = len(rows)
            rows.extend(dict(x=point.get("x"), label=point.get("label") or f"点 {i + 1}",
                             run_id=None, status="queued", y=None, error=None,
                             **({'coords': point['coords']} if 'coords' in point else {}))
                        for i, point in enumerate(points, start=first))
            group = manifest(name or (old or {}).get("label") or preset.get("label", "参数扫描"),
                             axis if axis is not None else preset.get("axis"), metric, rows,
                             plan=plan, group_id=group_id, state="queued",
                             note=note if note is not None else (old or {}).get("note"))
            if old:
                group["created"] = old["created"]
            group["max_wall_s"] = max_wall_s
            job = self.jobs.submit(
                lambda context: self._run(group, first, configs, device, deadline, context),
                command="submit_group", stage="queued",
                result_adapter=lambda state: JobOutcome(JobState(state)))
            group["job_id"] = job.id
            try:
                save(self.root, group)
            except Exception:
                self.jobs.cancel(job.id)
                raise
            return {key: group[key] for key in ("state", "counts", "note", "max_wall_s")} | {
                "ok": True, "accepted": True, "group_id": group["id"]}

    def _save(self, group):
        group["counts"] = _counts(group["points"])
        save(self.root, group)

    def _run(self, group, first, configs, device, deadline, context):
        # Admission holds the lock until the queued manifest is durable.
        with self._lock:
            if context.cancelled:
                return "cancelled"
        timer = None
        if deadline is not None:
            timer = Timer(max(0., deadline - time.monotonic()), context.request_cancel)
            timer.start()
        try:
            for i, config in enumerate(configs, start=first):
                if deadline is not None and time.monotonic() >= deadline:
                    context.request_cancel()
                if context.cancelled:
                    break
                self._run_point(group, i, config, device, context)
                with self._lock:
                    self._save(group)
                context.report_progress((i - first + 1) / len(configs), "参数扫描")
        finally:
            if timer is not None:
                timer.cancel()
        with self._lock:
            if context.cancelled and any(row["status"] in ("queued", "cancelled")
                                         for row in group["points"][first:]):
                self._end_pending(group, "cancelled", "组任务已取消")
            else:
                group["state"] = ("done" if all(r["status"] == "completed" for r in group["points"])
                                  else "failed")
            group.pop("running_point", None)
            self._save(group)
        return group["state"]

    def _run_point(self, group, i, config, device, context):
        row = group["points"][i]
        try:
            with self._lock:
                if context.cancelled:
                    return
                with operation("el.scan.run", child=True):
                    run = self.submit_run(config, device=device, group={"id": group["id"], "index": i})
                run_id = row["run_id"] = run["run_id"]
                row["status"] = group["state"] = "running"
                group["running_point"] = i
                self._save(group)
            job_id = self.commands.runs.get(run_id).job_id
            job = self.jobs.get(job_id)
            while not job.wait(0.1):
                if context.cancelled:
                    self.commands.cancel_run(run_id)
                    job.wait()
                    break
            record = self.commands.read_run(run_id)
            row["status"] = {"succeeded": "completed", "cancelled": "cancelled"}.get(
                record["status"], "failed")
            if row["status"] == "completed":
                row["y"] = metric_value(job.result, group["metric"])
                if isinstance(job.result, dict) and job.result.get('equilibrium'):
                    grid = job.result.get('twist_grid') or {}
                    row['equilibrium'] = {key: job.result[key] for key in
                                          ('E0', 'E_per_site', 'density', 'gap', 'gap2', 'S') if key in job.result}
                    row['equilibrium'].update({key: grid[key] for key in ('bands', 'chern', 'min_gap2') if key in grid})
                if row["y"] is None:
                    row.update(status="failed", error="结果缺少有效观测量 " + group["metric"]["path"])
            else:
                row["error"] = str(record.get("error") or row["status"])
        except Exception as exc:
            row.update(status="failed", error=str(exc)[:250])

    @staticmethod
    def _end_pending(group, state, error):
        for row in group["points"]:
            if row["status"] in ("queued", "running"):
                row.update(status=state, error=error)
        group.update(state=state, counts=_counts(group["points"]))
        group.pop("running_point", None)

    def _read(self, group_id):
        try:
            group = read(self.root, group_id)
        except FileNotFoundError:
            return None
        if group["state"] in ("queued", "running"):
            try:
                job = self.jobs.get(group.get("job_id"))
            except MechaError:
                self._end_pending(group, "failed", "组作业记录不可用")
            else:
                if job.state == JobState.CANCELLED:
                    self._end_pending(group, "cancelled", "组任务已取消")
                elif job.state not in (JobState.PENDING, JobState.RUNNING):
                    self._end_pending(group, "failed", job.error or "组作业已中断")
        return group

    def status(self, group_id):
        with self._lock:
            group = self._read(group_id)
            if group is None:
                raise MechaError("组不存在", kind="unknown_group")
            return group

    def list(self, limit=50):
        with self._lock:
            paths = sorted(self.root.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
            return [g for p in paths[:limit] if (g := self._read(p.stem)) is not None]

    def cancel(self, group_id):
        with self._lock:
            group = self.status(group_id)
            requested = False
            if group["state"] in ("queued", "running"):
                cancel = self.jobs.cancel(group["job_id"])
                requested = cancel["cancel_requested"]
                if requested and cancel["state_before"] == "pending":
                    self._end_pending(group, "cancelled", "组任务已取消")
                    self._save(group)
            return dict(ok=True, group_id=group_id, cancel_requested=requested,
                        running_point=group.get("running_point"))
