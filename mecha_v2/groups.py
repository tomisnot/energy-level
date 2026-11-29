"""编排组：把一次参数扫描的成员卡片聚成一份清单（组卡片的数据源）。

设计口径（与运行卡片同一层）：
  · 组**不是**新的运行类型：成员卡片原样保留，组只是 metadata.group 的聚合；
  · 清单由**提交方**（`el_submit_group`）在跑完后写入每条成员卡片的 meta，
    因此组卡片的数据和成员卡片同源、不会漂；
  · 每个点都记 status 与错误原因：失败的点必须留空并说明，不能悄悄消失。
"""
import secrets
import time

#: 已知编排形态：给定默认轴名与取哪个量。自定义编排可以只传 metric，不传 plan。
PLANS = {
    'rr_curve': dict(label='RR 曲线',
                     axis=dict(name='hold_us', unit='µs'),
                     metric=dict(path='final_top_pop', key=None,
                                 label='存活概率', unit='1')),
    'stirab': dict(label='STIRAP 迁移',
                   axis=dict(name='rabi_mhz', unit='MHz'),
                   metric=dict(path='final_top_pop', key=None,
                               label='末态布居', unit='1')),
}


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
    return {"id": group_id or new_id(), "label": name, "plan": plan,
            "axis": dict(axis or {}), "metric": dict(metric or {}),
            "points": list(points), "counts": counts, "note": note,
            "state": state, "created": int(time.time())}


def save(root, group):
    """组清单落盘（``<data>/groups/<id>.json``）：进程重启后仍能读。"""
    import json
    from mecha.persistence import atomic_json
    path = _path(root, group["id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(path, group)
    return path


def read(root, gid):
    import json
    from mecha.persistence import read_json
    return read_json(_path(root, gid))


def _path(root, gid):
    from pathlib import Path
    ident = str(gid)
    if not ident or "/" in ident or "\\" in ident or ".." in ident:
        raise ValueError("非法组 id")
    return Path(root) / (ident + ".json")
