# -*- coding: utf-8 -*-
"""Web 编排组视觉预览：用真实运行记录拼出"计算中 / 完成"两种组文件夹。

不跑物理引擎、不写运行存档；只代理真实 /api/runs 并改状态，供截图自查。
用法：
    python scripts/preview_group_ui.py --case running --port 8801
    python scripts/preview_group_ui.py --case done --port 8802
然后浏览器打开打印出的地址；点左侧另一个组可看另一种状态。
"""
import argparse
import copy
import json
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "web" / "run_monitor"


def fetch_runs(source):
    with urlopen(source + "/api/runs", timeout=20) as response:
        payload = json.loads(response.read().decode("utf8"))
    return [r for r in payload.get("runs", []) if r.get("id") and r.get("run")]


def pick_groups(runs):
    groups = {}
    for r in runs:
        g = r.get("group") or {}
        gid = g.get("id")
        if gid and isinstance(g.get("points"), list):
            groups.setdefault(gid, {"group": copy.deepcopy(g), "records": []})
            groups[gid]["records"].append(r)
    ordered = sorted(groups.values(), key=lambda item: max(
        (r.get("created_at") or 0) for r in item["records"]), reverse=True)
    return [g for g in ordered if len(g["group"]["points"]) >= 3]


def count(points):
    out = {"done": 0, "failed": 0, "running": 0, "queued": 0}
    for p in points:
        status = str(p.get("status") or "queued")
        if status == "completed":
            out["done"] += 1
        elif status in ("failed", "cancelled"):
            out["failed"] += 1
        elif status == "queued":
            out["queued"] += 1
        else:
            out["running"] += 1
    return out


def make_running(item, record_status=True):
    """把一组改成"前两格完成、第三格计算中、其余排队"的照片状态。"""
    g = item["group"]
    pts = g["points"]
    for i, p in enumerate(pts):
        p["status"] = "completed" if i < 2 else ("running" if i == 2 else "queued")
        if p["status"] != "completed":
            p["y"] = None
        p.pop("error", None)
    g["state"] = "running"
    g["counts"] = count(pts)
    g["running_point"] = 2
    by_id = {r["id"]: r for r in item["records"]}
    for i, p in enumerate(pts):
        r = by_id.get(p.get("run_id"))
        if r is None:
            continue
        r["group"] = g
        r.setdefault("metadata", {})["group"] = g
        if record_status:
            r["status"] = p["status"] if p["status"] in ("completed", "failed", "cancelled") else (
                "running" if p["status"] == "running" else "completed")
        if p["status"] == "running":
            r.update(status="running", progress=37.0, stage="回传结果 12.3 / 54.0 MB",
                     elapsed="00:42", result_version=0, finished_at=None)
        elif p["status"] == "completed":
            r.update(status="completed", progress=100.0, stage="evolve done")


def make_done(item):
    g = item["group"]
    for p in g["points"]:
        p["status"] = "completed"
        p.pop("error", None)
    g["state"] = "done"
    g["counts"] = count(g["points"])
    g.pop("running_point", None)
    for r in item["records"]:
        r["group"] = g
        r.setdefault("metadata", {})["group"] = g
        r.update(status="completed", progress=100.0, stage="evolve done")


def build(source, case):
    runs = fetch_runs(source)
    candidates = pick_groups(runs)
    if len(candidates) < 2:
        raise SystemExit("需要至少两个完整编排组才能同时展示两种状态；先跑两轮 submit_group")
    primary, secondary = candidates[0], candidates[1]
    if case == "running":
        make_running(primary)
        make_done(secondary)
    else:
        make_done(primary)
        make_running(secondary)
    group_runs = primary["records"] + secondary["records"]
    standalone = [r for r in runs if not (r.get("group") or {}).get("id")][:4]
    return group_runs + standalone


def server(source, case, port):
    data = build(source, case)

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(STATIC), **kwargs)

        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path.split("?")[0] == "/api/runs":
                body = json.dumps({"ok": True, "runs": data}, ensure_ascii=False).encode("utf8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path.startswith("/api/runs/") and self.path.endswith("/result"):
                body = json.dumps({"ok": True, "visualization": None,
                                   "preview": {"status": "no_result"},
                                   "artifact_available": False},
                                  ensure_ascii=False).encode("utf8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            super().do_GET()

    httpd = ThreadingHTTPServer(("127.0.0.1", int(port)), Handler)
    print("GROUP_UI_PREVIEW=http://127.0.0.1:%d/  case=%s" % (httpd.server_address[1], case),
          flush=True)
    httpd.serve_forever()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="http://127.0.0.1:60625")
    parser.add_argument("--case", choices=("running", "done"), default="running")
    parser.add_argument("--port", type=int, default=8801)
    args = parser.parse_args()
    server(args.source, args.case, args.port)


if __name__ == "__main__":
    main()
