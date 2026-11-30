"""编排组：清单/指标提取 + 一次真实的组提交（成员卡片带 group）。"""
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mecha.authority import Mode                       # noqa: E402
from mecha.gate import Channel                         # noqa: E402
from mecha.toolhost import LocalToolHost               # noqa: E402
from mecha_v2.bridge import V2Bridge, _build_gui_tools  # noqa: E402
from mecha_v2.groups import manifest, metric_value     # noqa: E402

EL_ROOT = str(Path(__file__).resolve().parents[1])


class GroupTests(unittest.TestCase):
    def test_metric_value(self):
        summary = {"final_top_pop": {"a": 0.2, "b": 0.7},
                   "observables": {"k_mean_per_um": [1.0, 2.0]}}
        self.assertEqual(metric_value(summary, {"path": "final_top_pop"}), 0.7)
        self.assertEqual(metric_value(summary, {"path": "final_top_pop", "key": "a"}), 0.2)
        self.assertEqual(metric_value(summary, {"path": "observables.k_mean_per_um"}), 2.0)
        self.assertIsNone(metric_value(summary, {"path": "nope"}))

    def test_manifest_counts(self):
        g = manifest("扫描", {"name": "x"}, {"label": "y"}, [
            {"x": 0, "status": "completed", "y": 1.0},
            {"x": 1, "status": "failed", "y": None, "error": "boom"},
            {"x": 2, "status": "running", "y": None}])
        self.assertEqual(g["counts"],
                         {"done": 1, "failed": 1, "running": 1, "queued": 0})
        self.assertTrue(g["id"].startswith("g-"))
        self.assertEqual(g["points"][1]["error"], "boom")

    def test_cancel_group_stops_queue(self):
        """取消要**连队列一起算**：以前杀掉一格它会自动推进下一格。"""
        bridge = V2Bridge.for_gui(el_root=EL_ROOT, data_root=tempfile.mkdtemp(prefix="grpcancel_"))
        try:
            bridge.write_many({
                "groups.list": [dict(n=5, l=0, j=0.5, Fs=[[2, 2]]),
                                dict(n=6, l=1, j=1.5, Fs=[[3, 2]])],
                "field.B_gauss": 21.7, "field.E_vpcm": 0.0, "dynamic.mode": 0,
                "dynamic.method": "mixed", "dynamic.t_max": 40.0,
                "dynamic.npts": 21, "dynamic.decay_index": 1},
                reason="组取消判据", actor="gui")
            ai = Channel("ai")
            host = LocalToolHost(_build_gui_tools(bridge._engine, bridge._gate,
                                                 bridge._authority, ai, bridge.jobs))
            bridge.switch_mode(Mode.AI, actor="human")

            def call(tool, **kw):
                out = host.call(tool, kw)
                self.assertFalse(out.get("is_error"), out.get("error"))
                return out["value"]

            states = call("query_levels")["states"]
            call("set_config", key="dynamic.psi_single", value=states[0]["key"],
                 reason="初态")
            out = call("submit_group", name="取消测试",
                       points=[{"label": "p%d" % i, "x": i,
                                "spec_patch": {"dynamic.t_max": 20.0 + i}} for i in range(4)])
            cancelled = call("cancel_group", group_id=out["group_id"])
            self.assertTrue(cancelled["cancel_requested"])
            deadline = time.time() + 90
            while time.time() < deadline:
                g = call("read_group", group_id=out["group_id"])
                if g.get("state") in ("done", "failed", "cancelled") and not g["counts"]["running"]:
                    break
                time.sleep(0.2)
            else:
                self.fail("取消后组没有停下来：%r" % (g,))
            # 最关键的一条：取消之后**没有**继续把队列里的点跑掉
            self.assertFalse(g["counts"]["queued"], g)
            started = [p for p in g["points"] if p.get("run_id")]
            self.assertLessEqual(len(started), 2, g)
            self.assertEqual(g["state"], "cancelled", g)
        finally:
            bridge.close()
    def test_max_wall_stops_queue(self):
        """受时限扫描：到点自动取消剩余队列，且**不硬杀**（走同一套取消）。"""
        bridge = V2Bridge.for_gui(el_root=EL_ROOT, data_root=tempfile.mkdtemp(prefix="grpwall_"))
        try:
            bridge.write_many({
                "groups.list": [dict(n=5, l=0, j=0.5, Fs=[[2, 2]]),
                                dict(n=6, l=1, j=1.5, Fs=[[3, 2]])],
                "field.B_gauss": 21.7, "dynamic.mode": 0, "dynamic.method": "mixed",
                "dynamic.t_max": 3000.0, "dynamic.npts": 301, "dynamic.decay_index": 1},
                reason="时限判据", actor="gui")
            ai = Channel("ai")
            host = LocalToolHost(_build_gui_tools(bridge._engine, bridge._gate,
                                                 bridge._authority, ai, bridge.jobs))
            bridge.switch_mode(Mode.AI, actor="human")

            def call(tool, **kw):
                out = host.call(tool, kw)
                self.assertFalse(out.get("is_error"), out.get("error"))
                return out["value"]

            st = call("query_levels")["states"]
            call("set_config", key="dynamic.psi_single", value=st[0]["key"], reason="初态")
            out = call("submit_group", name="限时", max_wall_s=2.0,
                       points=[{"label": "p%d" % i, "x": i} for i in range(4)])
            self.assertAlmostEqual(out["max_wall_s"], 2.0)
            deadline = time.time() + 90
            while time.time() < deadline:
                g = call("read_group", group_id=out["group_id"])
                if g.get("state") in ("done", "failed", "cancelled") and not g["counts"]["running"]:
                    break
                time.sleep(0.2)
            else:
                self.fail("时限到点后组没有停：%r" % (g,))
            self.assertEqual(g["state"], "cancelled", g)
            self.assertFalse(g["counts"]["queued"], g)
            started = [p for p in g["points"] if p.get("run_id")]
            self.assertLessEqual(len(started), 2, g)
        finally:
            bridge.close()
    def test_submit_group_end_to_end(self):
        bridge = V2Bridge.for_gui(el_root=EL_ROOT, data_root=tempfile.mkdtemp(prefix="grpchk_"))
        try:
            bridge.write_many({
                "groups.list": [dict(n=5, l=0, j=0.5, Fs=[[2, 2]]),
                                dict(n=6, l=1, j=1.5, Fs=[[3, 2]])],
                "field.B_gauss": 21.7, "field.E_vpcm": 0.0, "dynamic.mode": 0,
                "dynamic.method": "mixed", "dynamic.t_max": 40.0,
                "dynamic.npts": 21, "dynamic.decay_index": 1},
                reason="组判据", actor="gui")
            ai = Channel("ai")
            host = LocalToolHost(_build_gui_tools(bridge._engine, bridge._gate,
                                                 bridge._authority, ai, bridge.jobs))
            bridge.switch_mode(Mode.AI, actor="human")

            def call(tool, **kw):
                out = host.call(tool, kw)
                self.assertFalse(out.get("is_error"), out.get("error"))
                return out["value"]

            states = call("query_levels")["states"]
            call("set_config", key="dynamic.psi_single", value=states[0]["key"],
                 reason="初态")
            call("set_drive", src=states[0]["key"], tgt=states[1]["key"],
                 rabi_mhz=30, pol="π", duration_ns=20, atom="single")
            out = call("submit_group", name="脉宽扫描", axis={"name": "t_max_ns", "unit": "ns"},
                       points=[{"label": "t=40", "x": 40,
                                "spec_patch": {"dynamic.t_max": 40.0}},
                               {"label": "t=60", "x": 60,
                                "spec_patch": {"dynamic.t_max": 60.0}}])
            # ① 先受理：立刻拿到 group_id（不再等整组跑完，也不再超时无 id）
            self.assertTrue(out["accepted"], out)
            self.assertTrue(out["group_id"])
            self.assertEqual(out["state"], "queued")
            # ② 轮询到终态
            deadline = time.time() + 120
            g = out
            while time.time() < deadline:
                g = call("read_group", group_id=out["group_id"])
                if g.get("state") in ("done", "failed", "cancelled"):
                    break
                time.sleep(0.2)
            self.assertEqual(g["state"], "done", g)
            self.assertEqual(g["counts"]["done"], 2, g)
            self.assertTrue(all(p["run_id"] for p in g["points"]))
            # 组清单写回每条成员卡片，并经 describe 下发（Web 靠它折叠）
            run_id = g["points"][0]["run_id"]
            card = bridge._engine.el_results.cards.meta(run_id)
            self.assertEqual(card["group"]["id"], out["group_id"])
            self.assertEqual(len(card["group"]["points"]), 2)
            describe = bridge._engine.runs.view(run_id)["describe"]
            self.assertEqual(describe["group"]["id"], out["group_id"])
            self.assertEqual(describe["group"]["counts"]["done"], 2)
        finally:
            bridge.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
