"""Scan tools share run IDs, persisted input and cooperative job cancellation."""
import sys
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mecha.authority import Mode
from mecha_v2.bridge import V2Bridge
from mecha_v2.groups import PLANS, manifest, metric_value
from remote_compute.client import RemoteRunCancelled


class GroupTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.bridge = V2Bridge.for_gui(el_root=ROOT, data_root=folder.name, mode=Mode.AI)
        self.addCleanup(self.bridge.close)
        self.inputs = {
            "system": {"dynamic.time_ns": {"end": 10., "samples": 5}, "dynamic.decay_index": 1},
            "solve": {"dynamic.method": "mixed",
                      "groups.list": [{"n": 60, "l": 0, "j": .5, "ms": [.5]}]},
        }
        self.inputs["system"]["dynamic.psi_single"] = self.call("query_levels", **self.inputs)["states"][0]["key"]

    def call(self, name, **args):
        reply = self.bridge._software.toolhost.call(name, args)
        self.assertFalse(reply.get("is_error"), reply.get("error"))
        return reply["value"]

    def wait(self, gid):
        deadline = time.monotonic() + 30.
        while time.monotonic() < deadline:
            group = self.call("read_group", group_id=gid)
            if group["state"] in ("done", "failed", "cancelled"):
                return group
            time.sleep(.05)
        self.fail(f"组未收尾 {group!r}")

    def test_metric_value(self):
        summary = {"final_top_pop": {"a": .2, "b": .7}, "recapture_probability": [.6, .4]}
        self.assertEqual(metric_value(summary, {"path": "final_top_pop"}), .7)
        self.assertEqual(metric_value(summary, PLANS["rr_curve"]["metric"]), .4)
        self.assertIsNone(metric_value({"final_top_pop": {"a": 1.}}, PLANS["rr_curve"]["metric"]))

    def test_manifest_counts(self):
        group = manifest("扫描", {"name": "x"}, {"label": "y"}, [
            {"status": "completed"}, {"status": "failed"}, {"status": "running"}, {"status": "queued"}])
        self.assertEqual(group["counts"], {"done": 1, "failed": 1, "running": 1, "queued": 1})

    def test_cancel_group_stops_queue(self):
        started = Event()

        def worker(_client, params, *, cancel, **options):
            started.set()
            self.assertTrue(cancel.wait(8))
            raise RemoteRunCancelled("test", "组取消", local=True)

        with patch("remote_compute.client.RemoteClient.run", worker):
            submitted = self.call("submit_group", points=[{"x": i} for i in range(4)], **self.inputs)
            self.assertTrue(submitted["accepted"])
            self.assertEqual(submitted["state"], "queued")
            self.assertTrue(started.wait(5))
            self.assertTrue(self.call("cancel_group", group_id=submitted["group_id"])["cancel_requested"])
            group = self.wait(submitted["group_id"])
        self.assertEqual(group["state"], "cancelled")
        self.assertEqual([p["status"] for p in group["points"]], ["cancelled"] * 4, group)
        self.assertEqual(sum(bool(p["run_id"]) for p in group["points"]), 1)

    def test_max_wall_stops_queue(self):
        def worker(_client, params, *, cancel, **options):
            self.assertTrue(cancel.wait(8))
            raise RemoteRunCancelled("test", "组超时", local=True)

        with patch("remote_compute.client.RemoteClient.run", worker):
            out = self.call("submit_group", points=[{"x": i} for i in range(3)],
                            max_wall_s=.3, **self.inputs)
            self.assertEqual(out["max_wall_s"], .3)
            group = self.wait(out["group_id"])
        self.assertEqual(group["state"], "cancelled")
        self.assertEqual([p["status"] for p in group["points"]], ["cancelled"] * 3, group)

    def test_submit_and_append_reuse_run_command(self):
        out = self.call("submit_group", points=[{"x": 1}], **self.inputs)
        gid = out["group_id"]
        first = self.wait(gid)
        self.assertEqual(first["state"], "done", first)
        rid = first["points"][0]["run_id"]
        self.call("submit_group", group_id=gid, **self.inputs, points=[
            {"x": 2, "spec_patch": {"dynamic.time_ns": [0., 1., 12.]}}])
        group = self.wait(gid)
        self.assertEqual(group["state"], "done", group)
        self.assertEqual(group["counts"]["done"], 2)
        self.assertEqual(group["points"][0]["run_id"], rid)
        second = group["points"][1]["run_id"]
        run = self.bridge.runs.public(second)
        self.assertEqual(run["capability"], "run")
        self.assertEqual(run["metadata"]["group"], {"id": gid, "index": 1})
        self.assertNotIn("group", self.bridge.el_results.cards.meta(second))
        spec = self.call("read_spec", run_id=second, split=True)["spec"]
        self.assertEqual(spec["system"]["dynamic.time_ns"], [0., 1., 12.])


if __name__ == "__main__":
    unittest.main(verbosity=2)
