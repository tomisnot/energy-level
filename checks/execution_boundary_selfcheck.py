"""EL's real small manybody path through tools, jobs, GUI ops and engine threads."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import Mock, call, patch

from mecha.authority import Mode
from mecha.operations import current_operation_id
from mecha_v2.bridge import V2Bridge
from mecha_v2.engine import ElEngine, _watch_run_progress
from mecha_v2.tools import build_tool_registry
from remote_compute.client import RemoteClient
from src.core import protocol


class ProgressPublicationTests(unittest.TestCase):
    def test_only_changes_are_written_and_failed_writes_are_retried(self):
        progress = [0.0, 0, 0, '装配']
        samples = iter([(0.0, '装配'), (0.0, '装配'), (0.0, '初始化'),
                        (0.0, '初始化'), (0.0, '初始化'), (0.5, '初始化')])

        def wait(_timeout):
            sample = next(samples, None)
            if sample is None:
                return True
            progress[0], progress[3] = sample
            return False

        runs = Mock()
        runs.progress.side_effect = [None, OSError('transient write failure'), None, None]
        _watch_run_progress(runs, 'run-id', progress, Mock(wait=wait))
        self.assertEqual(runs.progress.call_args_list, [
            call('run-id', fraction=0.0, stage='装配'),
            call('run-id', fraction=0.0, stage='初始化'),
            call('run-id', fraction=0.0, stage='初始化'),
            call('run-id', fraction=0.05, stage='初始化'),
        ])


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.engine = ElEngine.__new__(ElEngine)
        self.engine._el_root = Path(self.folder.name)
        self.engine._atom = "Rubidium87"
        self.engine._protocol = protocol
        self.engine._cache = None
        self.engine._pool = ThreadPoolExecutor(max_workers=1)
        self.addCleanup(self.engine._pool.shutdown)
        self.engine._schema = self.engine._build_schema()
        self.bridge = V2Bridge._assembled(el_root=Path(__file__).resolve().parent.parent,
            data_root=self.folder.name, data_dir_name=".mecha", mode=Mode.OPEN,
            engine=self.engine, cache=None)
        self.addCleanup(self.bridge.close)
        self.tools = build_tool_registry(self.engine, self.bridge._gate,
            self.bridge._surface, self.bridge.authority,
            self.bridge._channel_for("ai"), self.bridge.jobs)
        self.config = {"dynamic.mode": 2, "dynamic.t_max": 1., "dynamic.npts": 5,
            "manybody.solver": "ed", "manybody.calib": {
                "atoms": [{"id": 0, "pos": [0., 0., 0.], "Omega_mhz": 1.},
                          {"id": 1, "pos": [6., 0., 0.], "Omega_mhz": 1.}], "pairs": []}}
        self.bridge.write_many(self.config)

    def test_sync_and_gui_paths_keep_source_and_one_card(self):
        ai = self.tools.execute("run_sim", {})
        self.assertFalse(ai["is_error"], ai)
        value = ai["value"]
        refs = value.get("result_ref") or {}
        self.assertEqual(refs.get("kind"), "collection")
        self.assertTrue(any(item.get("kind") == "el_card" for item in refs.get("items", [])))
        query = self.bridge.monitor.query_operation(value["operation_id"])
        self.assertTrue(query["result_refs"])
        ops = [event["op"] for event in query["history"]["events"]]
        self.assertEqual(ops.count("execution.started"), 1)
        self.assertEqual(ops.count("execution.finished"), 1)
        # describe must not decode the pickle payload.
        original = self.bridge.ops.load_artifact
        self.bridge.ops.load_artifact = lambda aid: (_ for _ in ()).throw(
            AssertionError("describe read the artifact payload"))
        try:
            artifact = next(item for item in refs["items"]
                            if item.get("kind") == "el_artifact")
            self.assertEqual(self.bridge.results.describe(artifact)["availability"],
                             "available")
        finally:
            self.bridge.ops.load_artifact = original
        run = self.engine.runs.public(value["run_id"])
        self.assertEqual(run["status"], "succeeded")
        self.assertEqual(run["operation_id"], value["operation_id"])
        self.assertEqual(run["view_ref"]["id"], value["run_id"])
        artifact = self.bridge.artifacts.describe(value["artifact_id"])
        self.assertEqual(artifact["availability"], "available")
        self.assertTrue(self.bridge.artifacts.verify(value["artifact_id"])["verified"])
        self.assertEqual(run["metadata"]["actor"], "ai")
        prepared = self.bridge.ops.prepare(actor="gui", reason="GUI trial")
        with ThreadPoolExecutor(max_workers=1) as pool:
            gui = pool.submit(self.bridge.ops.execute, prepared).result(timeout=20)
        self.assertTrue(gui["ok"], gui)
        run = self.engine.runs.public(gui["run_id"])
        self.assertEqual(run["operation_id"], prepared["operation_id"])
        self.assertEqual(run["metadata"]["actor"], "gui")
        self.assertEqual(len(self.engine.runs.list()), 2)
        self.assertEqual(current_operation_id(), "")

    def test_background_freezes_nested_input_and_keeps_identity_across_both_threads(self):
        together = threading.Barrier(2, timeout=25)
        original = RemoteClient.run

        def observe_worker(client, params, *, on_prepared, **options):
            def prepared(data):
                on_prepared(data)
                # Both child processes must prepare a RunSpec before the first
                # job can return, even if mecha starts the threads serially.
                together.wait()
            return original(client, params, on_prepared=prepared, **options)

        with patch.object(RemoteClient, "run", observe_worker):
            submissions = [self.tools.execute("submit_job", {})["value"]]
            changed = deepcopy(self.config["manybody.calib"])
            changed["atoms"][0]["Omega_mhz"] = 9.
            self.bridge.write("manybody.calib", changed)
            submissions.append(self.tools.execute("submit_job", {})["value"])
            for submitted, omega in zip(submissions, (1., 9.)):
                job_id = self.engine.runs.get(submitted["run_id"]).job_id
                job = self.bridge.jobs.get(job_id)
                self.assertTrue(job.wait(35))
                self.assertTrue(job.result and job.result["ok"], job.error)
                self.assertIsNotNone(job.result_ref)
                detail = self.engine.runs.read_view(submitted["run_id"])
                self.assertEqual(detail["model"]["omega"][0], omega)
                record = self.engine.runs.public(submitted["run_id"])
                self.assertEqual(record["operation_id"], submitted["operation_id"])
                self.assertEqual(job.operation.id, submitted["operation_id"])

    def test_denied_before_run_or_job_and_failure_keeps_correlated_card(self):
        self.bridge.authority.switch_mode(Mode.LOCKED, side="human")
        for name in ("run_sim", "submit_job"):
            self.assertTrue(self.tools.execute(name, {})["is_error"])
        self.assertEqual(self.bridge.jobs.list(), [])
        self.assertEqual(len(self.engine.runs.list()), 0)
        self.bridge.authority.switch_mode(Mode.OPEN, side="human")
        prepared = self.bridge.ops.prepare(actor="gui", reason="denied at execute")
        self.bridge.authority.switch_mode(Mode.LOCKED, side="human")
        with self.assertRaises(Exception):
            self.bridge.ops.execute(prepared)
        self.assertEqual(self.engine.runs.public(prepared["run_id"])["status"], "cancelled")
        self.bridge.authority.switch_mode(Mode.OPEN, side="human")
        self.bridge.write("manybody.want", "gs")
        self.bridge.write("manybody.eq_backend", "ed")
        self.bridge.write("manybody.mps_order", [0, 1])
        failed = self.tools.execute("run_sim", {})
        self.assertTrue(failed["is_error"])
        records = self.engine.runs.list()
        self.assertEqual(len(records), 2)
        self.assertEqual({r["status"] for r in records}, {"cancelled", "failed"})
        self.assertTrue(all(r["view_ref"]["kind"] == "el_card" for r in records))


if __name__ == "__main__":
    unittest.main()
