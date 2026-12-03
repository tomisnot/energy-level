"""Run an actual worker process through ElEngine's standard-stream transport."""
import json
import os
import sys
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from mecha.errors import InvalidSpec
from mecha.surface import ExecutionContext
from mecha.authority import Mode
from mecha_v2.bridge import V2Bridge
from mecha_v2.engine import ElEngine
from remote_compute.device import SshDevice
from remote_compute.__main__ import main as cli_main, sync
from remote_compute.wire import code_version
from src.core import protocol


def check_checkpoints(engine, root):
    engine._protocol = protocol
    local = root / "local-checkpoints"
    remote = root / "ELCompute" / "checkpoints"
    params = {
        "dynamic.mode": 2, "dynamic.time_ns": {"end": 0.30, "samples": 4},
        "manybody.solver": "tdvp-dense", "manybody.max_step_ns": 0.05,
        "manybody.psi0": "rggg", "manybody.mps_order": [0, 1, 2, 3],
        "manybody.calib": {
            "atoms": [{"id": i, "pos": [6 * i, 0, 0], "Omega_mhz": 0.6} for i in range(4)],
            "pairs": [{"i": i, "j": i + 1, "J": 0.2} for i in range(3)],
        },
    }

    def run(device, **settings):
        return engine.run(dict(params, **settings), context=ExecutionContext(), device=device)

    def missing(device, directory, name):
        try:
            run(device, **{"manybody.psi0_checkpoint": name})
        except InvalidSpec as exc:
            assert exc.kind == "checkpoint_not_found", exc
            assert all(value in str(exc) for value in (device, name, str(directory / name), "SCP"))
        else:
            raise AssertionError("续跑误读了另一台设备上的文件")

    with patch.dict(os.environ, {"EL_CHECKPOINT_DIR": str(local)}):
        name = "split/part1.h5"
        first = run("slm", **{"manybody.checkpoint_out": name,
                             "manybody.checkpoint_every_ns": 0.08,
                             "manybody.return_state": True})
        receipt = first["checkpoints"]
        assert receipt["device"] == "slm" and receipt["saved"] == name
        assert Path(receipt["directory"]) == remote
        assert (remote / name).is_file() and not (local / name).exists()
        assert receipt["periodic"] and all((remote / item).is_file() for item in receipt["periodic"])
        remote_next = run("slm", **{"manybody.psi0_checkpoint": name})
        assert remote_next["checkpoints"]["input"] == name
        missing("local", local, name)

        local_name = "split/local.h5"
        local_save = run("local", **{"manybody.checkpoint_out": local_name})
        assert local_save["checkpoints"]["saved"] == local_name
        missing("slm", remote, local_name)
        copy2(local / local_name, remote / local_name)
        remote_copied = run("slm", **{"manybody.psi0_checkpoint": local_name})
        local_next = run("local", **{"manybody.psi0_checkpoint": local_name})

    def load_result(summary):
        return engine.el_results.load_artifact(summary["artifact_id"])[1]

    assert "state" not in load_result(first)  # Remote HDF5 is the native state.
    assert first["diagnostics"]["max_chi"] == local_save["diagnostics"]["max_chi"]
    assert first["diagnostics"]["chi_actual_max"] > 0
    expected = load_result(local_next)["pops_atom"]
    np.testing.assert_allclose(load_result(remote_next)["pops_atom"], expected, atol=1e-10)
    np.testing.assert_allclose(load_result(remote_copied)["pops_atom"], expected, atol=1e-10)


def check_model_inputs(engine, root, params):
    engine._protocol = protocol
    model_dir = root / "submitter-calib"
    model_dir.mkdir()
    model = params["manybody.calib"]
    file_model = {**model, "pairs": [{"i": 0, "j": 1, "J": "0.5+0.25j"}]}
    (model_dir / "model.json").write_text(json.dumps(file_model), encoding="utf-8")
    file_params = dict(params, **{"manybody.build": {"source": "file", "file": "model.json"}})
    del file_params["manybody.calib"]
    with patch.dict(os.environ, {"EL_CALIB_DIR": str(model_dir)}):
        local = engine.run(file_params, context=ExecutionContext(), device="local")
        remote = engine.run(file_params, context=ExecutionContext(), device="slm")
    assert local["final_top_pop"] == remote["final_top_pop"]
    assert "manybody.calib" not in file_params
    assert remote["remote_job_id"]

    stale_build = dict(params, **{"manybody.build": {"source": "file", "file": "missing.json"}})
    assert engine.run(stale_build, context=ExecutionContext(), device="slm")["ok"]

    invalid = dict(params, **{"manybody.calib": {"atoms": [], "pairs": []}})
    failures = []
    for device in ("local", "slm"):
        try:
            engine.run(invalid, context=ExecutionContext(), device=device)
        except InvalidSpec as exc:
            failures.append(exc.to_failure())
        else:
            raise AssertionError("Accepted an empty model")
    assert failures[0] == failures[1] and failures[0]["info"]["kind"] == "build_failed"


def check_reconnect(engine, root, params):
    # Fail to connect, drop the first live attachment, then cut a result stream
    # short. The next attachment must land the original result exactly once.
    proxy = root / "drop_connection.py"
    proxy.write_text("""
import json
import subprocess
import sys
from pathlib import Path

counter, job_id = sys.argv[1:]
counter = Path(counter)
attempt = int(counter.read_text()) + 1 if counter.exists() else 1
counter.write_text(str(attempt))
if attempt == 1:
    sys.exit(255)
assert attempt <= 4, "client did not recover after the injected failures"
argv = [sys.executable, "-u", "-m", "remote_compute.jobs", "attach", job_id]
if attempt == 4:
    sys.exit(subprocess.run(argv).returncode)
with subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as p:
    p.stdin.write(sys.stdin.buffer.readline())
    p.stdin.flush()
    try:
        while line := p.stdout.readline():
            frame = json.loads(line)
            if attempt == 2 and frame["kind"] == "started":
                sys.stdout.buffer.write(line)
                break
            if frame["kind"] == "input":
                p.stdout.read(frame["size"])
            if attempt == 3 and frame["kind"] == "result":
                sys.stdout.buffer.write(line + p.stdout.read(8))
                break
        else:
            raise AssertionError("attachment returned no expected frame")
    finally:
        p.kill()
sys.exit(255)
""", encoding="utf-8")
    counter = root / "attempts"

    def command(device, args):
        return [sys.executable, "-u", str(proxy), str(counter), args[-1]]

    jobs = root / "ELCompute" / "jobs"
    before = set(jobs.iterdir())
    with patch.object(SshDevice, "command", command):
        summary = engine.run(params, context=ExecutionContext(), device="slm")
    job = jobs / summary["remote_job_id"]
    assert int(counter.read_text()) == 4
    assert summary["ok"] and set(jobs.iterdir()) - before == {job}
    assert (job / "result.zip").is_file() and not (job / "cancel").exists()


def main():
    params = {
        "dynamic.mode": 2, "dynamic.time_ns": {"end": 2.0, "samples": 9},
        "manybody.solver": "ed",
        "manybody.calib": {
            "atoms": [
                {"id": 0, "pos": [0, 0, 0], "Omega_mhz": 1.0},
                {"id": 1, "pos": [6, 0, 0], "delta_mhz": 0.3},
            ],
            "pairs": [{"i": 0, "j": 1, "J": 0.5 + 0.25j}],
        },
    }
    expected = protocol.evolve_run(protocol.build_run(None, params))
    with TemporaryDirectory() as directory:
        root = Path(directory)
        config_dir = root / "remote_compute"
        config_dir.mkdir()
        (config_dir / "devices.json").write_text(json.dumps({
            "slm": {"target": "test-host"},
        }), encoding="utf-8")
        engine = ElEngine.__new__(ElEngine)
        engine._el_root = root
        engine._atom = "Rubidium87"
        engine._pool = None
        engine._protocol = protocol
        engine._cache = None
        engine._schema = engine._build_schema()
        bridge = V2Bridge._assembled(el_root=root, data_root=root, data_dir_name=".mecha",
                                     mode=Mode.OPEN, engine=engine, cache=None)

        with patch.object(SshDevice, "command", side_effect=AssertionError("unexpected SSH")):
            local = engine.run(params, context=ExecutionContext())
        assert local["device"] == "local"

        engine._protocol = SimpleNamespace()  # A local fallback would fail.
        # Exercise the actual Windows command wrapper and byte streams with
        # local PowerShell in place of the network hop.
        powershell = SshDevice.powershell

        def local_command(device, source, **kwargs):
            return powershell(device, source, **kwargs)[-1].split()

        (config_dir / "devices.json").write_text(json.dumps({
            "slm": {"target": "test-host", "python": sys.executable},
        }), encoding="utf-8")
        with patch.dict(os.environ, {"LOCALAPPDATA": directory, "USERPROFILE": directory}):
            with patch.object(SshDevice, "powershell", local_command):
                sync(SshDevice.load("slm", root))
                summary = engine.run(params, context=ExecutionContext(), device="slm")
                script = root / "example.py"
                script.write_text("from src.core import protocol\n"
                                  "import sys\nfrom pathlib import Path\n"
                                  "Path('script-result.txt').write_text(sys.argv[1])\n",
                                  encoding="utf-8")
                with patch("remote_compute.__main__.SshDevice.load",
                           return_value=SshDevice("test-host", sys.executable)):
                    with patch.object(sys, "argv", ["remote_compute", "script", str(script),
                                                    "--", "a value with spaces"]):
                        assert cli_main() == 0
                script_result = root / "ELCompute" / code_version() / "script-result.txt"
                assert script_result.read_text() == "a value with spaces"
                check_checkpoints(engine, root)
                check_model_inputs(engine, root, params)
                check_reconnect(engine, root, params)
        assert summary["ok"] and summary["device"] == "slm", summary
        assert summary["remote_job_id"]
        _, result = engine.el_results.load_artifact(summary["artifact_id"])
        np.testing.assert_array_equal(result["pops_atom"], expected["pops_atom"])
        assert result["data_schema"] == expected["data_schema"]
        detail = bridge.runs.read_view(summary["run_id"])
        assert len(detail["visualization"]["sites"]) == 2
        assert detail["visualization"]["artifact_available"]
        assert detail["model"]["initial_sz"] == [1.0, 1.0]
        bridge.close()
    print("Remote ED, model input and error parity, diagnostics, checkpoints, reconnect: PASS")


if __name__ == "__main__":
    main()
