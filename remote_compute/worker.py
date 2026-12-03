"""Numerical execution shared by isolated local and detached remote workers."""
from __future__ import annotations

import contextlib
import pickle
import sys
import threading
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from mecha_v2.card_projection import capture_input
from src.core import protocol
from src.core.manybody.state import CheckpointNotFound

from .execution import cancellation_confirmed, execute_run, RunBuildError
from .wire import copy_stream, read_cancel, write_frame


def error_frame(exc, phase):
    return dict(kind="error", error=type(exc).__name__, message=str(exc),
                phase="build" if isinstance(exc, RunBuildError) else phase,
                keys=list(getattr(exc, "keys", ())), cancelled=cancellation_confirmed(exc),
                **({"checkpoint": exc.location} if isinstance(exc, CheckpointNotFound) else {}))


def _watch_local_cancel(source, cancel, finished):
    if sys.platform == 'win32':
        import _winapi
        import msvcrt

        # A pending synchronous read can block a subprocess that inherits this
        # Windows pipe, e.g. the Git version query during TeNPy import.
        handle = msvcrt.get_osfhandle(source.fileno())
        while not finished.is_set():
            try:
                available, _ = _winapi.PeekNamedPipe(handle, 0)
            except OSError as exc:
                if exc.winerror in (109, 232, 233):  # The submitting process closed the pipe.
                    cancel.set()
                    return
                break  # Non-pipe inputs retain the blocking read behavior.
            if available:
                break
            finished.wait(.1)
        if finished.is_set():
            return
    read_cancel(source)
    cancel.set()


def solve(req, publish_progress, publish_input, cancel, *, remote=False, progress=None):
    params, atom = req["params"], req["atom"]
    if atom not in ("Rubidium87", "Caesium"):
        raise ValueError("不支持的 ARC 原子")
    manybody = int(params.get("dynamic.mode") or 0) == 2
    if progress is None:
        progress = [0.0, 0, 0.0, ""] if manybody else np.zeros(3)
    # 阶段名要能回答"现在到底在干什么"：以前只有"已连接远程计算 + 10%"，
    # 实际卡在 build_run 时完全看不出来。
    if len(progress) > 3:
        progress[3] = "装配 RunSpec / 建场"
    stop = threading.Event()

    def watch_progress():
        while not stop.wait(0.5):
            if cancel.is_set():
                progress[1] = 1
            values = list(progress)
            publish_progress([float(values[0]), int(values[2]),
                              str(values[3]) if len(values) > 3 else ""])

    def prepared(run):
        publish_input(capture_input(run, params))

    watcher = threading.Thread(target=watch_progress, daemon=True)
    watcher.start()
    try:
        cache = None if manybody else protocol.make_cache(atom)
        if len(progress) > 3:
            progress[2] = 1
            progress[3] = "演化"
        _, outcome = execute_run(protocol, cache, params, progress=progress,
                                 cancel=cancel, on_prepared=prepared)
        if len(progress) > 3:
            progress[2] = 2
            progress[3] = "序列化结果"
        if remote and outcome["result"] is not None and params.get("manybody.checkpoint_out"):
            outcome["result"].pop("state", None)
        return outcome
    finally:
        stop.set()
        watcher.join()


def serve(source, output, *, local_request):
    lock = threading.Lock()
    cancel = threading.Event()
    finished = threading.Event()

    def send(frame):
        with lock:
            write_frame(output, frame)

    phase = "request"
    try:
        with local_request.open("rb") as stream:
            req = pickle.load(stream)
        send({"kind": "started"})
        threading.Thread(target=_watch_local_cancel, args=(source, cancel, finished), daemon=True).start()
        phase = "run"
        with TemporaryDirectory(prefix="el-job-") as folder:
            archive = Path(folder) / "data.pkl"

            progress = [0.0, 0, 0.0, ""]

            def send_archive(kind, data):
                if len(progress) > 3:
                    progress[2] = 2
                    progress[3] = "封装 %s" % ("输入" if kind == "input" else "结果")
                with archive.open("wb") as stream:
                    pickle.dump(data, stream, protocol=4)
                size = archive.stat().st_size
                if len(progress) > 3:
                    progress[3] = "发送%s %.1f MB" % (
                        "输入" if kind == "input" else "结果", size / 1048576.0)
                send({"kind": "progress", "progress": [float(progress[0]), int(progress[2]),
                                                         str(progress[3])]})
                with lock, archive.open("rb") as stream:
                    write_frame(output, {"kind": kind, "size": size})
                    copy_stream(stream, output)
                    output.flush()

            result = solve(req, lambda values: send({"kind": "progress", "progress": values}),
                           lambda data: send_archive("input", data), cancel,
                           progress=progress)
            send_archive("result", result)
    except Exception as exc:
        send(error_frame(exc, phase))
    finally:
        finished.set()


def main():
    output = sys.stdout.buffer
    # Numerical diagnostics belong on stderr, not in the wire stream.
    with contextlib.redirect_stdout(sys.stderr):
        serve(sys.stdin.buffer, output, local_request=Path(sys.argv[2]))


if __name__ == "__main__":
    main()
