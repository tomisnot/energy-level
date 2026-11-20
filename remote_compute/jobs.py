"""Submit or reattach to a job whose lifetime is independent of SSH."""
from __future__ import annotations

import contextlib
import errno
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

from .wire import (MAX_REQUEST, code_version, copy_stream, decode_config_number,
                   json_bytes, read_cancel, validate_request, write_archive, write_frame)

POLL = 0.5
RETENTION = 7 * 24 * 60 * 60


@contextlib.contextmanager
def try_lock(path):
    """An OS lock releases even if the process is killed."""
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt

            def lock(mode):
                stream.seek(0)
                msvcrt.locking(stream.fileno(), mode, 1)

            acquire = lambda: lock(msvcrt.LK_NBLCK)
            release = lambda: lock(msvcrt.LK_UNLCK)
        else:
            import fcntl

            acquire = lambda: fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            release = lambda: fcntl.flock(stream, fcntl.LOCK_UN)
        try:
            acquire()
        except OSError as exc:
            if exc.errno not in (errno.EACCES, errno.EAGAIN):
                raise
            yield False
            return
        try:
            yield True
        finally:
            release()


def atomic_write(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def terminal(job):
    return next((path for path in (job / "result.zip", job / "error.json") if path.is_file()), None)


def prune(jobs):
    cutoff = time.time() - RETENTION
    for job in jobs.iterdir():
        if re.fullmatch(r"[0-9a-f]{32}", job.name) and job.is_dir():
            try:
                done = terminal(job)
                if done is not None and done.stat().st_mtime < cutoff:
                    marker = job / "expired"
                    marker.touch()
                    for path in job.iterdir():
                        if path not in (marker, done):
                            path.unlink(missing_ok=True)
                    done.unlink(missing_ok=True)
            except OSError:
                pass  # Another session may still have the result open.


def launch(job):
    if os.name == "nt":
        # Do not inherit the SSH console or its session handles. When allowed,
        # also leave the Windows job object that owns the SSH command tree.
        options = {"creationflags": subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
                   | subprocess.CREATE_BREAKAWAY_FROM_JOB}
    else:
        options = {"start_new_session": True}
    with (job / "worker.log").open("ab") as log:
        return subprocess.Popen(
            [sys.executable, "-u", "-m", "remote_compute.jobs", "compute", str(job)],
            stdin=subprocess.DEVNULL, stdout=log, stderr=log, **options)


def ensure_started(job, request):
    while True:
        with try_lock(job / "launch.lock") as locked:
            if locked:
                if (job / "expired").exists():
                    raise RuntimeError("远程任务的结果已超过保留期")
                started = job / "started"
                req = job / "request.json"
                if req.exists() and request != req.read_bytes():
                    raise ValueError("远程任务 ID 已关联另一份请求")
                if started.exists():
                    return
                if not req.exists():
                    atomic_write(req, request)
                    prune(job.parent)
                process = launch(job)
                while not started.exists():
                    if process.poll() is not None and not started.exists():
                        raise RuntimeError(f"远程计算进程启动失败（退出码 {process.returncode}）；"
                                           f"日志：{job / 'worker.log'}")
                    time.sleep(POLL)
                return
        time.sleep(POLL)


class FileCancel:
    def __init__(self, marker):
        self.marker = marker
        self.requested = False
        self.last_check = 0.0

    def is_set(self):
        now = time.monotonic()
        if not self.requested and now - self.last_check >= 0.2:
            self.last_check = now
            self.requested = self.marker.exists()
        return self.requested


def compute(job):
    with try_lock(job / "worker.lock") as locked:
        if not locked or (job / "started").exists():
            return  # A lost launch reply may start another candidate, never another solver.
        (job / "started").touch()
        try:
            from .worker import solve

            req = json.loads((job / "request.json").read_bytes(), object_hook=decode_config_number)

            def progress(values):
                try:
                    atomic_write(job / "progress.json", json_bytes(values))
                except PermissionError:
                    pass  # Windows readers can briefly prevent replacement.

            result = solve(req, progress, lambda data: write_archive(job / "input.zip", data),
                           FileCancel(job / "cancel"), remote=True)
            write_archive(job / "result.zip", result)
        except Exception as exc:
            import traceback

            traceback.print_exc()
            # If imports failed, the attachment process reports the worker log.
            from .worker import error_frame

            atomic_write(job / "error.json", json_bytes(error_frame(exc, "run")))


def attach(source, output, job_id):
    def send(kind, **fields):
        write_frame(output, dict(kind=kind, **fields))

    def archive(path, kind):
        with path.open("rb") as stream:
            send(kind, size=os.fstat(stream.fileno()).st_size)
            copy_stream(stream, output)
            output.flush()

    if not re.fullmatch(r"[0-9a-f]{32}", job_id):
        raise ValueError("无效的远程任务 ID")
    line = source.readline(MAX_REQUEST + 1)
    if len(line) > MAX_REQUEST:
        raise ValueError("配置 JSON 超出 16 MiB")
    if not line.endswith(b"\n"):
        return  # The connection closed before a complete submission.
    req = json.loads(line, object_hook=decode_config_number)
    if req["version"] != code_version():
        raise ValueError("源码版本不匹配，请在本地重新执行 remote_compute sync")
    validate_request(req["params"])
    job = Path(os.environ["LOCALAPPDATA"]) / "ELCompute" / "jobs" / job_id
    job.mkdir(parents=True, exist_ok=True)
    ensure_started(job, line)

    def watch_cancel():
        if read_cancel(source):
            (job / "cancel").touch()

    threading.Thread(target=watch_cancel, daemon=True).start()
    send("started")
    have_input = False
    last_progress = None
    while True:
        done = terminal(job)
        if not have_input and (job / "input.zip").is_file():
            archive(job / "input.zip", "input")
            have_input = True
        if done is not None:
            if done.suffix == ".zip":
                archive(done, "result")
            else:
                write_frame(output, json.loads(done.read_bytes()))
            return
        try:
            progress = (job / "progress.json").read_bytes()
        except (FileNotFoundError, PermissionError):
            progress = None
        if progress is not None and progress != last_progress:
            send("progress", progress=json.loads(progress))
            last_progress = progress
        with try_lock(job / "worker.lock") as locked:
            if locked and terminal(job) is None:
                raise RuntimeError(f"远程计算进程意外退出；日志：{job / 'worker.log'}")
        time.sleep(POLL)


def main():
    mode, key = sys.argv[1:]
    if mode == "compute":
        compute(Path(key))
    elif mode == "attach":
        output = sys.stdout.buffer
        try:
            attach(sys.stdin.buffer, output, key)
        except BrokenPipeError:
            pass  # Only this attachment is gone.
        except Exception as exc:
            write_frame(output, dict(kind="error", error=type(exc).__name__, message=str(exc),
                                     phase="transport", keys=[], cancelled=False))
    else:
        raise ValueError(f"Unknown job command: {mode}")


if __name__ == "__main__":
    main()
