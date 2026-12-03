"""Run an isolated local worker or keep attaching to the same SSH job."""
from __future__ import annotations

import pickle
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from uuid import uuid4

from .wire import (MAX_REQUEST, code_version, encode_config_number, json_bytes,
                   read_frame, receive_archive, validate_request)

# OpenSSH uses exit 255 for both transient transport failures and permanent
# authentication/configuration failures. Keep the latter actionable.
PERMANENT_SSH_ERRORS = (
    "permission denied (", "host key verification failed", "remote host identification has changed",
    "bad configuration option", "bad owner or permissions", "no matching host key type",
    "no matching key exchange",
)


class RemoteRunError(RuntimeError):
    def __init__(self, job_id, message, *, kind="", phase="", keys=(), checkpoint=None, local=False):
        super().__init__(f"{'本地' if local else '远程'}任务 {job_id}: {message}")
        self.message = message
        self.kind, self.phase, self.keys = kind, phase, keys
        self.checkpoint = checkpoint


class RemoteRunCancelled(RemoteRunError):
    pass


class ConnectionLost(Exception):
    """No terminal solver outcome was received; reattach with the same ID."""


class RemoteClient:
    def __init__(self, device=None):
        self.device = device

    def run(self, params, *, atom, progress, cancel, on_prepared, on_attached=None):
        job_id = uuid4().hex
        local = self.device is None
        request = {"atom": atom, "params": params}
        body = None
        if not local:
            from src.core.manybody.calib import encode_model_inputs
            from .execution import RunBuildError

            validate_request(params)
            try:
                request['params'] = encode_model_inputs(params)
            except ValueError as exc:
                raise RunBuildError(str(exc)) from exc
            body = json_bytes({**request, "version": code_version()},
                              default=encode_config_number) + b"\n"
            if len(body) > MAX_REQUEST:
                raise ValueError("远程配置 JSON 超出 16 MiB")
        if cancel is not None and cancel.is_set():
            raise RemoteRunCancelled(job_id, "提交前已取消", local=local)
        if len(progress) > 3:
            progress[3] = "启动本地计算进程" if local else "连接远程设备"

        prepared = None

        def accept_input(data):
            nonlocal prepared
            if prepared is None:
                prepared = data
                on_prepared(data)

        with TemporaryDirectory(prefix="el-remote-") as folder:
            folder = Path(folder)
            if local:
                # Only the child we launch reads this private local request.
                path = folder / "request.pkl"
                with path.open("wb") as stream:
                    pickle.dump(request, stream, protocol=4)
                python = Path(sys.executable)
                if python.name.lower() == "pythonw.exe" and python.with_name("python.exe").is_file():
                    python = python.with_name("python.exe")
                argv = [str(python), "-u", "-m", "remote_compute.worker", "--local", str(path)]
            else:
                argv = self.device.command(["-u", "-m", "remote_compute.jobs", "attach", job_id])

            delay = 1

            pid_holder = {}

            def _attached(pid=None):
                nonlocal delay
                delay = 1
                if pid:
                    pid_holder["worker_pid"] = int(pid)
                if len(progress) > 3 and not local:
                    progress[3] = "已连接远程计算"
                # 上层回调（引擎要拿它记 pid）：以前被同名的局部函数**遮蔽**，
                # 传进来的 on_attached 从来没被调用过。
                if on_attached is not None:
                    try:
                        on_attached(pid)
                    except Exception:                          # noqa: BLE001
                        pass

            while True:
                try:
                    result = exchange(argv, body, folder, job_id, progress, cancel,
                                      accept_input, _attached, local=local)
                    if not local:
                        result["summary"]["remote_job_id"] = job_id
                    if pid_holder.get("worker_pid"):
                        # 取消是协作式的：万一 worker 不响应，调用方至少能按 pid 硬杀
                        result["summary"]["worker_pid"] = pid_holder["worker_pid"]
                    return prepared, result
                except ConnectionLost:
                    if len(progress) > 3:
                        progress[3] = ("远程连接中断，重连后发送取消请求"
                                       if cancel is not None and cancel.is_set()
                                       else "远程连接中断，正在重连")
                    if cancel is not None and not cancel.is_set():
                        cancel.wait(delay)
                    else:
                        time.sleep(delay)
                    delay = min(30, delay * 2)


_CLIXML = re.compile(r"#< CLIXML.*", re.S)
_XML_NOISE = re.compile(r"<\\(_x000D__x000A_\\)?>|<Objs.*?</Objs>|<S[^>]*>|</S>", re.S)


def clean_stderr(text):
    """去掉 PowerShell 的 CLIXML 包装，留下真正的那几行 traceback。

    远端报错以前是这样的：`#< CLIXML <Objs…><S S="error">…`，真正的异常藏在 XML 里，
    人读不出来。这里把包装层剥掉，并压掉 `_x000D__x000A_` 这类转义。
    """
    text = str(text or "")
    text = _CLIXML.sub("", text)
    text = text.replace("_x000D__x000A_", "\n").replace("_x000D_", "").replace("_x000A_", "\n")
    text = _XML_NOISE.sub("", text)
    return text.strip()


def exchange(argv, body, folder, job_id, progress, cancel, on_prepared, on_attached, *, local):
    with TemporaryFile() as stderr, subprocess.Popen(
            argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as process:
        stop = threading.Event()
        watcher = None

        def watch_cancel():
            while not stop.wait(0.1):
                if cancel.is_set():
                    try:
                        process.stdin.write(b"c")
                        process.stdin.flush()
                    except OSError:
                        pass
                    return

        try:
            if body is not None:
                process.stdin.write(body)
                process.stdin.flush()
            while frame := read_frame(process.stdout):
                kind = frame["kind"]
                if kind == "started":
                    on_attached(process.pid)
                    if cancel is not None:
                        watcher = threading.Thread(target=watch_cancel, daemon=True)
                        watcher.start()
                elif kind == "progress":
                    fraction, phase, label = frame["progress"]
                    progress[2], progress[0] = phase, fraction
                    if len(progress) > 3:
                        progress[3] = label
                elif kind in ("input", "result"):
                    total = int(frame["size"] or 0)
                    label = "上传输入" if kind == "input" else "回传结果"

                    def chunk(done, total, _label=label):
                        # 阶段名带**真实字节数**：传输时间以前完全不可见。
                        # 输入上传属准备（保持当前阶段号），回传结果才切到收尾。
                        if kind == "result":
                            progress[2] = 2
                        progress[0] = 0.0
                        if len(progress) > 3:
                            progress[3] = "%s %.1f / %.1f MB" % (
                                _label, done / 1048576.0, total / 1048576.0)

                    if total:
                        chunk(0, total)
                    data = receive_archive(process.stdout, folder / (kind + ".zip"),
                                           frame["size"], local=local, on_chunk=chunk)
                    if kind == "result":
                        if len(progress) > 3:
                            progress[3] = "结果已接收 %.1f MB" % (total / 1048576.0)
                        return data
                    on_prepared(data)
                elif kind == "error":
                    error = RemoteRunCancelled if frame["cancelled"] else RemoteRunError
                    raise error(job_id, frame["message"], kind=frame["error"],
                                phase=frame["phase"], keys=frame["keys"],
                                checkpoint=frame.get("checkpoint"), local=local)
            raise EOFError("计算连接在结果返回前关闭")
        except (BrokenPipeError, EOFError) as exc:
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                pass
            stderr.seek(0, 2)
            stderr.seek(max(0, stderr.tell() - 8192))
            detail = clean_stderr(stderr.read().decode("utf-8", errors="replace"))
            if (not local and process.returncode in (None, 0, 255)
                    and not any(error in detail.lower() for error in PERMANENT_SSH_ERRORS)):
                raise ConnectionLost from exc
            raise RemoteRunError(job_id, detail or str(exc), local=local) from exc
        finally:
            stop.set()
            if watcher is not None:
                watcher.join(timeout=0.5)
            try:
                process.stdin.close()
            except OSError:
                pass
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
