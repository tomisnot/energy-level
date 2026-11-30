"""Project-local SSH device profiles for EL and standalone scripts."""
from __future__ import annotations

import base64
import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .wire import ROOT, code_version


def config_path(root=ROOT):
    return Path(root) / "remote_compute" / "devices.json"


def profiles(root=ROOT):
    path = config_path(root)
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} 必须包含设备映射")
    return data


def device_names(root=ROOT):
    return ["local", *sorted(profiles(root))]


@dataclass(frozen=True)
class SshDevice:
    target: str
    python: str = "python"
    identity: str | None = None

    def __post_init__(self):
        if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.@-]*", self.target):
            raise ValueError("SSH 目标必须是 SSH 别名或 user@host")

    @classmethod
    def load(cls, name, root=ROOT):
        devices = profiles(root)
        if name not in devices:
            raise ValueError(f"未知运行设备 {name!r}；可选：{', '.join(['local', *sorted(devices)])}")
        return cls(**devices[name])

    def ssh(self, *, batch=True):
        options = ["ssh", "-T", "-o", "StrictHostKeyChecking=yes",
                   "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=30",
                   "-o", "ServerAliveCountMax=3"]
        if batch:
            options += ["-o", "BatchMode=yes"]
        if self.identity:
            options += ["-i", self.identity, "-o", "IdentitiesOnly=yes"]
        return [*options, self.target]

    def command(self, python_args, *, deployed=True):
        # Native child inherits SSH's byte streams directly. PowerShell does not
        # decode the binary numerical archives or the uploaded script.
        executable = _ps_string(self.python)
        arguments = _ps_string(subprocess.list2cmdline(python_args))
        workdir = (f"Join-Path $env:LOCALAPPDATA 'ELCompute/{code_version()}'"
                   if deployed else "$env:USERPROFILE")
        checkpoint_env = (
            "$info.EnvironmentVariables['EL_CHECKPOINT_DIR'] = "
            "Join-Path $env:LOCALAPPDATA 'ELCompute/checkpoints'" if deployed else ""
        )
        return self.powershell(f"""
$ErrorActionPreference = 'Stop'
$wd = {workdir}
if (-not (Test-Path -LiteralPath $wd -PathType Container)) {{
    [Console]::Error.WriteLine('EL source missing. Run python -m remote_compute sync locally.')
    exit 3
}}
$info = New-Object System.Diagnostics.ProcessStartInfo
$info.FileName = {executable}
$info.Arguments = {arguments}
$info.WorkingDirectory = $wd
$info.UseShellExecute = $false
# 远端 python 的输出编码必须固定：GBK 控制台会把中文 traceback 变乱码
$info.EnvironmentVariables['PYTHONIOENCODING'] = 'utf-8'
$info.EnvironmentVariables['PYTHONUTF8'] = '1'
{checkpoint_env}
$process = [System.Diagnostics.Process]::Start($info)
$process.WaitForExit()
exit $process.ExitCode
""")

    def powershell(self, source, *, batch=True):
        encoded = base64.b64encode(source.encode("utf-16-le")).decode("ascii")
        return [*self.ssh(batch=batch),
                f"powershell.exe -NoProfile -NonInteractive -EncodedCommand {encoded}"]


def _ps_string(value):
    return "'" + value.replace("'", "''") + "'"
