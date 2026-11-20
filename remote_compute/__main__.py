"""Register an SSH device, sync EL source, or run a standalone Python script."""
from __future__ import annotations

import argparse
import base64
import io
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from .device import SshDevice, config_path, profiles
from .wire import ROOT, code_version, source_paths


def sync(device):
    version = code_version()
    payload = io.BytesIO()
    with ZipFile(payload, "w", ZIP_DEFLATED) as archive:
        for path in source_paths():
            archive.write(path, path.relative_to(ROOT).as_posix())
    installer = f"""
import io, os, sys, tempfile
from pathlib import Path
from zipfile import ZipFile
base = Path(os.environ['LOCALAPPDATA']) / 'ELCompute'
base.mkdir(parents=True, exist_ok=True)
target = base / {version!r}
if not target.exists():
    with tempfile.TemporaryDirectory(dir=base) as temporary:
        stage = Path(temporary) / 'source'
        stage.mkdir()
        with ZipFile(io.BytesIO(sys.stdin.buffer.read())) as archive:
            archive.extractall(stage)
        stage.rename(target)
else:
    sys.stdin.buffer.read()
print(target)
"""
    encoded = base64.b64encode(installer.encode()).decode()
    runner = f"import base64; exec(base64.b64decode('{encoded}'))"
    subprocess.run(device.command(["-c", runner], deployed=False),
                   input=payload.getvalue(), check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    setup = sub.add_parser("setup", help="登记设备并上传当前 EL 计算源码")
    setup.add_argument("name")
    setup.add_argument("target")
    setup.add_argument("--python", default="python", help="SLM 上已有环境的 python.exe")
    setup.add_argument("--identity", help="本机已有的 SSH 私钥路径")
    update = sub.add_parser("sync", help="上传新版 EL 计算源码")
    update.add_argument("name", nargs="?", default="slm")
    script = sub.add_parser("script", help="把单个 Python 脚本送到远程执行")
    script.add_argument("--device", default="slm")
    script.add_argument("file", type=Path)
    script.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    try:
        if args.command == "setup":
            if not args.name.isidentifier() or args.name == "local":
                parser.error("设备名应是普通标识符，且不能为 local")
            identity = str(Path(args.identity).expanduser().resolve()) if args.identity else None
            device = SshDevice(args.target, args.python, identity)
            sync(device)
            data = profiles()
            data[args.name] = {"target": device.target, "python": device.python,
                               "identity": device.identity}
            config_path().write_text(json.dumps(data, indent=2), encoding="utf-8")
            print(f"已登记运行设备 {args.name}")
        elif args.command == "sync":
            sync(SshDevice.load(args.name))
        else:
            device = SshDevice.load(args.device)
            runner = ("import sys; sys.argv = sys.argv[1:]; "
                      "exec(compile(sys.stdin.buffer.read(), sys.argv[0], 'exec'), "
                      "{'__name__': '__main__', '__file__': sys.argv[0]})")
            script_args = args.args[1:] if args.args[:1] == ["--"] else args.args
            return subprocess.run(device.command(["-u", "-c", runner, args.file.name, *script_args]),
                                  input=args.file.read_bytes()).returncode
    except subprocess.CalledProcessError as exc:
        parser.exit(1, f"远程源码上传失败（退出码 {exc.returncode}），请查看上方 SSH 或 Python 输出。\n")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"远程执行失败：{exc}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
