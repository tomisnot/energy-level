"""Register an SSH device, sync EL source, or run a standalone Python script."""
from __future__ import annotations

import argparse
import base64
import io
import json
import subprocess
import sys
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from .device import SshDevice, config_path, profiles
from .wire import ROOT, code_version, source_paths, sync_gaps


def sync(device, *, dry_run=False, retries=2):
    """上传当前 EL 计算源码。


    · 先报**同步集覆盖缺口**：引擎模块若不在 `source_paths()` 里，远端会报

      `No module named ...` 而无从下手 —— 这里提前明确失败。

    · `dry_run` 只报清单，不传输；`retries` 对 SSH 的瞬时 255 重试。

    """
    gaps = sync_gaps()
    if gaps:
        lines = ['%s（method=%s）不在同步集：%s' % (mod, method, path)
                 for method, mod, path in gaps]
        raise SystemExit('引擎模块不在远程文件清单里，先补 wire.source_paths()：\n  '
                         + '\n  '.join(lines))
    files = source_paths()
    size = sum(path.stat().st_size for path in files)
    print('同步集：%d 个文件，%.1f KB' % (len(files), size / 1024.0))
    for path in files[:8]:
        print('  %s' % path.relative_to(ROOT).as_posix())
    if len(files) > 8:
        print('  … 共 %d 个' % len(files))
    if dry_run:
        print('dry-run：未传输')
        return
    version = code_version()
    payload = io.BytesIO()
    with ZipFile(payload, "w", ZIP_DEFLATED) as archive:
        for path in files:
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
    last = None
    for attempt in range(max(1, int(retries)) + 1):
        proc = subprocess.run(device.command(["-c", runner], deployed=False),
                              input=payload.getvalue(), capture_output=True)
        if proc.returncode == 0:
            out = proc.stdout.decode('utf-8', 'replace').strip()
            print('已同步到 %s（版本 %s）：%s' % (device.target, version[:12], out or 'ok'))
            return
        tail = (proc.stderr or b'').decode('utf-8', 'replace').strip()[-600:]
        last = tail or ('退出码 %s' % proc.returncode)
        if attempt < retries:
            print('第 %d 次同步失败（%s），重试…' % (attempt + 1, last.splitlines()[-1][:120]))
            time.sleep(2.0)
    raise SystemExit('同步失败：%s' % last)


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
    update.add_argument("--dry-run", action="store_true",
                        help="只报同步清单与覆盖缺口，不传输")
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
            if args.dry_run:
                # dry-run 不需要设备：只回答"会传哪些、缺哪些"
                sync(None, dry_run=True)
            else:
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
