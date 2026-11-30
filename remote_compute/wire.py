"""JSON requests and lossless numerical archives. No executable objects on the wire."""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
from functools import lru_cache
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MAX_REQUEST = 16 * 1024 * 1024


def source_paths():
    paths = [*ROOT.joinpath("src/core").rglob("*.py"),
             *ROOT.joinpath("remote_compute").glob("*.py"),
             ROOT / "src/__init__.py", ROOT / "mecha_v2/card_projection.py",
             ROOT / "mecha_v2/visualization.py", ROOT / "mecha_v2/__init__.py"]
    return sorted(paths, key=lambda item: item.relative_to(ROOT).as_posix())


def sync_gaps():
    """引擎分派表里**不在同步集**的模块（method, module, path）。

    远端报 `No module named 'x'` 无从下手正是因为这个清单缺条目——
    宁可在本地 `sync` 时明确失败，也不要等到跑起来才发现。
    """
    try:
        from src.core import runspec
    except Exception:                                          # noqa: BLE001
        return []
    covered = {path.resolve() for path in source_paths()}
    gaps = []
    for (method, _nbody), (mod, _fn) in runspec._ENGINE_TABLE.items():
        try:
            path = Path(importlib_module_file(mod)).resolve()
        except Exception:                                      # noqa: BLE001
            continue
        if path not in covered:
            gaps.append((method, mod, str(path)))
    return gaps


def importlib_module_file(modspec):
    """模块名 → 文件路径（不 import，只按 spec 求 origin）。"""
    from importlib.util import find_spec
    prefix = ROOT
    name = str(modspec)
    if name.startswith('src.'):
        spec = find_spec(name, [str(prefix)])
    else:
        spec = find_spec('src.core' + name) if name.startswith('.') else find_spec(name)
    if spec is None or not spec.origin:
        raise ImportError(name)
    return spec.origin


@lru_cache(maxsize=1)
def code_version():
    digest = hashlib.sha256()
    for path in source_paths():
        digest.update(path.relative_to(ROOT).as_posix().encode("utf-8") + b"\0")
        digest.update(hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).digest())
    return digest.hexdigest()


def json_bytes(value, *, default=None):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, default=default).encode("utf-8")


def encode_config_number(value):
    # Local build_calib may store complex J/A values before an AI job takes its snapshot.
    if isinstance(value, complex):
        return {"$el_complex": [value.real, value.imag]}
    if isinstance(value, np.generic) and not isinstance(value.item(), np.generic):
        return value.item()
    raise TypeError(f"远程配置不支持类型 {type(value).__name__}")


def decode_config_number(value):
    if set(value) == {"$el_complex"}:
        real, imag = value["$el_complex"]
        return complex(real, imag)
    return value


def validate_request(params):
    if not isinstance(params, dict):
        raise ValueError("params 必须是配置字典")
    if params.get("manybody.return_state") and not params.get("manybody.checkpoint_out"):
        raise ValueError("远程执行不会回传原生 MPS 对象。请改用 manybody.checkpoint_out "
                         "将状态保存在执行设备，或在本机使用 manybody.return_state")
    psi0 = params.get("manybody.psi0")
    if isinstance(psi0, dict) and psi0.get("kind") in ("mps", "infinite_mps"):
        raise ValueError("远程执行暂不接收原生 MPS 初态")


def write_archive(path, value):
    temporary = path.with_suffix(".tmp")
    try:
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
            next_array = 0

            def encode(item):
                nonlocal next_array
                if isinstance(item, np.ndarray):
                    if item.dtype.hasobject:
                        return ["object_array", list(item.shape),
                                [encode(value) for value in item.flat]]
                    name = f"arrays/{next_array}.npy"
                    next_array += 1
                    with archive.open(name, "w", force_zip64=True) as stream:
                        np.lib.format.write_array(stream, item, allow_pickle=False)
                    return ["array", name]
                if isinstance(item, np.generic):
                    native = item.item()
                    if isinstance(native, np.generic):
                        raise TypeError(f"远程结果不支持标量类型 {item.dtype}")
                    return encode(native)
                if isinstance(item, dict):
                    return ["dict", [[encode(key), encode(val)] for key, val in item.items()]]
                if isinstance(item, (tuple, list)):
                    return ["tuple" if isinstance(item, tuple) else "list",
                            [encode(val) for val in item]]
                if isinstance(item, complex):
                    return ["complex", encode(item.real), encode(item.imag)]
                if isinstance(item, float) and not math.isfinite(item):
                    return ["float", repr(item)]
                if item is None or isinstance(item, (str, bool, int, float)):
                    return item
                raise TypeError(f"远程结果不支持类型 {type(item).__name__}")

            archive.writestr("data.json", json_bytes(encode(value)))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def read_archive(path):
    with ZipFile(path) as archive:
        def decode(item):
            if not isinstance(item, list):
                return item
            kind, value, *extra = item
            if kind == "dict":
                return {decode(key): decode(val) for key, val in value}
            if kind in ("list", "tuple"):
                values = [decode(val) for val in value]
                return tuple(values) if kind == "tuple" else values
            if kind == "array":
                with archive.open(value) as stream:
                    return np.lib.format.read_array(stream, allow_pickle=False)
            if kind == "object_array":
                array = np.empty(value, dtype=object)
                for index, element in enumerate(extra[0]):
                    array.flat[index] = decode(element)
                return array
            if kind == "complex":
                return complex(decode(value), decode(extra[0]))
            if kind == "float":
                return float(value)
            raise ValueError(f"未知远程结果类型 {kind!r}")

        return decode(json.loads(archive.read("data.json")))


def copy_stream(source, target):
    shutil.copyfileobj(source, target, length=1024 * 1024)


def read_cancel(source):
    # Read a byte without holding the buffered stream's lock during shutdown.
    try:
        return os.read(source.fileno(), 1) == b"c"
    except OSError:
        return False


def read_frame(stream):
    line = stream.readline(1024 * 1024)
    if line and not line.endswith(b"\n"):
        raise EOFError("计算进程的消息未传输完整")
    return json.loads(line) if line else None


def write_frame(stream, value):
    stream.write(json_bytes(value) + b"\n")
    stream.flush()


def receive_archive(stream, path, size, *, local=False, on_chunk=None):
    """收一份存档。``on_chunk(done, total)`` 供调用方报**传输字节数**——

    回传 54 MB 结果曾整段时间在卡上完全不可见（实测一次 119 s 的运行里 117 s
    在传文件）。把块进度交出去，才能把"引擎慢"和"传文件慢"分开。
    """
    if type(size) is not int or size < 0:
        raise ValueError("远程存档长度无效")
    total, done = size, 0
    with path.open("wb") as target:
        while size:
            block = stream.read(min(size, 1024 * 1024))
            if not block:
                raise EOFError("SSH 连接在存档接收完成前关闭")
            target.write(block)
            size -= len(block)
            done += len(block)
            if on_chunk is not None:
                try:
                    on_chunk(done, total)
                except Exception:                              # noqa: BLE001
                    on_chunk = None
    if local:
        import pickle
        with path.open("rb") as source:
            return pickle.load(source)
    return read_archive(path)
