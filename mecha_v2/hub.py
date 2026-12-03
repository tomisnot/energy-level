"""EL's MCP defaults and the standalone launcher for the shared Bridge."""

import argparse
import os
import threading
from functools import partial
from pathlib import Path

from mecha.providers.mcp import McpEndpoint


MCP_SERVER_NAME = "mecha-el"
INSTRUCTIONS = (
    "Rydberg 仿真。运行与预检接受物理输入 system 和求解设置 solve。"
    "可用 query_params 查配置键，用 submit_job 提交长任务。"
)
McpHost = partial(McpEndpoint, server_name=MCP_SERVER_NAME, instructions=INSTRUCTIONS)


def main(argv=None):
    from mecha.authority import Mode
    from src.v2_bind import resolve_data_root
    from .bridge import V2Bridge

    parser = argparse.ArgumentParser(description="Energy Level MCP")
    parser.add_argument("--root", default=os.environ.get("MECHA_EL_ROOT", ""))
    parser.add_argument("--data-root", default="")
    parser.add_argument("--data-dir", help="显式选择已有或独立的数据目录名")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--port-file", default="")
    parser.add_argument("--open-gate", action="store_true")
    args = parser.parse_args(argv)
    if not args.root:
        parser.error("请指定 --root 或 MECHA_EL_ROOT")

    data_root = Path(resolve_data_root(args.data_root, args.root))
    data_dir = args.data_dir or ('.mecha-v2-hub' if (data_root / '.mecha-v2-hub').is_dir()
                                else '.mecha-v2')
    bridge = V2Bridge.for_shared(el_root=args.root, data_root=data_root, data_dir_name=data_dir,
                                 mode=Mode.AI if args.open_gate else Mode.LOCKED)
    try:
        port_file = args.port_file or Path(args.root) / ".mcp-port"
        _, port = bridge.serve_mcp(host=args.host, port=args.port, port_file=port_file, log=print)
        print(f"[hub] {port_file} ← {port}，数据目录 {data_root / data_dir}", flush=True)
        threading.Event().wait()
    except KeyboardInterrupt:
        pass
    finally:
        bridge.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
