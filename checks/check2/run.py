#!/usr/bin/env python
"""check2 入口：少、快、一锤定音。

  python checks/check2/run.py                 # 全部 case
  python checks/check2/run.py dipole_trap     # 只跑一个
  python checks/check2/run.py --regen         # 重算参考答案（一般不用）
"""
import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent            # .../checks/check2
REPO = HERE.parents[1]                            # .../energy-level
for p in (str(REPO), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from common import load, verdict                  # noqa: E402
import cases.dipole_trap as dipole_trap           # noqa: E402

CASES = {"dipole_trap": dipole_trap}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", nargs="?", default=None,
                        help="只跑这个 case（省略=全部）")
    parser.add_argument("--regen", action="store_true",
                        help="重算参考答案 JSON（一般不用；参考值应提交进库）")
    args = parser.parse_args()

    names = [args.case] if args.case else list(CASES)
    if args.case and args.case not in CASES:
        print("unknown case; available:", ", ".join(CASES))
        return 2

    if args.regen:
        for name in names:
            import importlib
            mod = importlib.import_module("reference." + name)
            mod.main()

    failed = []
    for name in names:
        t0 = time.perf_counter()
        ref = load(name)
        print("\n[check2] case = %s   (reference computed_at %s)"
              % (name, ref.get("computed_at", "?")))
        rows = CASES[name].run(ref)
        for row in rows:
            ok = verdict(*row)
            if not ok:
                failed.append((name, row[0]))
        print("[check2] %s: %.1f s | %s"
              % (name, time.perf_counter() - t0,
                 "PASS" if not failed else "FAIL"))
    if failed:
        print("\n[check2] FAIL:", ", ".join("%s/%s" % f for f in failed))
        return 1
    print("\n[check2] all cases PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
