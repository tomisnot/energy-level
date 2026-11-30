"""check2 公共件：读存好的参考、比较、打印。"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(case):
    path = HERE / "reference" / (case + ".json")
    return json.loads(path.read_text(encoding="utf-8"))


def verdict(name, got, ref, rtol, note=""):
    got = float(got)
    ref = float(ref)
    rel = abs(got - ref) / (abs(ref) if ref else 1.0)
    ok = rel <= rtol
    print("  [%s] %-46s got=%-14.8g ref=%-14.8g rel=%.2e tol=%.0e  %s"
          % ("PASS" if ok else "FAIL", name, got, ref, rel, rtol, note))
    return ok
