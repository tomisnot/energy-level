"""check2 case: 偶极阱的“涌现势”（v2：物理输入 → 引擎输出）。

参考值只给物理（`physical`），不给引擎旋钮；旋钮由 check2 的统一策略
（policy.py）决定。case 只做两件事：
  1. 从物理 + 策略构造引擎配置；
  2. 读引擎一定会输出的量（prepare 报告里的 depth/omega/sigma），与参考比。
"""
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]          # cases -> check2 -> checks -> repo
for p in (str(REPO), str(HERE.parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

from policy import POLICY       # noqa: E402

H = 6.62607015e-34
KB = 1.380649e-23

GROUPS = [{"n": 5, "l": 0, "j": 0.5},
          {"n": 5, "l": 1, "j": 0.5},
          {"n": 5, "l": 1, "j": 1.5}]
PSI = ["F", 5, 0, 0.5, 2, -1010022299.555653]
LABEL = "5S_{1/2} F=2.0, m_F=+2.0"


def _spec(intensity, ref):
    phys = ref["physical"]
    f = phys["fields"][0]
    t_k = phys["atom"]["temperature_K"]
    half = POLICY["half_um"]
    return {
        "groups.list": GROUPS,
        "dynamic.psi_single": PSI,
        "dynamic.method": "grid2",
        "dynamic.decay_index": 1,
        "dynamic.npts": 2,
        "dynamic.t_max": 1.0,
        "field.B_gauss": 0.0,
        "dynamic.waves_single": [{
            "name": f["name"],
            "freq_mhz": f["frequency_mhz"],
            "intensity": float(intensity),
            "pol": "椭圆偏",
            "elliptical": {"alpha_deg": 0.0, "theta_deg": 0.0, "eps_deg": 0.0},
            "space": {"kind": "gaussian", "direction": f["direction"],
                      "w0_um": f["waist_um"]},
            "env": ["square", -6000, 0, 1, -5000],
        }],
        "dynamic.external": {
            "n_xyz": POLICY["n_xyz"],
            "x_max_um": half, "y_max_um": half,
            "z_min_um": -half, "z_max_um": half,
            "gpu": False, "single_precision": POLICY["single_precision"],
            "n_traj": POLICY["n_traj"], "seed": POLICY["seed"],
            "dt_ns": POLICY["dt_ns"], "M": POLICY["M"],
            "subspace": POLICY["subspace"], "initial_mI": 1.5,
            "thermal_K": t_k, "absorber_frac": 0.0,
            "bbr_temperature_K": 300, "bbr_n_max": 61,
            "keep_psi": POLICY["keep_psi"],
            "prepare": {"kind": "harmonic", "field": f["name"],
                        "state_labels": [LABEL], "temperature_K": t_k},
        },
    }


def _one(intensity, ref):
    import shutil
    from tempfile import TemporaryDirectory

    from arc import Rubidium87
    from src.core.runspec import build_run, evolve_run
    from src.core.static_atom import ArcCache

    with TemporaryDirectory() as folder:
        shutil.copytree(Rubidium87.dataFolder, folder, dirs_exist_ok=True)

        class Rb(Rubidium87):
            dataFolder = folder

        atom = Rb()
        try:
            cache = ArcCache(atom)
            run = build_run(cache, _spec(intensity, ref))
            return evolve_run(run)
        finally:
            atom.conn.close()


def _prepare_report(out):
    for holder in (out, (out.get("error_report") or {})):
        rep = holder.get("bound_readout") if holder else None
        if rep:
            for item in rep:
                if item.get("stage") == "prepare":
                    return item
    raise RuntimeError("check2: 结果里找不到 prepare 的 bound_readout 报告")


def run(ref):
    """→ [(name, got, ref, rtol, note), ...]。"""
    phys = ref["physical"]
    outs = ref["outputs"]
    tol = ref["tolerances"]
    t_k = phys["atom"]["temperature_K"]
    w0 = phys["fields"][0]["waist_um"] * 1e-6
    zr = math.pi * w0 ** 2 / (phys["fields"][0]["wavelength_nm"] * 1e-9)
    intensities = phys["fields"][0]["intensities_mwcm2"]
    tags = ("shallow", "deep")

    got = {}
    for tag, intensity in zip(tags, intensities):
        rep = _prepare_report(_one(intensity, ref))
        got[tag] = dict(depth_mhz=float(rep["depth_mhz"]),
                        omega=[float(v) for v in rep["omega_hz"]],
                        sigma=[float(v) for v in rep["sigma_um"]])
        print("[check2] %s: I=%.6g mW/cm2  depth=%.8f MHz  omega=%s  sigma=%s"
              % (tag, intensity, got[tag]["depth_mhz"], got[tag]["omega"],
                 got[tag]["sigma"]))

    rows = []

    # 1) AC Stark ∝ I
    ratio = got["deep"]["depth_mhz"] / got["shallow"]["depth_mhz"]
    rows.append(("intensity linearity (depth ratio = I ratio)", ratio,
                 outs["intensity_ratio"], tol["intensity_linearity"],
                 "physics: AC Stark ∝ I"))

    # 2) 绝对阱深 vs 收敛值
    for tag in tags:
        rows.append(("%s depth vs converged" % tag, got[tag]["depth_mhz"],
                     outs["depth_mhz"][tag], tol["depth"], "3 组基组"))

    # 3) 阱频 vs 曲率参考
    for tag in tags:
        for i, axis in ((0, "omega_r"), (2, "omega_z")):
            rows.append(("%s %s vs curvature" % (tag, axis),
                         got[tag]["omega"][i],
                         outs["trap"][tag]["omega_rad_s"][i], tol["omega"],
                         "omega_hz 键名实际是 rad/s"))

    # 4) 热宽度（量子） vs 参考
    for tag in tags:
        for i, axis in ((0, "sigma_r"), (2, "sigma_z")):
            rows.append(("%s %s vs quantum thermal width" % (tag, axis),
                         got[tag]["sigma"][i],
                         outs["trap"][tag]["sigma_um"][i], tol["sigma"],
                         "经典极限在深阱偏低 12%"))

    sc = outs["scattering_840"]
    rc = outs["recoil"]
    print("[check2] 物理参考: k(420)=%.4f/um k(1013)=%.4f/um  "
          "Gamma_sc=%.2f Hz  E_rec=%.4f uK  heating=%.2f uK/s"
          % (rc["420"]["k_per_um"], rc["1013"]["k_per_um"],
             sc["gamma_sc_hz"], sc["e_rec_uK"], sc["heating_uK_per_s"]))
    return rows
