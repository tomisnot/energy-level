#!/usr/bin/env python
"""check2 reference: 偶极阱（840 nm 高斯束）的“涌现势”。

v2 格式：只写**物理**（原子/场/时序/头），输出是引擎一定会给的量；
数值旋钮在 check2/policy.py，不在这里。只算一次，写 reference/dipole_trap.json。

物理答案来源
------------
- 收敛阱深：STIRAP 项目 `实验参数.md` 的静态 Floquet 表（5S+5P 至 37P/53P，
  M=1/2）→ -0.884458 MHz（浅阱）/ -40.006309 MHz（深阱）。
- 阱频：U(r)=U0 e^{-2r²/w0²} 的曲率 4U0/w0²；U(z)=U0/(1+(z/zR)²) 的曲率 2U0/zR²。
- 热宽度：量子热宽度 σ²=(ħ/2mω)·coth(ħω/2kT)（经典极限 √(kT/mω²) 在深阱径向偏低 ~12%）。
- 反冲/散射：k=2π/λ；E_rec=ħ²k²/2m；Γ_sc=(Γ/2)(I/I_sat)/(1+(2Δ/Γ)²)。
"""
import datetime
import json
import math
from pathlib import Path

H = 6.62607015e-34
HBAR = H / (2 * math.pi)
KB = 1.380649e-23
C = 2.99792458e8
M = 1.4431608971954693e-25

LAM_TRAP = 840e-9
FREQ_TRAP_MHZ = 356895783.3333333
W0 = 1.0e-6
ZR = math.pi * W0 ** 2 / LAM_TRAP
I_SHALLOW = 7586000.0
I_DEEP = 343134501.6230059
U0_SHALLOW_MHZ = 0.884458
U0_DEEP_MHZ = 40.006309
T_K = 3.6968e-6

LAM_D2 = 780.24e-9
GAMMA_D2_HZ = 6.065e6
I_SAT_MWCM2 = 1.669


def trap_observables(u0_mhz):
    u0_j = u0_mhz * 1e6 * H
    omega_r = math.sqrt(4.0 * u0_j / (M * W0 ** 2))
    omega_z = math.sqrt(2.0 * u0_j / (M * ZR ** 2))

    def quantum(omega):
        x = HBAR * omega / (KB * T_K)
        return (1.0 / math.expm1(x),
                math.sqrt(HBAR / (2.0 * M * omega) / math.tanh(0.5 * x)))

    nbar_r, sigma_r = quantum(omega_r)
    nbar_z, sigma_z = quantum(omega_z)
    return {
        "depth_mhz": u0_mhz,
        "omega_rad_s": [omega_r, omega_r, omega_z],
        "sigma_um": [sigma_r * 1e6, sigma_r * 1e6, sigma_z * 1e6],
        "nbar": [nbar_r, nbar_r, nbar_z],
        "sigma_classical_um": [
            math.sqrt(KB * T_K / (M * omega_r ** 2)) * 1e6,
            math.sqrt(KB * T_K / (M * omega_r ** 2)) * 1e6,
            math.sqrt(KB * T_K / (M * omega_z ** 2)) * 1e6],
    }


def recoil(lambda_m):
    k = 2 * math.pi / lambda_m
    e_rec_j = (HBAR * k) ** 2 / (2 * M)
    return {"k_per_um": k * 1e-6, "e_rec_uK": e_rec_j / KB * 1e6}


def scattering():
    delta_hz = C * (1.0 / LAM_D2 - 1.0 / LAM_TRAP)
    i_wm2 = I_DEEP * 1e-1
    i_sat_wm2 = I_SAT_MWCM2 * 1e-1
    gamma_sc = (GAMMA_D2_HZ / 2.0) * (i_wm2 / i_sat_wm2) / (
        1.0 + (2.0 * delta_hz / GAMMA_D2_HZ) ** 2)
    e_rec = recoil(LAM_TRAP)["e_rec_uK"]
    return {"gamma_sc_hz": gamma_sc, "e_rec_uK": e_rec,
            "heating_uK_per_s": gamma_sc * e_rec,
            "detuning_hz": delta_hz}


def build():
    return {
        "format": "check2-case-v2",
        "case": "dipole_trap",
        "computed_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "physical": {
            "atom": {"species": "87Rb", "mass_kg": M, "temperature_K": T_K},
            "fields": [{
                "name": "840 trap",
                "wavelength_nm": 840.0,
                "frequency_mhz": FREQ_TRAP_MHZ,
                "waist_um": 1.0,
                "direction": [0, 0, 1],
                "polarization": "linear",
                "profile": "gaussian",
                "intensities_mwcm2": [I_SHALLOW, I_DEEP],
            }],
            "head": {"kind": "thermal_harmonic", "temperature_K": T_K,
                     "_comment": "谐振近似下的热平衡；这是显式声明的头，精确非谐版本是另一个 case"},
        },
        "outputs": {
            "depth_mhz": {"shallow": U0_SHALLOW_MHZ, "deep": U0_DEEP_MHZ},
            "intensity_ratio": I_DEEP / I_SHALLOW,
            "trap": {"shallow": trap_observables(U0_SHALLOW_MHZ),
                     "deep": trap_observables(U0_DEEP_MHZ)},
            "recoil": {"420": recoil(420e-9), "840": recoil(840e-9),
                       "1013": recoil(1013e-9)},
            "scattering_840": scattering(),
        },
        "tolerances": {
            "intensity_linearity": 1e-4,
            "depth": 2e-3,        # 3 组基组的已知截断 ~8e-4
            "omega": 1e-3,        # 由 depth 截断传递 ~4e-4
            "sigma": 1e-3,
        },
        "provenance": {
            "depth": "D:/desktop/数值模拟/stirap加热/实验参数.md §840 nm 阱光的 EL 静态反标"
                     "（5S+5P 至 37P/53P，M=1/2）",
            "omega": "U(r)=U0 exp(-2r²/w0²) 曲率 4U0/w0²；U(z)=U0/(1+(z/zR)²) 曲率 2U0/zR²",
            "sigma": "量子热宽度 σ²=(ħ/2mω)coth(ħω/2kT)",
            "recoil": "k=2π/λ，E_rec=ħ²k²/2m",
            "scattering": "Γ_sc=(Γ/2)(I/I_sat)/(1+(2Δ/Γ)²)，Δ=c(1/780.24nm−1/840nm)",
        },
    }


def main():
    path = Path(__file__).with_suffix(".json")
    path.write_text(json.dumps(build(), ensure_ascii=False, indent=2),
                    encoding="utf-8")
    print("wrote", path)


if __name__ == "__main__":
    main()
