"""check2 标准数值策略（引擎旋钮，不属于参考值）。

参考值只描述物理（原子/场/时序/温度）；这些旋钮是 check2 的统一标准，
由本文件给出，不写进 reference/*.json。这样“输入=物理，输出=引擎量”的
黑箱契约才成立。
"""
POLICY = {
    "n_xyz": [16, 16, 16],          # 静态派生量只需要焦点附近，16³ 足够
    "half_um": 0.5,                 # 盒子半宽
    "dt_ns": 1.0,
    "M": 1,
    "subspace": "exact",
    "single_precision": False,      # complex128
    "keep_psi": False,              # 需要 ψ/密度时由 case 覆盖
    "n_traj": 1,
    "seed": 1,
    "thermal_seed": 1,
}
