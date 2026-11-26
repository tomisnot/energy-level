# grid2（生产引擎）的依赖边界

> 写给维护者。**生产引擎是 torch 版**；`dynamic.method="grid"` 与 `"grid2"` 都路由到它。
> 旧 numpy/cupy 引擎已归档到 `archive/evolve_grid_legacy.py`（只被 `checks/grid_external_selfcheck.py`
> 用作回归对照，生产路径不导入）。归档说明见 `archive/README.md`。

## 一、三条硬规矩

1. **`src/` 里不许 import `archive/`**（归档是叶子，改了它不影响生产）。
2. **不要在 `archive/` 里加功能**；要改就改 `src/core/grid2/`。
3. `archive/` 已从源码指纹里排除，改它不会触发"源码比进程新"的守卫。

## 二、`grid2` 的依赖图（源码级，逐条核对过）

```
grid2/__init__.py → .engine
grid2/kernel.py   → src.core.evolve_util (CONV)          ← 内核只有这一个外部依赖
grid2/gibbs.py    → src.core.grid_phase_space (_shift_table)  ← 只为拿逐态阱深表
grid2/engine.py   → .kernel .gibbs
                    src.core.grid_fields      场装配 + 衰变通道 + 小工具
                    src.core.grid_modes       prepare/recapture 的束缚模分派
                    src.core.grid_geometry    网格/光束几何/吸收层/时间分段
                    src.core.grid_harmonic    谐振 σ（纯标量）
                    src.core.grid_phase_space 相空间判据参数
                    src.core.grid_detector    切片判据参数
                    src.core.grid_subspace    可达块列选择
grid2/selfcheck.py → .engine evolve_mixed evolve_reference grid_geometry evolve_util
                    （**开发用**，不是生产依赖；它是唯一允许 import archive 的地方之一）
```

## 三、共享件清单：哪些是公共物理，哪些是历史包袱

| 模块 / 函数 | 干什么 | 性质 |
|---|---|---|
| `grid_geometry`（新）<br>`grid_from_spec` / `spatial_geometry` / `field_profile` / `wave_k` / `absorber_layer` / `_time_segments` / `_cast` / `_copy` / `_fill` / `_dot_grid` | 纯几何与场轮廓：网格坐标、光束方向与相位参考、空间轮廓、吸收层速率、时间分段 | **公共物理**（从旧引擎抽出，不含引擎状态） |
| `grid_fields`（新）<br>`_assemble_grid_fields` / `_decay_channels` / `_recoil_direction` / `ENV_FLOOR` | Sambe 光子块与波场矩阵装配；ARC 衰变通道（带落点）；反冲方向；包络地板 | **公共物理** |
| `grid_modes`（新）<br>`_trap_modes` | 给定场与温度产出初态：谐振近似 / 束缚模抽样 / 谱投影；`recapture` 的 projector/rows 也走它 | **公共物理**（两引擎平级使用，谁都不拥有它） |
| `grid_harmonic.trap_harmonic_state` | 从阱曲率算 σ / n̄ / ω（**纯标量**） | 干净 |
| `grid_phase_space.PhaseSpaceReadout` / `_shift_table` | 相空间判据本体（逐态阱势 + 从 ψ 读动量）的参数与判据 | 判据复用；张量运算在 torch 里 |
| `grid_detector.GridDetector` | 切片判据（区域 + 内态白名单） | 判据复用 |
| `grid_subspace.ReachableBlocks` | 严格可达块（列选择） | 公共 |
| `grid_bound.bound_modes` | 移位逆 Lanczos 求束缚谱 | **慢（32³ ≈ 183 s）**：只在 `_trap_modes` 的 modes 分支用；`grid2` 的 `prepare.kind="gibbs"` **不用它**（自己的 Krylov） |

**结论：`grid2` 没有把旧引擎的任何私有实现带进来。** 唯一的"历史"是两处：
`_trap_modes` 这条分派链（现在已独立成 `grid_modes`，两引擎平级）和它下面的 `bound_modes`（已知慢）。
两者都只在"用户显式要求束缚模初态 / projector 读出"时才被触发；蓝线、绿线都不走那条路。

## 四、两处已知的、写在代码里的近似/保守

1. **`_assemble_grid_fields` 在拿不到 `psi0` 时用 `ones(n)/√n` 兜底求光子阶** —— 这是**保守**的
   （只会多要块、不会少要），写在函数注释里；若将来改成显式报错，需要先保证调用点都能给出 `psi0`。
2. **`prepare.kind="harmonic"`** 是**近似**（解析 σ 比束缚模真值窄 9–11%）。要精确就用
   `prepare.kind="gibbs"`，但它只在 `n̄ ≪ 1` 的深阱上可信（真实 840 nm 阱 kT/ħω≈49，满足）。

## 五、改代码时的自检顺序（最小集）

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:KMP_DUPLICATE_LIB_OK='TRUE'
D:/python310/python.exe -B -u checks/grid_external_selfcheck.py --bound   # 归档基线，须逐位不变
D:/python310/python.exe -B -u checks/runspec_contract_selfcheck.py        # PASS=5
D:/python310/python.exe -B -u -m src.core.grid2.selfcheck                 # 15 项
```
