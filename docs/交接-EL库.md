# 交接：EL 库（单原子/双原子量子演化引擎）

> 这是**库**的交接。物理项目（STIRAP / 87Rb / DEX / 蓝线绿线）的交接在：
> `D:\desktop\数值模拟\docs\交接-STIRAP项目.md`。
> 本仓库只放引擎、模块、口径、依赖边界、自检；**不放某个实验的结果与图**。

---

## 0. 一句话现状

**生产引擎是 torch 版（`src/core/grid2/`）。** 旧的 numpy/cupy 引擎已归档到
`archive/evolve_grid_legacy.py`，只被 `checks/grid_external_selfcheck.py` 当固定对照。
`dynamic.method="grid"` 与 `"grid2"` 都路由到 torch 引擎。

## 1. 三条硬规矩（违反会出"静默错数"）

1. **不许在 `src/` 里 import `archive/`**（归档是叶子，改它不影响生产）。
2. **不许在 `archive/` 里加功能**；要改就改 `src/core/grid2/`。
3. **不许新增近似而不声明**。只允许"截断"，且必须给出误差上界并在结果里报出。

## 2. 模块地图

```
src/core/
  grid2/                 ★ 生产引擎（torch）
    kernel.py            395 行，自包含：空间网格/动能踢/吸收层/局域传播子/观测量
                         外部依赖只有一个常数 CONV
    engine.py            引擎外壳：setup / 步循环 / 采样 / 结果。借库的公共物理（见 §3）
    gibbs.py             n̄≪1 深阱的精确吉布斯初态（自己的 Krylov，不用 bound_modes）
    selfcheck.py         15 项自检（开发用，允许 import archive 做对照）
  grid_geometry.py       纯几何：网格坐标/光束方向/相位参考/空间轮廓/吸收层速率/时间分段
  grid_fields.py         Sambe 光子块与波场装配、ARC 衰变通道（带落点）、反冲方向、包络地板
  grid_modes.py          prepare/recapture 的束缚模分派（两引擎平级使用）
  grid_harmonic.py       谐振近似初态（从阱曲率算 σ/n̄/ω，纯标量）
  grid_phase_space.py    相空间判据（逐态阱势 + 从 ψ 读动量）
  grid_detector.py       切片判据
  grid_subspace.py       严格可达块（ReachableBlocks）
  grid_bound*.py         束缚谱：移位逆 Lanczos、Schur 约化、谱投影
  sambe.py / evolve_mixed.py / evolve_rwa.py / evolve_twofield.py / hard.py / rydberg.py
                         其它档位的引擎
  runspec.py / protocol.py   配置 → 运行 → 引擎分派（引擎表在 runspec:89 附近）
  field_build.py         场矩阵组装（偏振、空间轮廓、A_plus）
  source_fingerprint.py  源码指纹守卫（源码改了必须重启 EL）
archive/                 历史归档（见 archive/README.md）
checks/                  118 个自检；本链路常用 4 个（§5）
docs/                    本仓库的口径与设计文档（包括本文件）
```

## 3. `grid2` 的依赖边界（详见 `docs/grid2-依赖边界.md`）

| 共享件 | 性质 |
|---|---|
| `grid_geometry` / `grid_fields` / `grid_modes` | **库的公共物理**（2026-11-26 从旧引擎抽出，两引擎平级） |
| `grid_harmonic` / `grid_phase_space` / `grid_detector` / `grid_subspace` | 公共（判据/列选择/标量） |
| `grid_bound.bound_modes` | **已知慢**（32³ ≈ 183 s），只在显式要求"束缚模初态/projector 读出"时触发 |

**`grid2` 没有把旧引擎的私有实现带进来。**

## 4. 引擎矩阵：该用哪个

| 引擎 | 状态 |
|---|---|
| **`grid` / `grid2`** | **同一个 torch 引擎**（生产）。吸收层是局域哈密顿量的虚对角元 |
| `sambe` | 单体多光子块；光子阶守门（连续共振链）在这里和 grid 都有 |
| `mix`（`evolve_mixed`） | **带衰变时不可用**：`auto_decays` 把真实跃迁记成 loss（已修，转 Lindblad，慢） |
| `hard` / `rydberg` / `twofield` | 各近似档 |
| `evolve_reference` | Lindblad/精确参考，带容差；**独立验收基准** |
| `archive/evolve_grid_legacy.py` | 旧 cupy 引擎，只做回归对照 |

## 5. 自检（改代码后至少跑这 4 个）

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:KMP_DUPLICATE_LIB_OK='TRUE'
D:/python310/python.exe -B -u checks/grid_external_selfcheck.py --bound   # 归档基线逐位不变
D:/python310/python.exe -B -u checks/runspec_contract_selfcheck.py        # PASS=5
D:/python310/python.exe -B -u checks/dissip_contract_selfcheck.py         # PASS=3
D:/python310/python.exe -B -u -m src.core.grid2.selfcheck                 # 15 项
```

`--bound` 基线：`recapture 0.9999999875631733 0.38442141105240235 [-0.01025031 ...]`。
**这个数字变了就等于改了物理，必须解释。**

`grid2` 自检的 15 项里，物理验收靠**独立参考**而不是旧引擎：
Rabi 闭式 **7.8e-16**、三能级 STIRAP vs `evolve_reference` **4.8e-9**、自由飞行 vs 稠密 `expm` **8.9e-10**、
phase_space 对旧引擎 **2.2e-9**、harmonic **4e-14**、cpu/cuda **4.3e-6**、零 host 同步、范数重标 **1.0e-6**。

## 6. 已验证的口径（别重复踩）

### 6.1 精度
- **`eigh` 必须双精度**：H 的组装与对角化用 `complex128`，**只把 (K,K) 幺正阵降到传播精度**。
  原因：基组对角可到 1e8–1e9 MHz，float32 在 1e9 处的间隔 ~64 MHz，比耦合（52/30 MHz）还大。
  修前 c64 误差 1.9e-2，修后 **1.8e-7**（比旧引擎还准 2600 倍）。
- **`complex64` vs `complex128`**：c128 下新旧引擎逐位相同；c64 的误差用 `norm_drift` **抓不到**
  （drift 只有 1e-6）——它是本征矢/相位误差，不是范数误差。
- **`dt` 收敛**：32→16 ns 差 1.0e-4，二阶收敛 ⇒ dt=32 ns 够用。

### 6.2 性能
- **结果 payload 是最大的坑**：`psi_phys` 是 `(dim,nx,ny,nz)` 整块数组（48³/dim32 = 54 MB）。
  默认不返回，只有 `external.keep_psi` 为真时才给（旧引擎本来就这样）。
  修前一次 2 µs 的运行要搬 54 MB（117 s），修后 6 KB。
- 引擎本身：48³/4 轨迹/2 µs 步循环 **0.028 s**、全过程 **1.6 s**。
- 步内耗时分布：`fft+吸收+lost` 占 **84%**（`kick` 11%+4%）。
  若要再快：K 移到次轴（FFT 往返 19.3→10.5 ms，**1.8×**）、`lost` 归约限吸收层壳层（**~3×** 该项）。
- **`external.timing=true`** 打开逐阶段计时，会打印到 worker.log。

### 6.3 吸收层（开放域边界）
- 实现：局域哈密顿量的**虚对角元** `−iW(r)`，与位置相关，**不依赖输出点数**。
- 起点必须大于该时刻的**最大捕获半径**（慢原子 `r_max=w0√(ln(U0/K)/2)` 可到 2–3 µm）。
- 不变性已验证：npts 2/65/257 → 0.03675/0.03662/0.03662；轨迹数 1/4/16 → 0.09408901 逐位相同
  （2 态（无布居）+ARC 与 1 态也逐位相同）；vs 稠密 `expm` dt=4 ns 差 2e-5，二阶收敛。

## 7. 操作纪律（都是踩出来的）

1. **源码只用 `edit`/Python 改**，不用 PowerShell 字符串替换（曾把文件写成 8 行、还提交过 SyntaxError 版本）。
   改完先 `python -c "import ..."`。
2. **每次提交远程前回读 `dynamic.t_max` 与阱时窗**（曾忘改 `t_max`，把 70 µs 当 40 µs 读）。
3. **先插桩再动手**。两次"修好了"都是猜的；真因分别是 cupy 算子类型、结果 payload。
4. **远程顺序**：`python -m remote_compute sync slm` →（失败重试一次）→ `close_software(EL)` → `open_software(EL)`。
5. ~~不用 `el_submit_group`~~ **已于 2026-11-26 修好**：现在**先回 `group_id` 再异步跑**，
   失败/取消即停（不再杀一格推进下一格）；用 `read_group` 查、`cancel_group` 停整组。
   固定网格优先用它，并给 `max_wall_s` 兜底。
6. ~~`el_cancel_job` 常报 `job_not_cancellable`~~ **已修**：根因是命令声明面漏了 `cancel_supported`。
   现在回 `cancel_requested` 并真的停到 `cancelled`；`read_job` 带 `worker_pid` + `kill_hint`。
   硬杀只在协作式不生效时用（会留下不完整卡片）。

**2026-11-26 新增的两条纪律**：

9. **进度看 `stage` 不看百分比**：阶段名含传输字节数（`回传结果 12.3 / 54.0 MB`）。
   百分比卡在收尾段、而真实进展在传文件——这是"引擎慢"与"传文件慢"唯一的区分手段。
10. **复现用 `read_spec(run_id)`**：卡片上的输入面板只是投影；完整快照（`groups.list`/
   `waves_*`/`dynamic.external`）另存在 `<run_id>.spec.json`。
7. **结果键**必须在 `result_schema.py` 白名单里才进卡片，且**不能是 ndarray**（要 `[float(v) for v in ...]`）。
8. **cupy/numpy 混用**：`xp.exp(cupy)(numpy_array)` 报 `Unsupported type <class 'numpy.ndarray'>`；
   必须先 `xp.asarray`。`float(cupy 0-d)` 不可用，要 `.get()`。

## 8. 未做的事（想过没实施）

| # | 想法 | 解决什么 |
|---|---|---|
| 1 | **ε 重要性裁剪 + 通量增补** `p_c+inflow·dt<ε` 裁列；`|ΣΩ_lc ψ_c|·dt>ε` 增补 | 不用试"加几个能级"、不用分段换基组；dim 750→~150 |
| 2 | **Lanczos 半玻尔兹曼抽样**（`grid2/gibbs.py` 已有雏形） | 取代慢的 `bound_modes`（32³ 183 s） |
| 3 | FFT 布局 `(B,K,nx,ny,nz)` | FFT 往返 1.8× |
| 4 | `lost` 归约限吸收层壳层 | 该项 ~3× |
| 5 | `detector`/`fluorescence`/`calibrated_readout` 在 grid2 补齐 | 现为显式 NotImplementedError（不静默） |
| 6 | 简并通道整组投影 | 不可区分发射破坏核自旋相干（0.5→1）；补丁在 STIRAP 工作区 `tools/bbr_degenerate_patch.md` |

## 9. 远程环境

```
ssh -i %USERPROFILE%\.ssh\id_ed25519_el_slm atomicqpu@100.74.217.103   # 主机名 SLM，Windows
python: D:\Anaconda\python.exe；GPU: A4000 15.35 GB
torch 2.13.0+cu130（cuda 可用，需 KMP_DUPLICATE_LIB_OK=TRUE）
```
GPU 上常驻若干 Windows 应用的 CUDA 上下文（MVS/msedge/Taskmgr/copilotapp/SystemSettings），
**不是我们的残留**；我们的作业都应清零后再提交。
