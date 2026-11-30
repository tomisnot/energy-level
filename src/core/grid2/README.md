# grid2 — 单体三维外态的 torch 批处理引擎（独立验证中）

**位置**：`D:\code-nosync\energy-level\grid2\`，**故意放在 `src/` 之外**。
`src/core/source_fingerprint.py` 会遍历 `src/` 下所有 `*.py`，新文件一落进 `src/`
就会让主代理正在跑的算例被判成"进程比源码旧"（实测已连拦三次）。等"逐位等价 +
速度"验收都过了，再由主代理停机后整体移入 `src/core/`（自检同时移成
`checks/grid2_selfcheck.py`）。

```
grid2/kernel.py     torch 内核：坐标/动量/吸收层/规范相位/局域指数/观测量
grid2/engine.py     evolve_grid2(...)，签名与 src.core.evolve_grid 对齐
grid2/selfcheck.py  自检（等价性 / npts 无关 / 矩阵指数 / --bound / 速度）
```

跑自检（仓库根目录）：

```powershell
$env:OPENBLAS_NUM_THREADS='1'
python -m grid2.selfcheck            # equiv + npts + expm + bound
python -m grid2.selfcheck --speed    # 64³ / 102 列 / 120 µs
```

## 一、与旧引擎的三处**有意**差异

1. **吸收层是局域哈密顿量的虚对角元**，每步都在指数里。
   `W(r)` 在列空间上是单位矩阵的倍数，与 `H` 严格对易，所以
   `exp(-i(H - iW)dt) = exp(-iHdt)·exp(-Wdt)` 是**精确**因式分解。
   旧引擎是"每 8 步在某个相位点外挂一次掩膜"，并且驱动分支整段跳过吸收
   （四个 bug 见任务书）。
2. **传播步长网格只由 `dt` 与包络边沿决定**，输出采样点不切步。
   采样落在步内时用"从上一格点的部分步"求值 ⇒ 末态与 npts 无关。
3. **轨迹维并进张量** `psi = (n_traj, nx, ny, nz, n_cols)`：局域传播子（一次
   `eigh`）对整批轨迹共享；衰变跳跃逐轨迹判定，但位置空间重构/FFT 整批一次。

## 二、已验证（数字）

| 项目 | 结果 |
|---|---|
| 等价性（两能级+衰变跳跃，单轨迹同 seed） | 逐列 `1.8e-14` |
| 等价性（三能级+双载频+高斯轮廓，P=9，27 列，16 步） | `2.7e-12` |
| 等价性（同上但 `subspace="exact"`，3 列） | `5.5e-13` |
| 等价性（束缚模 prepare/recapture） | pops `4.8e-15`，recapture `3.6e-15` |
| **npts × 轨迹数无关**（吸收层开，absorbed=0.3694） | 最大偏差 `2.4e-15` |
| **自由飞行 vs 独立矩阵指数**（8³，(K−iW) 稠密 expm） | dt=8→`5.7e-8`，4→`1.4e-8`，2→`3.6e-9`，1 ns→`8.9e-10`（二阶收敛） |
| **`--bound` 回归** | grid2 `0.9999999875631780 / 0.3844214110524015`；现引擎 `0.9999999875631733 / 0.3844214110524024`（基线 `…733 / …235`） |
| **光子阶不足报错** | M=1 被 `_assemble_grid_fields` 拦下（判据是 `sambe._required_blocks`，两条引擎共用）；M=2 跑通且与旧引擎差 `5.8e-14` |

> 光子阶/连续共振的判据**不是 grid2 新写的**：`_assemble_grid_fields` 已内置
> `sambe._required_blocks` 的连续共振链与近简并装扮检测。grid2 直接复用它，
> 因此"截断是报错还是静默"与 sambe/mix 同一条口径。

## 三、速度（**未达 5×，这是本轮的主要问题**）

同一台机器（本地 RTX 4050 Laptop，complex64，torch 后端），64³ / 102 列 /
dt=32 ns，**同一配置**下：

| 场景 | 现引擎 | grid2 单轨迹 | grid2 batch=4 | 每轨迹加速 |
|---|---|---|---|---|
| 均匀轮廓、无衰变（375 步） | 20.5 ms/步 | 16.8 ms/步 | 14.7 ms/步 | **1.4×** |
| 均匀轮廓 + 5 条自发通道（100 步） | 78.2 ms/步 | 92.4 ms/步 | 76.7 ms/步 | **1.0×** |

显存（64³ / 102 列 / complex64）：batch=4 分配 `1.0 GB`；batch=8 峰值 `5.9 GB`；
batch=16 按同口径外推 ~12 GB（A4000 15.35 GB 放得下，带衰变时建议 `traj_batch=12`）。

**诊断**：旧引擎在均匀轮廓下已经**不是延迟受限**，而是显存带宽受限——
每步的代价 ∝ `n_traj × N_points × K`（半踢 2 次、局域 matmul、位置空间重构）。
批处理只能摊掉**每条轨迹固定**的开销（内核发射、host 同步、`eigh`），摊不掉
与轨迹数成正比的数据搬运。所以"把轨迹并进张量"本身在均匀轮廓下拿不到 5×。

能拿到大倍数的两条路（尚未测完）：

1. **空间轮廓（逐格点 eigh）**：旧引擎每个格点、每条轨迹各做一次 `eigh`，
   grid2 每批只做一次 ⇒ 理论加速 ≈ batch。16³+102 列的高斯轮廓基准在本机
   10 分钟没跑完（逐格点 `eigh` 本来就是 docs §4 说的 90% 墙钟），需要到
   远程 A4000 上测。
2. **衰变路（每步一次 host 同步）**：旧引擎每条轨迹每步一次
   `xp.sum(...)→host`；grid2 每批一次。本机没测出收益，怀疑是 4050 上
   Python/发射开销占比不同，需要远程复核。

**结论**：`≥5×` 这一条**还没达成**，而且不是调参能补的——得先确定生产算例的
`space`（uniform 还是 gaussian）与 `subspace`，再决定优化方向。若生产是
uniform + 无衰变，5× 在带宽上不可能，需要换口径（例如把"批处理"的收益
说清楚，或用 compact 列集合降低 `K`）。

## 四、未实现（**显式报错**，不静默降级）

`detector` / `fluorescence` / `calibrated_readout` / `recapture.phase_space` /
`prepare.kind="harmonic"` 一律 `NotImplementedError`，消息里写明"这是另一套判据/
账目，请用 evolve_grid 或补一条逐位对拍的实现"。`external_view` 只给 warning
（诊断量，不影响物理）。

## 五、当前卡点（2026-11-25 21:20）

1. **`src/core/evolve_grid.py` 被改出一个 NameError**（工作区未提交改动，
   mtime 21:16:38）：`record()` 里用了不在作用域的 `dt`
   （`expected = float(np.exp(-1e-3*dt*gamma.max()))`），第一次 `record` 就炸。
   后果：**任何带衰变通道的 `evolve_grid` 跑不了** ⇒ 我的
   `--equiv` 里"两能级+衰变跳跃"这条 A/B 现在被旧引擎自己挡住
   （21:04 那次是通过的，数字 `1.8e-14`）。不带衰变的三条 A/B 不受影响。
2. **速度未达 5×**（见第三节），需要先确定生产算例的 `space` / `subspace`。

## 六、下一步

1. 用远程 A4000 复测：均匀 vs 高斯轮廓 × 有无衰变，定位旧引擎 2.3 h 到底花在哪。
2. 若生产走 `subspace="exact"`（列集合本来窄），把 `traj_batch` 放到 16、
   复核 `kick_tensor` 的整块因子（本轮已把三次一维广播换成一次整块乘法，
   带宽少 1/3）。
3. 补 `detector` / `phase_space` 读出（都要与旧引擎逐位对拍）。
4. 确认"内态继承 mix"：用 0D（空间均匀、无动能）算例对拍 `evolve_mixed`
   （`r_crit=1` 关掉 AC 化时两者应是同一个精确模型）。

## 七、通用高斯混合初态 `prepare.kind="gaussian_mixture"`

这是**引擎能力**，不是某个实验的配置：EL 源码与 data 目录**不内置**任何
分量数、宽度、动量、权重或温度值。分量表由配置层外部传入：

```python
dynamic.external = dict(
    prepare=dict(kind='gaussian_mixture',
                 table_file='<外部 JSON>',
                 state_labels=['5S...'],   # 或让 psi_single 唯一选中一个内态
                 mirror_kz=False,          # True: 每行展开为 ±kz 对称对，各半权重
                 weight_tol=1e-8),
    ...)
```

外部 JSON 结构：

```json
{"columns": ["x_um","y_um","z_um","sx_um","sy_um","sz_um",
             "kx_per_um","ky_per_um","kz_per_um","weight"],
 "rows": [[...], ...],
 "units": {"length":"um", "momentum":"rad/um"},
 "meta": {"provenance":"..."}}
```

- 每分量是**纯高斯** `prod_a (2πs_a²)^-1/4 exp(-(r_a-c_a)²/(4s_a²)) exp(ik_a r_a)`；
  `s` 是密度标准差，`k` 单位 rad/µm，`c` 相对网格各轴中心（中点）测量。
- 混合是**经典非相干**的：`rho = Σ_i w_i |ψ_i><ψ_i|`。不同分量的振幅**绝不**
  相加；每条轨迹带权 `w_i` 走 grid2 现有 `probe_logs` 加权账本，
  `n_traj =` 表行数（`mirror_kz=True` 时为展开后行数）。
- 校验只查结构：列完整、宽度为正、权重有限且归一化、单位正确、
  唯一内态、不与 `thermal_K` / `k0_xyz_per_um` / `sigma_*_um` 重复计动量/宽度。
  不检查分量数，也不假定任何具体宽度值。
- 与 `harmonic` / `gibbs` / 显式束缚模并存；只支持 `method=grid2`。
- 自检：`python checks/check_grid2_gaussian_mixture.py`（合成 3 分量表，
  不跑三色线演化）。
