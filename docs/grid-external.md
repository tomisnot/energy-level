# EL 单原子三维外态

`dynamic.method = "grid"` 从原子能级、偶极矩阵元和电磁场组装哈密顿量。外态动能用三维 FFT 传播，局域项在截断的 Sambe 空间传播。要按实验误差要求检查盒长、网格间距、时间步长、光子阶数、原子基组和轨迹数。

## 时间轴

含时运行统一使用 `dynamic.time_ns`。均匀采样填 `{"end": 24000, "samples": 6}`，省略 `samples` 就取初末两个点。指定观测时刻可直接填 `[0, 1000, 4500, 24000]`，从零开始严格递增，最后一个值就是演化结束时刻。扫均匀时间轴的终点用 `dynamic.time_ns[end]`。

## 单原子 TN 配置

基本运行填 `groups.list`、`dynamic.psi_single`、`dynamic.method = "tn"` 和 `dynamic.time_ns` 四项。宿主指定元素，单原子模式为默认。

| 可选项 | 含义 |
|---|---|
| `field.B_gauss`、`field.E_vpcm`、`dynamic.waves_single` | 静磁场、静电场和实际参加演化的驱动波形 |
| `dynamic.decay_index`、`dynamic.decays` | 自动、禁用或手填衰变通道 |
| `external.mass_kg`、`initial_mI`、`gravity_m_s2`、`bbr_temperature_K`、`thermal_K` | 质量、核自旋投影、重力加速度、黑体浴温度和初态运动温度。这里的 `external` 指 `dynamic.external` |
| `external.box_um`、`solve.N_XYZ`、`external.nyquist_sigma` | 计算盒和 FFT 分辨率。盒可填全轴共用的 `[-4, 4]` 或 x/y/z 各自的边界对。网格点数可填一个偶数或三轴偶数。省略网格点数时，零温默认每轴 64 点，非零温度按热动量带宽估算，`nyquist_sigma` 默认 3 |
| `solve.DT_NS` | 局域场、动能、吸收和辐射的时间格点上限，独立于输出采样时刻。省略时，有场或吸收的区间使用 0.05 ns 上限。窄包络和辐射速率可进一步限制格点间距。能解析合并的传播可以跨过多个格点 |
| `solve.PER_FREQ_M`、`solve.BBR_N_MAX` | 传播载频的 Sambe 光子阶、黑体跃迁总速率的主量子数上限。光子阶可给统一整数或按活跃载频首次出现顺序逐项给出 |
| `solve.TRUNCERR`、`solve.CHI_MAX`、`solve.R_CRIT` | 单次压缩的相对范数误差目标、可选键维资源上限、可选远失谐混合幅度上限。默认分别为 `1e-10`、自动选秩、`0`。结果报告 `chi_actual_max`、实际压缩误差和 `truncerr_met` |
| `external.absorber` | 可选的吸收层，设 `fraction` 为单侧层宽占半轴的比例。可另设 `speed_mm_s`，默认 240，以该速率穿过整层时波函数振幅按连续轮廓估计衰减至 \(e^{-1}\) |
| `external.n_traj`、`seed`、`traj_batch`、`gpu`、`subspace` | 轨迹数、随机种子、每批轨迹数、CPU/CUDA 选择、严格可达块开关。批量默认 16，设备默认自动，子空间默认 `exact`，也可设 `off` |

自由高斯波包可设 `external.sigma_um`、`center_um` 和 `k0_xyz_per_um`。宽度可共用一个数或分别给三个，位置和初始波矢用三轴向量。自由波包默认一条轨迹。阱热制备改用 `external.prepare`，默认 800 条轨迹，两种制备共用外层 `thermal_K`、`n_traj`。配置 `prepare` 时需给 `depth_uk`，可调 `waist_um`、`wavelength_nm`、`direction`、拟合容差 `tol` 和 Halton 起始偏移 `halton_offset`。

## 光场

每个 `dynamic.waves_single` 波形可配置自己的空间参数。方向是实验室坐标下的非零矢量，引擎将其归一化。量子化轴沿实验室 (z)。

```json
{
  "space": {
    "kind": "gaussian",
    "direction": [0, 0, 1],
    "origin_um": [0, 0, 0],
    "w0_um": 1.0,
    "phase_rad": 0
  }
}
```

`kind = "uniform"` 表示平面波。高斯束使用近轴场的幅度、波前曲率和 Gouy 相位。波形的光强用 `intensity_mwcm2`。方向集中在 `space.direction`。椭偏光的 `elliptical` 只填主轴角 `theta_deg` 和椭偏角 `eps_deg`。省略方向时，π 偏振沿 +x 传播，σ± 和椭偏沿 +z 传播。

TN 直接用任意方向平面波的三个一维相因子。算符对空间坐标的依赖和通道间的反冲差异共同决定张量布局。只有一个坐标需要与内态联立、且键维上限允许完整存储这份联合态时，`paired_axis` 报告该坐标。与空间项耦合的内态项一同进入 Magnus 生成元，独立的内态块用矩阵指数推进。空间修正为空时，内态的两个半步合成一次。

固定高斯束的近轴复轮廓在建模时用张量列交叉插值编译，沿网格分片验证最大误差。空间因子可合并到一个 MPO，时间包络给末端的稀疏内态耦合加权。联合收缩后统一压缩，`profile_bank_actions` 记录执行次数。`max_profile_rank` 是单个轮廓的最大算符键维，`max_profile_abs_error` 是轮廓拟合的最大逐点误差，`max_profile_step_error` 是轮廓表示误差对一次局域传播的贡献上界。

STIRAP 的 420 nm 光可用 `[1,0,0]`，1013 nm 光用 `[-cos(θ),sin(θ),0]` 的数值。DEX 使用同一 1013 nm 波矢。

## 辐射与流失

`dynamic.decay_index = 0` 按电偶极跃迁计算基组内分支，并用 ARC 细结构总速率计入离开基组的流失。要保留衰变级联，基组须包含对应的中间态和末态。有超精细资料的态使用已有的超精细本征态。没有超精细常数的态保留独立核自旋投影与核 Zeeman 能量。

`dynamic.external.bbr_temperature_K` 控制各向同性黑体浴，`solve.BBR_N_MAX` 控制其束缚态总速率的截断。辐射浴采用频率分辨的 Born–Markov 电偶极跳跃，布居与流失分别输出。处于无超精细常数能级的初态需给 `dynamic.external.initial_mI`。手动衰变的端点采用输出中的完整态名。

### TN 暗段推进

关光后保留当前内态振幅，用同一个事件时钟处理所有轨迹。自由运动与对角衰减可以分别推进时，正交通道按条件生存概率 \(S_n=\sum_i p_i\exp(-\Gamma_i n\Delta t)\) 抽取下一次跳跃，\(p_i\) 是时钟开始时的布居。全零辐射率给出无穷等待时间。同一能级的多个光子列需要相干叠加时，按逐步衰减得到的概率上界抽取候选时刻，只在候选点检验真实跳跃概率。发生跳跃后，根据新状态刷新时钟。事件使用原有时间格点，内部采样点沿同一条无跳跃轨迹取值。

联合张量和共同反冲的轨迹可直接积分跨步动能，包括匀重力。吸收、耦合衰减或其他仍需逐步作用的算符保留原格点推进，候选时钟省去中间的抽样与重构。相邻的精确动能半步在观测与候选边界之间合并。只读布居且光子列与能级一一对应时直接取列权重。空间恒定作用与动能对易且包络恒定时也可合并整段。

运行卡的 `performance` 中，`n_propagation_steps` 是各批实际状态推进次数，`n_dark_steps_skipped` 是暗段跨过的格点数，`n_dark_jump_proposals` 是候选轨迹次数，`n_fused_kinetic_kicks` 是合并的动能半步对数。`n_steps` 保留单批时间格点数的口径。

## 制备与重捕获

### TN

读出用 `dynamic.external.recapture`。独立阱光填 `trap`，必填 `wavelength_nm`、`intensity_mwcm2`，可另填 `waist_um`、`direction`、`origin_um`、`phase_rad`、`pol` 和 `elliptical`。引用已有波形则填 `field`。绿线的 840 nm 重捕获阱用 `trap` 单独装配。读出阱的 Sambe 阶由 `recapture.photon_order` 控制，省略时自动选择。

TN 的 `dynamic.external.gravity_m_s2` 是实验室坐标下的加速度向量，单位为 m/s²。例如 `[0, 0, -9.80665]` 表示重力沿负 z 轴，省略时取零。传播哈密顿量包含 `−m g·r`，用加速表象积分动能。读出使用传播后的实际位置和实验室系动量，制备和重捕获阱谱按各自定义的光阱计算。

在 `recapture` 中选择 `phase_space: {}` 或 `bound_modes: {}`。相空间判据默认 `sharp`，也可选 `acceptance` 并单独设其 `temperature_K`，省略时使用运动初态温度。阱势插值节点数 `potential_samples` 默认 96。两种读出都将末时刻概率和标准误写成标量 `recapture_probability` 和 `recapture_stderr`。相空间另外返回 `recapture_series`。显式本征模路径按外态网格、阱哈密顿量和求解设置缓存模式，在各次运行的读出时刻计算实验室系相位。

TN 相空间读出的阱哈密顿量使用演化所选的完整原子基组。每条轨迹在每个读出时刻按实验室系布居从大到小保留能级，直到达到 `recapture.phase_space.population_coverage`。默认值为 `0.999`，设为 `1` 可保留所有非零布居态。每个保留态由自身的阱势决定能否重捕获，处处排斥的态贡献零。

末时刻的丢弃布居见 `recapture_omitted_population`，逐点结果见 `recapture_series.omitted_population`。该量按存活权重计算，给出这项截断导致的 RR 低估上界。截断前的完整轨迹用于计算 `sharp` 判据中的平均动量，保留布居的权重按原值累加。

`bound_modes` 下集中设置指定谱窗的 `state_labels`、`anchor`，引用已有波形时的 `amplitude`，以及 `max_modes`、`edge_tolerance`、`reduction`。高级选项有 `spectral_backend`（SciPy 或 Torch），SciPy 使用的 `fft_workers`，以及 `inverse_mode`（Schur 或 Krylov）和 Krylov 的 `inverse_rtol`。报告中的 `certified_mode_floor` 根据整个离散盒的哈密顿量计算。求解器通过跨过连续谱阈值确认已覆盖束缚能窗。

在 TN 的 `bound_modes` 中设置 `probability_tolerance` 可启用直接谱投影，例如 `{"probability_tolerance": 0.005}`。这个误差预算用于当前 Dirichlet 盒内的系综重捕获概率。求解器沿用指定的 `state_labels` 和束缚能窗，直接计算末态的谱权重。`recapture_projection` 返回 `lower`、`upper`、`absolute_error` 和 `tolerance_met`，`recapture_probability` 是区间中点。`max_modes`、`edge_tolerance`、`reduction` 和显式求模的求解器选项用于本征模路径。

远通道和目标谱带充分分离时，直接投影自动用 Schur 补保留虚跃迁能移，只在近通道展开末态。远通道动能、投影和局域矩阵插值的误差并入概率区间。近阈值读出用同一条 Lanczos 递推计算多个能量余量下的区间，再取交集。精度仍不足时，求解器在内存允许的轨迹上用全通道复算。可在完整结果的 `error_report.bound_readout` 中查 `spectral_operator = "compact_schur"`、`probe_channels` 和 `refinement.workspace_limited_rows`。

#### TN 重捕获运行示例

下面的 MCP 入参模拟 Rb-87 从热制备阱释放，在重力下演化 1000 ns 后用独立的 840 nm 阱读出。示例用两条轨迹和小网格核对流程。

```json
{
  "system": {
    "dynamic.mode": 0,
    "field.B_gauss": 21.7,
    "dynamic.psi_single": ["F", 5, 0, 0.5, -2, -1010022360.279125],
    "dynamic.time_ns": {"end": 1000, "samples": 2},
    "dynamic.decay_index": 1,
    "dynamic.external": {
      "thermal_K": 0.000002,
      "prepare": {"depth_uk": 42.4473, "waist_um": 1, "wavelength_nm": 840},
      "gravity_m_s2": [0, -9.80665, 0],
      "recapture": {
        "trap": {
          "wavelength_nm": 840,
          "intensity_mwcm2": 343134501.6230059,
          "waist_um": 1,
          "direction": [0, 0, 1]
        },
        "photon_order": 1,
        "bound_modes": {"probability_tolerance": 0.005}
      }
    }
  },
  "solve": {
    "dynamic.method": "tn",
    "groups.list": [
      {"n": 5, "l": 0, "j": 0.5},
      {"n": 5, "l": 1, "j": 0.5},
      {"n": 5, "l": 1, "j": 1.5}
    ],
    "solve.N_XYZ": [48, 48, 48],
    "solve.DT_NS": 8,
    "dynamic.external": {"box_um": [-4, 4], "n_traj": 2, "seed": 7, "gpu": false}
  }
}
```

1. 将同一份 `system`、`solve` 传给 `query_levels`。更换静场、基组或初态时，从回执的 `key` 取身份键。直接谱投影用单一初态作为默认谱窗锚点。需要指定同一束缚阈值的多个目标时，在 `bound_modes.state_labels` 填完整态名，连通补空间仍参与阱哈密顿量。
2. 按实验填 `dynamic.waves_single`、衰变和时序。只用于末时刻重捕获的阱光保留在 `recapture.trap`。用 `preview_run` 检查传播阶和跃迁，用 `estimate_run` 查看规模，再用 `submit_job` 提交。CUDA 求解用 `solve["dynamic.external"].gpu = true`。需要相空间对照时，将 `bound_modes` 换成 `phase_space: {"criterion": "sharp", "population_coverage": 0.999}`。
3. `read_job(run_id)` 完成后从 `result.recapture_probability` 读末时刻概率，`recapture_stderr` 是轨迹采样标准误。相空间的内态截断界见 `recapture_omitted_population`。直接谱投影用 `recapture_projection` 的区间半宽 `absolute_error` 和 `tolerance_met` 判定求解精度。若 `tolerance_met = false`，按 `[lower, upper]` 报告当前离散模型的投影结果和实际半宽。
4. 排查精度时查回执的 `bound_readout`。每块的 `workspace_bytes` 是常规读出工作区，`refinement.full_workspace_bytes` 是全通道精化的单轨迹估算。`workspace_limited_rows` 统计因工作区不足而保留小算符区间的轨迹。`traj_batch` 调的是传播批量，精化按实际工作区自行分批。达到 Lanczos 步数上限时也可能保留较宽区间。
5. 用 `read_spec(run_id, split=true)` 复现输入。`submit_group` 可复用同一份 `system`、`solve`，逐点修改 `dynamic.time_ns` 和所需波形，取 `metric.path = "recapture_probability"`。检查每点的误差区间以及盒长、网格、步长、基组和轨迹采样的收敛，再比较 RR。

### Grid2

按波形名引用制备或读出阱时，使用该波形的空间电场和峰值振幅。若只用一束阱光定义开关两侧的边界条件，可用方波把它设在演化时窗之外。相空间读出也可用 `recapture.trap` 单独指定阱光参数。演化时窗中的实际阱光包络会按原样传播。

```json
{
  "prepare": {
    "field": "shallow tweezer",
    "temperature_K": 0.0000037
  },
  "recapture": {
    "field": "deep tweezer",
    "state_labels": ["5S_{1/2} F=2.0, m_F=+2.0"]
  }
}
```

把以上两项放在 `dynamic.external`。模式能量由单载频阱光的完整离散 Floquet–动能算符求出，采用目标的渐近阈值识别束缚模。同一 Floquet 连通块内指定多个目标态时，使用这些目标中的最低渐近阈值统一求解，各连通块分别处理。给定制备温度后，只在制备阱的束缚谱上按 Gibbs 权重抽样。取 `temperature_K = 0` 可抽样最低能量子空间。

重捕获取演化末时刻在深阱束缚子空间的投影权重，已经流失的轨迹贡献为零。MCP 摘要的 `recapture_probability` 和 `recapture_stderr` 分别给出轨迹均值和采样标准误。一条轨迹时标准误为空。结果包括两套光谱，能量以首个指定态的无阱渐近阈值为参考。两种谱都支持 `amplitude` 指定相对峰值的电场振幅，以及 `max_modes` 和 `edge_tolerance` 控制求解范围和空间局域性收敛。省略 `state_labels` 时用单一的初始内态。

束缚谱读出当前适用于可分离的单光束阱通道和突然开阱。近阈值模式在盒边权重过大时会报告该模式与能量。存在近共振开放通道时，需要用实际保持和荧光探测时序定义有限时间读出。自动辐射覆盖选定原子基组与 ARC 束缚态库，连续态电离需另行建模。制备温度给定时，模型从已热化的制备时刻开始。

### 有限时间探测

当实验读出可以表示为在给定时刻测量指定区域和内态的布居，把开阱、保持和检测前的场按实际时序配进 `dynamic.waves_single`。令时间网格覆盖探测时刻，再设置 `dynamic.external.detector`。三个区间依次对应实验室系的 `x`、`y`、`z`，单位为微米。每个区间左闭右开，`null` 代表该轴整个计算盒。省略 `state_labels` 时接收所有内态。

```json
{
  "region_um": [[-1, 1], [-1, 1], null],
  "state_labels": ["5S_{1/2} F=2.0, m_F=+2.0"]
}
```

引擎对每个采样时刻的完整相干物理波函数求区域占据概率，流失轨迹贡献为零。输出 `detector.probability` 和 `detector.stderr`，可与静态束缚谱读出一起请求，也可以单独请求。区域占据对应输入指定的投影测量。验证跨盒长、网格间距、时间步和 Sambe 阶的收敛，特别留意到达周期边界的波包。

### 标定读出

在 `dynamic.external.calibrated_readout` 中指定要观测的物理事件和两种条件下的判亮率。`source` 可选 `recapture`（束缚投影）或 `detector`（指定空间区域和内态的占据）。使用三维 `grid` 时还需配置对应的 `dynamic.external.recapture` 或 `dynamic.external.detector`。使用 `thermal_rr` 时可直接选 `recapture`。

```json
{
  "calibrated_readout": {
    "source": "recapture",
    "bright_if_event": 0.98,
    "bright_if_no_event": 0.01
  }
}
```

若物理事件的概率为 \(p\)，标定的条件判亮率分别为 \(a\) 和 \(b\)，则判亮概率为 \(ap+b(1-p)\)。`bright_if_event` 必填。`bright_if_no_event` 默认 0，对应把重捕概率乘以探测存活因子的常用模型。标定值由用户给定。读出只在已有概率上做一次变换。

结果保留 `calibrated_readout.event_probability`、`bright_probability` 和 `bright_stderr`。标准误按 \(|a-b|\) 缩放源事件的采样标准误，标定系数视为固定值。三维束缚投影给出末时刻结果，区域探测和 `thermal_rr` 给出逐时刻结果。运行摘要只取三维结果的末时刻，并保留完整的 `thermal_rr` 扫描。历史 `thermal_rr.detection_survival` 仍用于其原有输出，新读出始终使用缩放前的束缚概率。

同一三维运行可分别输出标定判亮率与下节的显式荧光概率，便于使用者选择或对照。

### 荧光光子计数

`dynamic.external.fluorescence` 为单原子三维 `grid` 提供有限时间窗内的荧光计数读出。激发、冷却或再泵浦等光场由 `dynamic.waves_single` 定义，辐射分支由现有 `dynamic.decay_index` 选择。使用自动电偶极分支时设为 `0`。以下以一条 Rb-87 谱线说明配置，态名须与当前基组的完整标签一致。

```json
{
  "fluorescence": {
    "window_ns": [100, 500],
    "efficiency": 0.35,
    "cone": {"axis": [0, 0, 1], "half_angle_deg": 30},
    "transitions": [["5P_{3/2} F=3.0, m_F=+3.0", "5S_{1/2} F=2.0, m_F=+2.0"]],
    "count_threshold": 2
  }
}
```

- `window_ns` 为演化时窗内的 `[开始, 结束]`。辐射跳跃按积分步末时刻计入 `(开始, 结束]`。可将窗口两端纳入输出时刻，并减小 `dt_ns` 检查计数收敛。每个积分步最多一次跳跃。
- `efficiency` 为 `[0,1]` 内的单光子探测概率。省略 `cone` 时应给出已经含收集损失的总效率。给出 `cone` 时，引擎按偶极辐射方向与实验室系收集锥判定是否收集，`efficiency` 表示锥内光子的探测概率。每个光子的探测视作独立事件。
- `transitions` 可选，每条按 `[上态, 下态]` 指定。省略时接收所有解析到基组内的自发辐射线。热浴受激发射和吸收、同态跳跃均不计入。`count_threshold` 是判亮所需的最少探测光子数，默认 `1`。

返回 `fluorescence.bright_probability`、`mean_counts` 和 `count_variance`。EL 在每条已有的辐射轨迹上解析计算探测计数概率。`bright_stderr` 和 `mean_counts_stderr` 衡量有限轨迹数带来的 Monte Carlo 采样误差，单条轨迹时为空。计数方差同时反映轨迹差异和光子探测的随机性。

离开原子基组的轨迹会保留已经计入的荧光。`unresolved_loss_probability` 给出截至窗口结束时离开基组的轨迹比例。`bright_upper_from_unresolved_loss` 将这些轨迹一律视为最终能判亮，用来界定这部分未解析辐射可能带来的影响。该上界只针对离开基组造成的缺失计数。当前探测模型假定背景与暗计数为零，读出为独立的单光子计数。荧光读出可和区域占据、静态束缚投影一同请求。

## 跑完怎么看（Web 卡片的「外态」页）

外态与内态是**两套图**，共用一个时间游标：

| 图 | 看什么 |
|---|---|
| `x–z` / `y–z` / `x–y` 切片 | 波包形状与横向约束。三个是**投影**（沿第三维求和），卡片上写明不是单层 |
| `z–t` 密度瀑布 | 位置漂移。反冲在位置空间很慢（420 nm：$v_{rec}\approx1.09$ cm/s ⇒ 60 ns 只走 5×10⁻⁴ µm），看不出移动**不是** bug |
| `k_z–t` 瀑布 | **反冲阶梯**：π 脉冲把布居从 k≈0 搬到 +14.95 /µm（=ħk_420）就在这里 |
| `k⊥–t` 瀑布 | 横向展宽，是自发辐射偶极图样的证据 |
| 二阶矩曲线 | ⟨z²⟩、⟨x²⟩、Var(k_z)、Var(k_x)、Var(k_y) |

读数提醒：`k_z` 的边缘分布是**归一化分布**（和为 1），行序按 k 单调（已 `fftshift`）。
纯亏量看 `loss`；`decay_index=0` 时 6P 的 118 ns 寿命会在几十 ns 内把布居弹回基态并随机化反冲方向，
要干净的 π 转移先把 `dynamic.decay_index` 设 1。

## 性能设置

Grid2 的传播使用 PyTorch，`grid` 与 `grid2` 进入同一实现。`dynamic.external.device` 可指定 `cpu`、`cuda` 或指定编号的 CUDA 设备。未指定设备时按 `gpu` 和本机 CUDA 可用性选择。默认使用复双精度，Grid2 的 `single_precision = true` 切到复单精度。

Grid2 的 `traj_batch` 控制每批轨迹的大小，`cache_mb` 限制局域传播矩阵的缓存。`subspace = "exact"` 可按可达通道降低传播维数。估算显存时同时考虑网格点数、实际通道、批量和临时工作区，束缚谱读出另有求解工作区。 [Grid2 源码与自检](../src/core/grid2/README.md)

TN 的设备、精度与截断见上面的配置表。暗段调度、固定空间轮廓和张量布局的计算量见 [TN 通用传播原理](TN通用传播原理与优化工作流.md)。

### 束缚读出

原生三维 `prepare` 和 `recapture` 使用包含所有连通内态与光子通道的束缚谱。同一连通块里的指定目标态和简并阈值先进入主块。求解器依据动能范围、阈值和耦合估计补空间的谱，从需要联立的通道自动扩张主块。主块以外的通道通过移位逆计入完整哈密顿量。对于低阈值补空间，高、低部分的谱分别估计并保留两者之间的耦合。低阈值谱可能进入整个目标能窗时，引擎报告隔离问题。对于明确存在的开放通道，有限时间存活或荧光读出可直接定义所需观测量。

在补空间内部无场耦合时，主块的线性求解留在正弦基中，直接应用对角预条件器，减少求解期间反复变换。如果本征对残差超限，自动用位置空间求解复核。补空间存在内部耦合时沿用位置空间求解。

设置 `dynamic.external.subspace = "exact"` 时，束缚读出和传播共用严格可达图。每个阱光和目标态只编译、存储其连通分量。实验室系波函数按物理内态重构，制备时只展开采中的模式，重捕获只重构末态需要的分量。真实多步跃迁连接起来的通道都属于同一个严格块。

可以在 `prepare` 或 `recapture` 中单独启用 `"reduction": {"window_ns": 200, "tolerance": 0.0001}`。它先按局域电场强度求解能量依赖的 Schur 关系，保留补空间内的光耦合，再用一个空间包络求解候选模。验收时重构被消去的通道，应用含全部通道动能和光耦合的离散 Floquet 哈密顿量。每个归一化候选模的 `2π × 10⁻³ × window_ns × ||(H−E)ψ||` 是静态相位演化的一步缺陷上界。超出预算时尝试一次全连通扩张。对于无法认证隔离的补空间，全连通求解会报错。指定 `"fallback_exact": false` 时，候选模失败就立即报告原因。静态有限时间残差界只约束候选模的状态误差，束缚谱完整性还取决于阈值、盒大小和可返回模态数。

`error_report.bound_readout` 对每个制备或读出块报告所选态、全局与连通通道数、实际主块及其阈值、接受维数、约化扩张次数、逐模残差和盒边权重。指定约化预算时还提供残差积分。多目标主块使用完整哈密顿量求解。若负能量模态数已经超过 `max_modes`，原生显式谱读出会给出错误。约化模型可以在本征求解前用动能上界给出负能量模态数的下界。

原生 `dynamic.external.thermal_rr` 则使用轴对称单一静态 Floquet 缀饰支，并以 Lanczos 谱投影计算束缚权重。默认在 CPU 上计算。设置 `dynamic.external.gpu = true` 后，EL 按稀疏矩阵规模、探针数、Lanczos 阶数和显存选择 CPU 或 CUDA。也可用 `dynamic.external.thermal_rr.projector_backend` 显式指定 `cpu`、`cuda` 或 `auto`。CUDA 路径保留双精度和原有 Lanczos 阶数。接近能量阈值时，应结合返回的阶数和阈值扫描判断读出收敛。

### 直接束缚谱投影

三维 `grid` 可在 `dynamic.external` 中选择直接束缚谱投影。`field` 指向已定义的高斯阱光。可按上面的重捕获配置指定 `state_labels`，默认取单一初始内态。

```json
{
  "recapture": {
    "field": "deep tweezer",
    "projector": {"orders": [32, 64], "tolerance": 0.005}
  }
}
```

此路径复用 `thermal_rr` 的 Lanczos 谱求积内核。用三维束缚模路径的 Dirichlet 动能、目标通道渐近阈值和完整连通 Floquet 哈密顿量，通过移位逆计算末态束缚谱权重。实验室系末态按相干相位映射到光子通道，重复内态造成的归一化差异计入投影误差区间。

`recapture_probability` 给出仪器标定前的物理概率。`recapture_projection` 返回阶数对拍、估计区间和光子通道重构的误差界。`absolute_error` 是平均重捕概率到区间两端距离的较大值。超过 `tolerance` 时引擎报告错误。`0.005` 是 0.5 个百分点，轨迹采样的标准误由 `recapture_stderr` 单列。投影区间来自累积谱的 Lanczos 求积和实验室系重构界，按所选离散模型解释。实际精度还取决于线性求解、浮点运算、空间盒、网格和光子阶截断。

这条 CPU 路径只求投影权重。结果中的模态能量列表为空，逐模盒边权重与 `max_modes` 适用于显式束缚模路径。`prepare` 使用显式模式，可以与直接读出配合。`projector` 与 `reduction` 分别用于两种 `recapture` 求解方式。直接投影和显式模式使用相同的连通块与束缚阈值。当前要求目标谱窗可认证隔离。临近阈值、较大空间盒和很多轨迹都可能增加计算量。

#### 远失谐通道的解析约化

Grid2 的直接谱投影可以在 `dynamic.external` 中设置 `inverse_mode = "schur_far"`。`far_split` 以失谐相对于耦合和最大动能的比值筛选远通道。远通道的移位逆采用对角近似。用相同输入与缺省 `schur` 对照，并检查 `error_report.bound_readout` 的 `far_neglected_ratio`。`inverse_basis` 和 `inverse_backend` 分别选择逆算子的基底与运行后端。 [离散算子实现](../src/core/grid_bound.py)

历史上有一例 5S 布居接近 1 而 Grid2 投影接近 0 的配置，当前实现中的对应情况仍待复核。遇到类似表现时，可在同一读出阱、谱窗和盒下用显式束缚模对照。 [历史复现记录](EL束缚谱投影读出异常-记录.md)

### 严格可达块

设置 `dynamic.external.subspace = "exact"` 启用紧凑传播，`"off"` 为默认稠密路径。每步按该步实际开启的场，从当前轨迹已有的通道出发求耦合图连通块。关闭场后保留已有通道的复振幅。辐射跳跃后从落点重新扩张。该选项使用相同的原子基组、Sambe 阶、网格、时间步和跳跃规则。加速大小取决于轨迹实际访问的块，非零高斯尾部或遍及基组的弱耦合可能把许多通道连在一起。

`error_report.dim` 仍给出全局 Sambe 维数。`max_active_channels` 和 `max_block_dim` 分别给出紧凑传播的峰值通道数和最大局域块维数，`layout_builds` 统计轨迹安装或换用通道布局的次数。 [Grid2 回归验证](../src/core/grid2/README.md#自检)

采样时，布居、空间矩、动量谱和外态视图在传播设备上计算。布居使用双精度累加，减少单精度波函数在大网格上的求和误差。严格可达块路径只计算当前活跃的物理内态，再把布居补齐到原标签顺序。请求完整末态波函数时，结果包含全部物理内态；重捕获投影使用对应的活跃分量。关闭 `external_view` 会省去绘图数据，通用 `observables` 中的动量矩仍会计算。

## 配置与排查

- 观测点填在 `dynamic.time_ns`，传播分辨率用 `solve.DT_NS` 控制。检查短脉冲时分别收紧步长和加密观测时刻。
- 对多载频驱动增加 `solve.PER_FREQ_M` 核对收敛。含近简并里德堡通道的 STIRAP 算例曾因过低的光子阶偏离预期。裁剪可达列之后，仍需收敛原子基组与光子阶。
- 辐射到截断基组外的损失、空间边界的吸收量和实验定义的重捕获率分别读取。解释重捕获差异时，也核对读出阱、温度与轨迹抽样误差。
