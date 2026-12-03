---
name: energy-level
description: 通过 MCP 操作 Energy Level（mecha v2）的 Rb-87 仿真。用于配置能级、波形和外态制备，运行及复现单体、两体、多体作业，读取 TN 重捕获、布居和多体观测量。
---

# Energy Level · AI 调用手册

这份文档是 MCP 工具面的**唯一操作说明**。工具 schema 与 `query_params` 的运行时返回是最终权威；
本文给的是“怎么组合、参数长什么样、返回什么、什么时候会被拒”。不要凭 v1 记忆或猜键名调用。

## 0. 先建立心智模型

```
物理输入 system + 求解参数 solve
        │
        ├─ 单体/两体：原子、场、时序与观测放在 system；基组、方法和截断放在 solve
        └─ 多体：在 system 提供现有 manybody.* 配置，含 manybody.calib
        │
        ▼  estimate_run / preview_run（可选，不跑）
        run_sim（同步，回摘要）／ submit_job（异步，回 run_id）
        │
        ▼
摘要（top 态、布居、E0/gap…） + artifact（完整数组，pickle）+ 运行卡片
```

三条铁律：

1. **写只经 `set_config` / `set_drive` / `reset_config` / `build_calib`**；读用 `read_config` / `query_params` / `query_levels` / `read_waves` / `read_write_authority`。
2. **不要自己实现库里已有的能力**：多体装配、ED/MPS/DMRG/KPM/QMC、Pauli 串、源态谱、运行卡片都在库里；MCP 没暴露的走 GUI / Python API / artifact，见 §14。
3. **失败先读 `error.info.kind` / `hint` / `suggest`**，不要重试硬撞；写被拒先 `read_write_authority`。

## 1. 连接与写权

- 使用 `python -m mecha --all` 启动的 EL 提供 MCP。`app_entry.py --gui` 运行独立的本地界面。
- MCP 端点：`http://127.0.0.1:<.mcp-port>/mcp`（streamable HTTP，仅 localhost）。
- 端口每次重启会变；dsh 插件会现读 `.mcp-port` 自愈，自写客户端需重连/改配置。
- `read_write_authority()` 只读：返回当前谁能写。AI 侧写恒归因 `ai`，不能改模式、不能伪造 human。
- 写被拒（`wrong_side` / `locked`）时**读仍可用**；等人切回 AI，不要杀进程/重启软件。
- 改 `.py` 源码后必须由人重启 EL（Python 不热加载）；不要自己 `app_entry.py`。

## 2. 工具清单（21 个领域工具 + 1 个只读元工具）

| 工具 | 作用 | 参数 | 成功回执关键字段 |
|---|---|---|---|
| `query_params` | 可写键元数据 | — | `keys{key:{type,unit,lo,hi,enum,desc,default}}` |
| `query_levels` | 基组态与初态身份键 | `system?,solve?` | `n_states,states[{label,key,E_mhz,…}]` |
| `read_config` | 当前快照 | — | `config`（可能很大，含 calib） |
| `read_waves` | 驱动波摘要 | `atom="single"/"A"/"B",system?,solve?` | `waves[{name,freq_mhz,intensity_mwcm2,pol,space,offset_ns,envelope}]` |
| `set_config` | 写一个键 | `key,value,reason` | `applied,before,resolved,readback` |
| `reset_config` | 全部清回默认（含波形/calib） | `reason` | `cleared,n` |
| `build_calib` | 文件/ARC → `manybody.calib` | `build` 或 `file` 或 `atoms`+`arc`；`reason` | `calib_summary,build_receipt,build` |
| `set_drive` | 在当前配置上按场算符建波 | `src,tgt`、峰值 `rabi_mhz` 或 `intensity_mwcm2`、`pulse` 或 `duration_ns`，可指定 `pol,elliptical,space,edge_ns,offset_ns,detuning_mhz,mode,atom,name,reason` | `key,wave,n_waves,pulse_end_ns,t_max_note?` |
| `estimate_run` | 干跑成本 | `system?,solve?` | `est_sec` 及规模字段 |
| `preview_run` | 看所选基组里的场算符 | `system?,solve?` | `basis_enough,driven[{src,tgt,det_mhz,rabi_mhz,phase_rad}]`，多体返回模型摘要 |
| `run_sim` | 同步跑一次 | `system?,solve?,device?,cancel_after_sec?` | `ok,method,n_t,n_states,final_top_pop,summary,run_id,artifact_id?,warnings?` |
| `submit_job` | 后台任务 | `system?,solve?,device?,cancel_after_sec?` | `ok,accepted,run_id` |
| `read_job` | 查运行/长轮询 | `run_id?`、`wait_s?`（省略=立即返回） | `state`、`progress_percent`、`stage`、`eta_s`、`created_at_iso`、`worker_pid?`、`kill_hint?`；done 带 `result`，failed 带 `error` |
| `cancel_job` | 请求取消 | `run_id` | `status=cancel_requested`（协作式，终态以 `read_job` 为准） |
| `submit_group` | 后台参数扫描 | `points[{label,x,spec_patch?,solve?}]`、`system?,solve?,name?,axis?,metric?,plan?,group_id?,note?,max_wall_s?,device?` | `accepted,group_id,state=queued,counts,note` |
| `read_group` | 组清单与进度 | `group_id?`（省略=列最近的组） | `state,counts{done,failed,running,queued},points[{x,label,run_id,status,y,error}],running_point` |
| `cancel_group` | 请求取消整组 | `group_id` | `cancel_requested,running_point`，用 `read_group` 查终态 |
| `read_spec` | 读回完整输入 | `run_id,split?,expanded?` | `spec,sha256,bytes`，`split=true` 时 `spec` 为 `{system,solve}` |
| `fit_entropy` | 从多组圆柱 iDMRG 作业外推纠缠熵并拟合拓扑项 | `run_ids,require_converged?` | `gamma,gamma_over_ln2,cylinders` |
| `remote_probe` | 远程环境探针 | `device?`（`local` 或登记名） | `reachable,python,torch,cupy,cuda,gpu,deployed_versions,our_processes,sync_gaps` |
| `run_actions` | 多步编排 | `actions,system?,solve?,spec?,spec_patch?,pick?` | `steps[{index,op,ok,detail,output}],stopped_at` |
| `read_write_authority` | 只读自省 | — | 当前 mode/谁能写 |

没有 `list_tools`；工具表就是宿主注册表。不要再找 `set_groups`、`run_compute`、`get_state` 这类 v1 名字。

## 3. 单体最小可跑流程

运行和预检接受同一对 `system` 和 `solve`。给出 `system` 时使用这份物理输入，省略时使用当前配置。时间轴 `dynamic.time_ns` 放在 system，使用 `{end, samples}` 或从 0 开始的时刻数组。均匀采样省略 samples 时只取初末两点。求解设置沿用 `groups.list`、`dynamic.method`、`solve.*`，空间盒、设备批量等数值控制也可放入 `solve["dynamic.external"]`。温度、波包制备与读出放在 `system["dynamic.external"]`。执行设备 `device` 属于本次作业。

```jsonc
// 将初态身份键取自使用同一组输入的 query_levels()。
{
  "system": {"dynamic.time_ns": {"end": 500, "samples": 101}, "dynamic.psi_single": ["mJ",60,0,0.5,0.5,0.0],
             "dynamic.decay_index": 1},
  "solve": {"dynamic.method": "grid2",
            "groups.list": [{"n":60,"l":0,"j":0.5}],
            "solve.DT_NS": 2, "solve.N_XYZ": [16,16,32]}
}
```

交互配置也可以逐键写入，随后省略上述两项。

```jsonc
// 1) 能级组
set_config("groups.list", [{"n":60,"l":0,"j":0.5},{"n":60,"l":1,"j":1.5}])
// 2) 取身份键
query_levels()
// → states: [{"label":"60S 1/2 m_J=+0.5","key":["mJ",60,0,0.5,0.5,0.0],"E_mhz":…}, …]
// 3) 初态：原样回传 key
set_config("dynamic.psi_single", ["mJ",60,0,0.5,0.5,0.0])
// 4) 驱动（自动算频率/光强/时长）
set_drive(src=<60S key>, tgt=<60P key>, rabi_mhz=5.0, pulse="pi", pol="σ-")
// 5) 时间/方法
set_config("dynamic.mode", 0)
set_config("dynamic.method", "mixed")      // 可选 mixed / sambe / hard
set_config("dynamic.time_ns", {"end": 500, "samples": 501})
// 6) 预检与运行
preview_run(); estimate_run(); run_sim()
```

读结果：`final_top_pop` 是**演化窗口末端**的布居；`top_states_avg_pop` 是时间平均。
要“脉冲结束瞬间”的布居，把时间轴的结束时刻调到 `set_drive` 回执的 `pulse_end_ns` 附近。

补充：

- 逐子能级裁剪：`groups.list` 元素可带 `ms:[mJ,…]` 或 `Fs:[[F,m_F],…]`（互斥）；
  不写=全展开。裁完重新 `query_levels`。
- 耗散：`dynamic.decay_index` 0/1/2（自动/禁/自定义）；自定义写
  `dynamic.decays=[{"from":<key>,"to":<key>|null,"gamma_mhz":Γ}]`；两体只支持 `to=null`。

### 3.1 单原子 TN 重捕获

从 EL 仓库根目录读取 `docs/grid-external.md` 的「TN 重捕获运行示例」。用 `query_levels` 取得初态身份键，以同一份 `system`、`solve` 预检和提交。

- 在 `system["dynamic.external"]` 写初态温度、制备阱、重力和读出。独立读出阱放在 `recapture.trap`。`dynamic.waves_single` 只填实际参加传播的场。
- `solve` 指定 `dynamic.method = "tn"`、基组及数值设置。`solve.DT_NS` 控制积分步长，`system["dynamic.time_ns"]` 指定输出时刻和末时刻。
- 日常相空间读出选 `phase_space: {}`，需要末态的束缚谱权重时选 `bound_modes: {"probability_tolerance": 0.005}`。直接谱读出自动选择适用的约化算符和回退路径。
- 用 `submit_job` 提交长任务，再用 `read_job` 查结果。两种判据的终值都用 `recapture_probability`，扫时序可用该标量作为 `submit_group` 的 metric。若束缚谱的 `recapture_projection.tolerance_met` 为 false，报告概率区间和实际半宽。回执 `bound_readout` 中的 `refinement.workspace_limited_rows` 记录因单探针工作区不足而跳过全通道精化的轨迹。完整输入用 `read_spec(run_id, split=true)` 回放。

## 4. 两体

```jsonc
set_config("dynamic.mode", 1)
set_config("dynamic.psi_A", <A key>)
set_config("dynamic.psi_B", <B key>)
set_config("dynamic.pair.R_um", 6.0)
set_config("dynamic.pair.theta_deg", 90.0)
set_config("dynamic.pair.phi_deg", 0.0)
set_drive(src=…, tgt=…, rabi_mhz=1.0, pulse="pi2", atom="A")
set_drive(src=…, tgt=…, rabi_mhz=1.0, pulse="pi2", atom="B")
```

- 两体只读 `waves_A`/`waves_B`；`waves_single` 在 mode=1 被忽略。
- 两体 + `psi_pair` 时仍要给 `psi_A`/`psi_B`（占位也可）；`psi_pair` 的对称组合可能是暗态。
  形状：`["pair_sup", [[nA,lA,jA,mA,nB,lB,jB,mB,re,im], …]]`。
- 两体寿命/耗散只支持“落点=丢失”（`to=None`）。

## 5. 多体：`calib` 是唯一模型输入

```jsonc
"manybody.calib": {
  "atoms": [{"id":0,"pos":[0,0,0],"Omega_mhz":0,"Omega_phase_rad":0,
             "delta_mhz":0,"gamma_mhz":0},
            {"id":1,"pos":[6,0,0]}],
  "pairs": [{"i":0,"j":1,"V":0.0,"J":[0.7,0.2],"A":0.0}]
}
```

- 位置 µm、能量和耦合 MHz、时间 ns。`V` 为实数，`J/A` 在 JSON 中用数字或 `[实部,虚部]`，旧复数字符串也可读。
- **没有 `terms` 输入**：V≠0→I1、J≠0→I2、A≠0→I3；不用的通道写精确 `0.0`。
- RunSpec 接收行内 calib。正式提交和预览可从 `manybody.build` 解析文件或 ARC，行内 `calib` 优先。

```jsonc
// 文件（读 <EL>/.mecha-v2/calib/ 下的 JSON）
build_calib(build={"source":"file","file":"n36.json"})
// ARC（原子 g/r 四元组 + pos）
build_calib(build={"source":"arc",
  "atoms":[{"g":[60,0,0.5,0.5],"r":[60,1,1.5,1.5],"pos":[0,0,0]}],
  "arc":{"B_gauss":21.7,"n_window":3,"r_cut_um":7.0,"second_order":true,"guard_mhz":1.0,
         "terms":["I1","I2"]}})
```

`arc.terms` 缺省选择 I1/I2/I3。上例选择 V 和 J，有效 A 为零。

直接 `set_config("manybody.calib", {...})` 也能写，但大 calib 的 `before` 会全量回显；
换模型可用 `build_calib` 同时更新装配入参和结果。若已经有 `manybody.calib`，只改 `manybody.build` 不会替换它。

## 6. 多体时间演化

```jsonc
set_config("dynamic.mode", 2)
set_config("dynamic.time_ns", {"end": 1000, "samples": 501})
set_config("manybody.solver", "ed")        // auto/ed/tdvp/tdvp-dense/tebd/tdvp-mpo/tdvp-single/tdvp-adaptive/...
set_config("manybody.psi0", "rggrgg")      // 模式串 / 产物态索引 / ['sup',…] / {kind:"product",…}
set_config("manybody.want", "")            // 空 = 含时
set_config("manybody.max_step_ns", 0.1)    // MPS/PEPS/经典/轨迹的内部步长
run_sim()
```

常用可写键（完整清单以 `query_params` 为准）：

- `manybody.solver`：含时后端；`auto` 只在 ED/TDVP 间选。`tdvp-dense` 是纯 CPU 稠密两站点 TDVP（有限开链/分段驱动/厄米/乘积初态；支持 segments、Pauli 与原生 MPS `return_state`；拒绝 charge/corr），需显式选择；环境变量 `EL_TDVP_BLAS_THREADS` 可限制其 BLAS 线程。
- `manybody.psi0`：初态；`"ground"`、`{kind:"product"}`、`{kind:"mps"}`、`{kind:"ground_of",…}`、`{kind:"permutation_sector",…}`。
  还支持 `["sup", [[分量, 振幅], …]]`（乘积分量直和，**任意 N**，bond=项数）与
  `np.ndarray (2^N,)`（全空间态矢，**N≤16**）；`ed` 原生支持，`tebd/tdvp*/tdvp-dense/tdvp-cuda`
  走同一份编译；GPU MPS 与 PEPS 明确拒绝。返回 `error_report.psi0_conversion`（mode/截断）。
- `manybody.charge_sector`：固定激发数（ED/Lanczos/DMRG；非守恒输入会拒）。
  `tdvp-cuda` **尚不支持** fixed-charge（需要 block-sparse U(1) 核，未实现）；要固定荷长时演化
  只能用 CPU `tdvp`（TeNPy `conserve='Sz'`）或用 `chi_max` 硬扛全空间 MPS。
- `manybody.constraint`：`{kind:"none"/"blockade"/"pxp",mode:"full"/"project",threshold_mhz,edges}`；投影基当前主要给 ED。
- `manybody.distance_cutoff_um`：可选距离截断（µm，按显式 pos 欧氏距离，不做周期最小像）；只保留 R≤cutoff 的对，丢弃项进 `calib.dropped`/warnings，属近似，需自查 ξ/χ。
- `manybody.drive_segments`：两种形态。旧整表 `[{t0,Om:[N],delta:[N],phase:[N]}]`；
  **紧凑规格**（v5 D1，<1 KB，不再受 HTTP 413 限制）：
  `{kind:"exp",delta0_mhz,tau_ns,t0_ns,eta:[±1…N],t_max_ns}` 或
  `{kind:"linear",points:[[t_ns,delta0_mhz],…],eta:[…]}`。
  约定 `delta_i(t)=2*delta0(t)*eta_i`，Omega 取常量标量 `omega_mhz`/`phase_rad`。
  紧凑规格按解析函数**每步中点**求值，不会被控制点切步；当前只接 `ed`/`tdvp-dense`/`tdvp-cuda`。
  旧整表与紧凑规格都受门上限 1 MB（超限会被 `set_config` 当场拒并提示紧凑规格）。
- `manybody.eta`：逐原子 ±1 图案（长度=N）。给了就输出 `P_z=(1/N)Ση_i⟨σz_i⟩`；
  不给则从 `calib.atoms[].delta_mhz` 符号推，全零时**不输出** P_z。
- `manybody.drive_interp`：`left`（默认，左端点阶梯，逐位兼容）/ `midpoint`（段条目视为线性 ramp 控制点，取段中点值；仅 ED/CPU MPS/tdvp-dense，ramp 二阶）。紧凑规格是连续解析函数，interp 不改变值。
- `manybody.loops` / `manybody.link_pairs`：环路/有向边；闭环边自动并入 `link_pairs`。
- GPU `manybody.dtype` **缺省 float32**（complex64，4050 上约快 50–100×）；它是近似开关，
  长时窗/严格结果显式设 `float64`。平衡态 GPU 未显式设 dtype 时仍按 float64 起步。
  24 点长程 `swap-tebd` 仍是 O(pair×distance) SVD，不建议当扫描工具。
- `manybody.pauli_strings`：见 §9。
- `manybody.chi_max/truncerr/max_sweeps/mps_order/mps_dtype/mps_diagnostics/return_state/memory_budget_mb/dtype/device/krylov_dim`：MPS/资源选项。
- 支持的 CUDA 后端用 `manybody.memory_budget_fraction` 设置单作业显存比例。比例按实际 GPU 的总显存换算。例如 `0.4` 对应 40%，并发时记得给其他作业和驱动留余量。CPU 工作区继续用 `memory_budget_mb`。
  `truncerr` 在 float32 下低于 1e-6 会被自动提到 1e-6（complex64 噪声底约 1e-7）并写 warning；
  `svd_device` 缺省 **cuda**（同任务约快 4.6×），CPU 只在 complex128 大 χ 时可能更快。
- `manybody.probe_steps`：只跑前 N 个内部步，回 `error_report.probe`（真实 χ 序列与每步耗时）——
  长跑前先量成本；摘要带 `partial=true`。`manybody.checkpoint_every_ns`：周期落盘（配 `checkpoint_out`）。

## 7. 多体平衡态与谱

```jsonc
set_config("dynamic.mode", 2)
set_config("manybody.want", "gs")           // gs / thermal / dos / spectrum
set_config("manybody.eq_backend", "ed")     // ed/lanczos/gpu-lanczos/dmrg/idmrg/kpm/qmc/free-fermion
set_config("manybody.charge_sector", 4)     // 可选
run_sim()
```

- `want="thermal"` 配 `manybody.betas`（1/MHz）；`want="dos"` 由 KPM 生成 `energies/rho`
  （`manybody.kpm_num`/`kpm_nvec` 控精度）。
- `eq_backend="ed"` + `want="thermal"` 且 N≤12 时给 `n_atom (n_beta,N)` 与
  `corr (n_beta,N,N)`（连通占据 `⟨n_i n_j⟩−⟨n_i⟩⟨n_j⟩`）；N>12 仍给 E/C/F，
  但带 `corr_unavailable_reason`，不填零。局域线性响应用两次 δ± 热态有限差分，不在引擎里。
- `want="spectrum"`：`manybody.source` 可给 `{kind:"vector"|"psi0"|"diagonal"|"sparse"|"full_sparse"|"site_weights"}`；
  省略 source 时默认用 `manybody.psi0` 作 `|0⟩`（模式串/向量会物化；原生有限 MPS 在 N≤16 时显式物化，N>16 明确拒绝）。
  源态谱只支持 ED/Lanczos 类后端，DMRG/QMC/KPM 会拒。
- 平衡态结果：`E0`、`gap`、`n_atom`、`corr`、`evals`；热态另加 `E/C/F+betas`；
  DOS `energies/rho`；谱 `spectral/energies/source_norm`。
- 低激发态：`manybody.n_excited=n`（0–16）只在 `want="gs"` + `eq_backend="dmrg"` 下有效，
  返回 `evals`（含基态，升序）与 `gaps`（相对 E0，非负），`gap=gaps[0]`。逐级正交化在稠密低能谱
  上会漏态：`error_report.warnings` 会指名，`excited_converged` 为 False 的能级别当收敛值。
- χ 收敛对照：`manybody.chi_sweep=[128,256]`（需 `n_excited>0`）→ 结果 `chi_sweep` 列表 +
  `gaps_rel_diff`；相邻 χ 的 gaps 相对差 >10% 会写 warning。能隙的可信度不必再人肉两步跑。
- DMRG 扫描：`return_state=True` 取 `state.kind="mps"`，下一点作为
  `manybody.psi0={kind:"mps",...}` 传入；order/charge 由 state 携带，不要手改。
- iDMRG：`eq_backend="idmrg"` + `manybody.idmrg={cell,terms}`（不能同时给 `manybody.calib`）。
  通用 `cell+terms` 不是阵列枚举；`cell>=2`、一个平移方向、局部维数 2、`dx<=64`。
  结果用 `E_per_site/E_per_cell/S_per_bond/corr_length/chi/trunc_err`，没有有限体系 `E0`/`gap`。
  `manybody.pauli_strings` 也支持（cell 内任意阶；X/Y 自动展开成 P/M，固定 Sz 只留净 ΔN=0 项），
  可算手性 χ 等三体串；Rydberg 单胞用 `from_rydberg_cell` 转 terms，但 iDMRG 核心不绑定 Rydberg。
- `estimate_run` 和 `preview_run` 报告固定扇区与 blockade 的有效基维度。首次 ARC 标定前，预估返回 `model_state="pending"` 和原子数。

## 8. 系综驱动（Python API，不是 MCP 工具）

```python
from src.core.manybody import run_ensemble
r = run_ensemble(params, sampler, n_samples=100, seed=1234,
                 observables=('pops_atom', 'corr'),
                 conditional=lambda res: res['pops_atom'][-1, 0] > 0.5,
                 return_samples=False)
# r['unconditional'] / r['conditional'] -> {mean, stderr, n}
# r['n_valid'], r['rejected'], r['error_report']
```

- `sampler(rng) -> calib` 或 `(calib, overrides)`；可改初态做初始缺陷，原子数/ID/pair 会被校验。
- 内部复用 `protocol.build_run + evolve_run`，ED/MPS 走同一分派；不新写求解器。
- `stderr = std(ddof=1)/sqrt(n)`；n=1 为 NaN；无条件/后选两套，后选不得冒充无条件。
- 速度不是 calib 字段：shot 间初始位置偏移折进 `sampler` 的 `pos`；
  时变位置/Doppler 属新物理模型，不支持。
- 因为 sampler 是 callable，MCP 不暴露；MCP 批量扫描用 `run_actions` 的 `spec_patch`；
  CLI 薄包装 `scripts/run_ensemble.py` 可做位置抖动/初态翻转。

## 9. Pauli 字符串（通用高阶观测）

```jsonc
set_config("manybody.pauli_strings",
  [[[0,"x"],[1,"y"],[2,"z"]], {"label":"z0","terms":[[0,"z"]]}])
```

- 引擎只算 `⟨Π σ^a_i⟩`；手性、结构因子、连通减法由调用方组合，引擎不认“chirality”这种物理名。
- 支持：含时 `ed`、CPU MPS 四档、GPU MPS 两档、轨迹（系综平均）、经典自旋（因子化）；
  平衡态 `ed/lanczos/gpu-lanczos` 的 gs、`dmrg` 的 gs。PEPS/QMC/KPM/free-fermion/gpu-batch 拒绝并给替代。
- 结果：含时 `observables.pauli_strings (n_t,n_strings)` + `observables.pauli_string_labels`；
  平衡态顶层 `pauli_strings (n_strings,)` + `pauli_string_labels`。
- MCP `run_sim`/`read_job` 摘要按 `data_schema.summary` 策略给前 12 条终值
  （`pauli_strings`、`pauli_strings_total`、`pauli_strings_time_ns`）；完整数组仍在 artifact。
- MPS 用局域算符之积（σˣ=P+M、σʸ=iP−iM、σᶻ=SZ）；实哈密顿量本征态的奇数 σʸ 串期望恒 0（时间反演），
  要非零手性用复模型或非本征态。近简并基态上单态期望不唯一，先看 `gap`。

## 10. 扫描：`submit_group`（固定网格）与 `run_actions`（多步）

### 10.1 固定网格 → `submit_group`（异步，推荐）

```jsonc
submit_group({
  "name": "RR 曲线", "plan": "rr_curve",      // plan 可省：rr_curve / stirab 有默认 axis+metric
  "axis": {"name": "hold_us", "unit": "µs"},
  "points": [{"label":"hold=0","x":0,"spec_patch":{"dynamic.time_ns":{"end": 2300}}},
             {"label":"hold=2","x":2,"spec_patch":{"dynamic.time_ns":{"end": 4300}}}],
  "metric": {"path":"recapture_probability","label":"重捕获概率","unit":"1"},
  "max_wall_s": 3600
})
// → {accepted:true, group_id:"g-…", state:"queued", counts{queued:2}}
read_group(group_id)   // 轮询：counts/points/running_point
cancel_group(group_id) // 队列里的点全部取消，且**不再自动推进**
```

要点：

- **立即返回 `group_id`**，计算在后台顺序进行；不要用同步 run_sim 跑一整组（会超时且超时后没有 id 可取消）。
- 每点的 `spec_patch` 覆盖公共输入，可用 `solve` 单独变更该点的截断。单点失败保留原因，其余点继续。
- `rr_curve` 默认取 `recapture_probability` 的末值。缺少所选观测量时，点回执会写明原因。
- `max_wall_s` 是受时限扫描：到点走同一套取消（不硬杀），未开始的点标记 `cancelled`。
- 需要按中间结果补点时，组结束后用同一个 `group_id` 追加。
- Web 会把同一组的成员卡片折叠成一张组卡片（扫描曲线 + 成员表 + 失败原因）。

### 10.2 多步 / 自适应 → `run_actions`

```jsonc
run_actions({
  "actions": [
    {"op": "estimate"},
    {"op": "run", "args": {"spec_patch": {"dynamic.time_ns": {"end": 500}}}},
    {"op": "run", "args": {"spec_patch": {"dynamic.time_ns": {"end": 600}}}}
  ],
  "pick": ["final_top_pop", "method", "ok"]
})
```

- op：`estimate`/`run`/`summary`/`schema`，或只读查询 `read_config`/`query_params`/`preview_run`/`query_levels`/`read_waves`。
- `estimate_run`/`run_sim` 可当 op 别名。
- `system` 和 `solve` 可作为公共输入，也可在单步覆盖。`spec` 兼容原来的扁平配置，`spec_patch` 只改列出的键。
- **`run_actions` 不能 `set_config`**；批量改配置要多次 `set_config`，只有跑/估/读能进编排。
- 固定网格别用 `run_actions`：它同步、无 group_id、失败即停但不落组清单——用 `submit_group`（§10.1）。
- `pick` 是键路径列表（整键优先，再点分层）；缺失键进 `_missing`，不静默 null。
- 每步 `output` 自带；`stopped_at=-1` 全成。

## 11. 长任务、摘要与 artifact

```jsonc
submit_job()                    // 固定提交时快照
read_job(run_id, wait_s=300)    // 长轮询：阻塞到终态或超时；done 带 result + eta_s
cancel_job(run_id)              // 协作式：回 status=cancel_requested，终态以 read_job 为准
```

读进度时**看 `stage`，不要只看百分比**：

- `stage` 是阶段名，含传输字节数，例如 `回传结果 12.3 / 54.0 MB`、
  `装配 RunSpec / 建场`、`序列化结果`。
- 传输占大头时百分比会停在收尾段、进展体现在字节数上——把"引擎慢"和"传文件慢"分开看。
- `worker_pid` + `kill_hint`：协作式取消不生效时可按 pid 硬杀（只在确实卡死时用）。
- **`read_job(wait_s=…)` 的阻塞上限由 MCP 客户端决定**（实测约十分钟就返回）；
  长任务请**轮询**（每次 `wait_s` 给 60–120 s），不要指望一次等到终态。

**结果载荷**：`result_bytes` / `result_largest` 在摘要里；超过 1 MB 会写 warning 并列最大的三个字段。
大数组（`psi_phys` 等）默认不进结果；要原始数组走 artifact。

**可复现**：`read_spec(run_id, split=true)` 返回 `spec = {system, solve}`，可以直接交给 `submit_job`。省略 `split` 时返回扁平快照。

- `run_sim` 只回摘要，不搬大数组；摘要由 `data_schema.summary` 策略派生（标量/前几条终值），完整 `pops/t/observables` 在 artifact。
- 摘要回显 `mps_order`（不是恒等就按它读，别猜）；含时 `want_observables=True` 时还回
  `observables.E_xy/P_z/n_exc/S_ent`（≤64 点抽样 + `*_final` 终值）。
  `E_xy=⟨H_XY⟩` 只含交换项 I2、不含驱动；`P_z` 需要 `manybody.eta` 或 delta 符号。
- `want=thermal` 的摘要另外给 `corr_first_last`（首/末 β 的 n×n 矩阵）和 `n_atom` 的逐 β 行，不把二维关联拍平。
- **分段跑 / 验步长**（原生态交接，只接含时、只支持 tenpy 与 tdvp-dense）：
  `set_config("manybody.solver","tdvp")` → `set_config("manybody.checkpoint_out","seg_a.h5")`
  → `set_config("dynamic.time_ns", {"end": <段长>})` → `run_sim`；下一段用
  `set_config("manybody.psi0_checkpoint","seg_a.h5")`，清空 `checkpoint_out` 或改用新文件名，
  并指定下一段时长与驱动。优先选择上次执行的设备，从回执的 `checkpoints` 获取实际目录和相对文件名。
  本机目录默认是 `<cwd>/.mecha-v2/checkpoints/`（`EL_CHECKPOINT_DIR` 可改根），远程使用与源码版本独立的目录。
  遇 `checkpoint_not_found`，核对源设备，用脚本或 SCP 将可信 HDF5 放到报错给出的目标路径后再提交。
  **已存在拒绝覆盖**，order/charge 不符会报错（不重排）。"验收敛"= 同一段用两个步长各跑一遍、比较两个 checkpoint。
- `run_sim` 回执 `artifact_id`/`monitor_id`；artifact 在
  `http://127.0.0.1:<.monitor-port>/api/runs/<run_id>/artifact`（pickle 的 `(meta,res)`）。
- 运行卡片是只读投影，不能创建/重跑/删除运行；页面和 API 在 `.monitor-port`，由 mecha cockpit 承载，EL 不再单独启动 `.run-monitor-port`。
- 取消是协作式的：引擎在每个**两站点步**检查（N=42/χ=256 约秒级），取消时尽力落一次
  checkpoint；`read_job` 回 `cancel_requested`，终态与部分结果以回执为准，不要假设立即停。
  同步 `run_sim` 没有内部任务句柄，**从外部取消不了**——要可取消就用 `submit_job`。
- 编排组用 `cancel_group`：它同时取消**队列里还没开始的点**，并且失败/取消后不再推进。

## 12. 单位与身份键

- B=Gauss，E=V/cm，t=ns，微波频率=MHz，光频=Hz，Γ=MHz，光强=mW/cm²。
- 能级身份键来自 `query_levels` 的 `key`（含 kind/n/l/j/m/E），**不要用 label 或猜索引**。
- 两体初态分量按 `(n,l,j,m)` 解析；多体 calib 的 `g/r` 是四元组。
- 多体 H 的耦合是**圈频 MHz**（不是 rad）；论文的 rad/µs 要先 /2π。
- 基序：原子 0 在 MSB，`|g⟩=0, |r⟩=1`，`S^z=1/2−n`；本仓 `sp/sm` 与教科书 σ± 编号相反。

## 13. 错误与拒绝面（不要试错）

失败回执是 `isError=true`，正文：

```json
{"ok":false,"error":{"message":"…","info":{"kind":"…","hint":"…","suggest":"…"}}}
```

常见 `kind`：`unknown_key`（先 `query_params`）、`bad_enum`/`bad_value`/`bad_type`（看 schema）、
`readonly_key`（`engine.*` 不可写）、`missing_arguments`、`bad_drive`（身份键/偏振/强度时长）、
`build_failed`（配置组不成 RunSpec）、`unknown_job`、`gate_denied`/`wrong_side`（写权）。
`hint`/`suggest` 是给下一步的，不要原样重试。

明确的拒绝（属设计，不是缺陷）：

- 零波形且无耗散通道 → `check_run` 报「空演化」并进 warnings，**不硬拦**：引擎照跑、
  返回布居恒定的结果。看到「终态布居 = 初态」先查这一条（以及 mode 与 atom 是否对得上）。
- 多体 `V` 含虚部、`terms` 与数值不一致、`charge_sector` 非守恒 → 拒绝。
- PXP/blockade 投影给非 ED 后端 → 拒绝。
- PEPS 非矩形网格/长程键；DMRG projected Plan；GPU 固定荷；不匹配的原生 MPS → 拒绝。
- MPS 路径 `gamma≠0`；两体显式落点/纯退相 → 拒绝。

## 14. MCP 没暴露什么（别在 MCP 里造轮子）

| 想要 | 现状 | 正确做法 |
|---|---|---|
| 静态谱/AC-Stark 扫描 | 无专用 MCP 工具；`query_levels` 只给能级 | 用 GUI 静态页，或进程内 Python `src.core.protocol.static_*` |
| 参数扫描 | 有 `submit_group`（异步 + 组卡片） | 固定网格用它；按中间结果自适应再在沙箱里循环 |
| 并行提交 | 一组中每点依序执行 | 每点使用独立的后台作业和 `run_id` |
| 运行诊断 `get_diag` | 无独立工具 | 摘要已带 `diagnostics` 标量 + `warnings` + `result_bytes`；远程环境用 `remote_probe` |
| 复现一次运行 | `read_spec(run_id, split=true)` | 把回执的 `spec` 交给 `submit_job` |
| 任意 Python / `run_python` | 无 | 宿主 code-runtime，不是库工具 |
| 截图/undo/存档面 | 无 | GUI；journal 即存档；撤销=反向写新事件 |
| 具名 `set_groups`/`set_superposition` | 无 | `set_config("groups.list"/"dynamic.psi_*")` |
| 多体专用 `set_atoms` | 无 | `build_calib` 写 `manybody.calib` |

## 15. 当前支持面（选后端先看这里）

含时：`ed`（精确小维）、`mixed`（默认，光 Sambe+微波当场）、`sambe`（无 RWA）、`hard`（微波硬积分）、
CPU MPS（`tebd`/`tdvp`/`tdvp-single`/`tdvp-adaptive`/`tdvp-mpo`/`tdvp-dense`）、GPU MPS（`tebd-gpu`/`swap-tebd-gpu`）、
`tdvp-trajectories`、`classical-spin`、`peps-real-time`。

平衡态：`ed`、`lanczos`、`gpu-lanczos`、`gpu-batch`、`kpm`/`gpu-kpm`、`dmrg`、`qmc`、`free-fermion`。

- `auto`（含时）只选 ED/TDVP；不会静默降级到经典。
- 初态表达力：`ed` 原生支持 sup/态矢；CPU MPS 四档 + `tdvp-dense` + `tdvp-cuda` 同一份编译；
  GPU MPS / PEPS 明确拒绝（要 sup 请换 `tdvp-cuda` 或 `tdvp`）。
- `kpm/qmc/free-fermion` 没有多体态，不能给 Pauli；
- 轨迹/经典/PEPS 是近似语义，必须看 `observables.approximation`。
- 具体适用条件以 `preview_run`、`query_params`、`docs/引擎能力边界.md` 为准。

## 16. 深入文档

- 契约与全部多体键/结果字段：`docs/多体接口与维护约定.md`
- 单原子三维外态、TN 制备与重捕获示例：`docs/grid-external.md`
- 运行卡片/组卡片/视图映射：`docs/运行统一-数据结构调查与提案-2026-11-21.md`
- 踩坑与标准配置：`docs/EL标准配置与踩坑清单.md`、`docs/grid-标准配置与踩坑清单.md`
- 引擎适用边界与后端选择：`docs/引擎能力边界.md`
- 配置/运行/排障：`docs/用户手册.md`
- 代码地图与模块职责：`docs/代码总览.md`
- 有限 MPS 资源契约：`docs/有限MPS分析与资源契约.md`
- 性能/观测开销微基准：`python scripts/bench_mps.py --help`；输出同时给 `chi_actual`（全过程实际最大 χ）与 `chi`（cap），只报 cap 会误导。

## 17. 维护规则

- 工具签名/返回字段以 `mecha_v2/tools.py` 与运行时 schema 为准；本文与代码冲突时先改本文。
- 本文是权威；`.dsh/skills/energy-level/SKILL.md` 是镜像（同一文件），不要手改镜像。
- 新增/删除工具、配置键、后端时，同步更新本文的 §2/§5/§13/§15；`checks/skill_mcp_contract_selfcheck.py`
  机械校验工具名单与镜像，`run_checks.py` 默认 smoke 会跑它。
- 跑测试默认 `python run_checks.py`（smoke），共享层改动用 `--cascade`/`--changed`。
