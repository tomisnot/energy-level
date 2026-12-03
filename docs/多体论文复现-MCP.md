# 从 MCP 运行多体复现

以下 JSON 是工具的完整参数。聚合端点的工具名带 `el_`，独立 EL 端点使用同名工具去掉 `el_`。预览用 `el_preview_run`，短计算用 `el_run_sim`。长计算用 `el_submit_job`，然后用 `el_read_job` 读取 `run_id` 的进度和 `result`。

## 28a 共面环面

以下请求可直接传给 `el_preview_run` 或 `el_submit_job`。`torus` 使用投影方格的整数坐标，两个向量根据补充图 S2 的 28a 子图读取。也可给 `nm:4`、`nn:7`、`periodic:[true,true]` 自动生成 28 个站点，奇数方向会剪切一格以保持棋盘奇偶性。

```json
{
  "system": {
    "dynamic.mode": 2,
    "manybody.want": "gs",
    "manybody.eq_backend": "ed",
    "manybody.charge_sector": 7,
    "manybody.n_eig": 4,
    "manybody.memory_budget_mb": 3400,
    "manybody.build": {
      "source": "lattice", "lattice": "checkerboard_coplanar",
      "a_um": 9, "h_over_a": 1.32,
      "torus": {"L1": [6,-2], "L2": [2,4]},
      "sublattices": {
        "A": {"g": [60,0,0.5,0.5], "r": [60,1,1.5,1.5], "delta_mhz": 0.49},
        "B": {"g": [60,0,0.5,-0.5], "r": [60,1,1.5,-0.5], "delta_mhz": -0.49}
      },
      "arc": {"B_gauss": 46, "n_window": 3, "r_cut_um": 27, "terms": ["I1","I2"], "azimuth_sign": -1}
    }
  }
}
```

预览返回 `n_atoms=28`、`dim=1184040`、`n_pairs`、`n_images`、`n_wrapped_images`、`terms`、`dropped`、`dropped_amp` 和有序周期向量。`arc.terms` 在标定阶段选择 `V` 和 `J`。`azimuth_sign:-1` 使用与本文示例的 `L1,L2` 顺序匹配的手性，旧 ARC 调用的默认值为 `+1`。`dropped_amp` 按通道给被舍弃项的最大幅度。有限周期 ARC 也可用明确的 `atoms` 与 `arc.periods_um`。`periods_um` 接收三维周期向量，或矩形长度 `[Lx,Ly]`。给 `r_cut_um` 时累加截止内的像。旧矩形输入省略 cutoff 时采用最小像。

对照论文表 S2 的系数时，可直接提交以下请求。每项 `step` 从 `from` 指向 `to`，单位为投影格点。EL 的 `J` 乘在 `b_from† b_to` 上，反向键自动取共轭。下面使用论文公布的舍入值及其 AB 键相位，`Δ_eff=ε_B−ε_A=−0.98 MHz`。交换值和 vdW 来自表 S2，ARC 示例由 EL 自行标定。 [论文与补充材料](https://arxiv.org/html/2611.35057v1)

```json
{
  "system": {
    "dynamic.mode": 2,
    "manybody.want": "gs",
    "manybody.eq_backend": "ed",
    "manybody.charge_sector": 7,
    "manybody.n_eig": 4,
    "manybody.memory_budget_mb": 3400,
    "manybody.build": {
      "source": "lattice", "lattice": "checkerboard_coplanar",
      "a_um": 9, "h_over_a": 1.32,
      "torus": {"L1": [6,-2], "L2": [2,4]},
      "sublattices": {"A": {"delta_mhz": 0.49}, "B": {"delta_mhz": -0.49}},
      "shells": [
        {"from":"A","to":"A","step":[1,-1],"J":-1.07,"V":-0.19},
        {"from":"A","to":"A","step":[1,1],"J":0.15,"V":-0.00055},
        {"from":"A","to":"A","step":[2,-2],"J":-0.13,"V":-0.00290},
        {"from":"B","to":"B","step":[1,-1],"J":1.27,"V":0.00111},
        {"from":"B","to":"B","step":[1,1],"J":-0.18,"V":-0.000273},
        {"from":"B","to":"B","step":[2,-2],"J":0.16,"V":0.000017},
        {"from":"A","to":"B","step":[1,0],"J":1.05,"V":-0.0233},
        {"from":"A","to":"B","step":[-1,0],"J":1.05,"V":-0.0233},
        {"from":"A","to":"B","step":[0,1],"J":[0,-1.05],"V":-0.0233},
        {"from":"A","to":"B","step":[0,-1],"J":[0,-1.05],"V":-0.0233},
        {"from":"A","to":"B","step":[2,-1],"J":[0.22360679775,0.111803398875],"V":-0.00109},
        {"from":"A","to":"B","step":[-2,1],"J":[0.22360679775,0.111803398875],"V":-0.00109},
        {"from":"A","to":"B","step":[-1,2],"J":[-0.111803398875,-0.22360679775],"V":-0.00109},
        {"from":"A","to":"B","step":[1,-2],"J":[-0.111803398875,-0.22360679775],"V":-0.00109}
      ]
    }
  }
}
```

零扭角 `result.evals` 按升序，`gap=E1−E0`，`gap2=E2−E1`，单位 MHz。`eq_backend=lanczos` 可用同一输入，`result.eigensolver` 显示此任务实际走稠密或迭代分解。对比 π 扭角时，在同一个 `system` 加入 `"manybody.twist":{"theta1_rad":3.141592653589793,"theta2_rad":0}`。

以这组表 S2 舍入值实测零扭角，得到 `gap=0.0100883 MHz`、`gap2=0.149388 MHz`。论文给出 `0.0067 MHz` 和 `0.289 MHz`，这组输入的多体低谱仍有差异。单激发的 11×11 网格给出 `C=1` 和 `F≈3.33`。

求 121 点和秩 2 Chern 时，在零扭角请求的 `system` 加 `"manybody.twist_grid":{"shape":[11,11],"rank":2}`。读取 `result.twist_grid` 的 `chern`、`min_gap2`、`min_link_singular_value` 和 `evals[i][j]`。若 `status` 为 `gap_closed` 或 `singular_links`，`chern` 为 `null`。谱流使用 `{"shape":[33,1],"rank":0}` 或 `{"shape":[1,33],"rank":0}`，每条方向从 0 采到小于 2π 的最后一个点。2π 的能谱等于起点。`n_eig=8` 可读前八级。

## 二维参数扫描

将下面的参数交给 `el_submit_group`。两站点环面在单激发扇区做 Bloch 等价的扭角扫描，`el_read_group` 按 `coords` 汇总每点的平坦度、Chern 数和 `run_id`。`manybody.delta_mhz` 是叠加到已有 onsite 的偏置，也接受标量或逐站点列表。这个输入给 Fig. 2 的双层体系做四点示例，增填两个 `values` 数组即可扩网格。

```json
{
  "system": {
    "dynamic.mode": 2, "manybody.want": "gs", "manybody.eq_backend": "ed",
    "manybody.charge_sector": 1, "manybody.twist_grid": {"shape":[24,24],"rank":1},
    "manybody.build": {
      "source":"lattice", "lattice":"checkerboard_bilayer", "a_um":9, "h_over_a":1.02,
      "torus":{"L1":[1,-1],"L2":[1,1]},
      "sublattices": {
        "A":{"g":[60,0,0.5,0.5],"r":[60,1,1.5,1.5]},
        "B":{"g":[60,0,0.5,-0.5],"r":[60,1,1.5,-0.5]}
      },
      "arc":{"B_gauss":46,"r_cut_um":27,"terms":["I2"],"azimuth_sign":-1}
    }
  },
  "axes": [
    {"key":"manybody.build","path":["h_over_a"],"name":"h_over_a","values":[1.00,1.02]},
    {"key":"manybody.delta_mhz","name":"detuning","values":[{"A":1.25,"B":-1.25},{"A":1.385,"B":-1.385}]}
  ],
  "metric": {"path":"twist_grid.bands.flatness","label":"F","unit":"1"}
}
```

也可以交 `points`，每项形如 `{"x":1.32,"spec_patch":{"manybody.build":{"h_over_a":1.32},"manybody.twist":{"theta1_rad":3.14},"manybody.delta_mhz":{"A":0.49,"B":-0.49}}}`。改变 build 会重新装配该点，单独改变 twist 或失谐会使用原数值标定。

## 双层 iDMRG

Fig. 3(f,g) 使用双层而且 `h/a=1.02`、`Δ_eff=−2.77 MHz`。下面用两宽度的低 χ 演示整个调用。将 `points` 改为 `L_y=5,6,7,8`，各点的 `axis_cells=2`、`charge_sector=L_y`，然后把 `chi_sweep` 提到 `[256,512,768,1024,1536,2048]`，可提交论文量级的外推。每胞有 `2 × L_y × axis_cells` 站点，切口 0 处于两个轴向单胞之间。 [论文 Fig. 3 与补充图 S3](https://arxiv.org/html/2611.35057v1)

```json
{
  "system": {
    "dynamic.mode": 2, "manybody.want": "gs", "manybody.eq_backend": "idmrg",
    "manybody.idmrg": {"cut":0,"solver_options":{"verify_energy":true}},
    "manybody.chi_sweep": [4,8,12], "manybody.max_sweeps": 12,
    "manybody.build": {
      "source":"lattice", "lattice":"checkerboard_bilayer", "a_um":9, "h_over_a":1.02,
      "sublattices": {
        "A":{"g":[60,0,0.5,0.5],"r":[60,1,1.5,1.5],"delta_mhz":1.385},
        "B":{"g":[60,0,0.5,-0.5],"r":[60,1,1.5,-0.5],"delta_mhz":-1.385}
      },
      "arc":{"B_gauss":46,"r_cut_um":27,"terms":["I1","I2"],"azimuth_sign":-1}
    }
  },
  "points": [
    {"x":2,"spec_patch":{"manybody.cylinder":{"L_y":2},"manybody.charge_sector":1}},
    {"x":3,"spec_patch":{"manybody.cylinder":{"L_y":3,"axis_cells":2},"manybody.charge_sector":3}}
  ]
}
```

`el_read_job` 返回 `result.chi_sweep[]`，每项含实际 χ、`S`、Schmidt 权重、`−ln p`、虚键电荷及收敛状态。`el_fit_entropy` 接收 `{"run_ids":["运行一的 run_id","运行二的 run_id"]}`，给出各宽度的 `S_inf`、两次拟合的残差、`gamma` 和 `gamma_over_ln2`。默认使用收敛点，每个宽度需要至少三个不同的实际 χ。探索阶段可加 `"require_converged":false`。

测密度平台时，用 `el_submit_job` 提交上例 `system`，选择一个 `manybody.cylinder`，用 `"manybody.chi_max":512` 替代 `manybody.chi_sweep`，并加 `"manybody.density_scan":{"mu_mhz":[-4,-3.5,-3,-2.5,-2]}`。引擎算每胞各候选荷的基态，比较 `E_cell−μN_cell`，返回每点密度、相邻竞争态的能差和各密度稳定的 μ 区间。可用 `charge_sectors` 指定候选荷，此时结果的 `complete_sector_set` 表明是否覆盖全部整数荷。

原生 iDMRG 的 `cell/terms` 也可直接从 MCP 传入，交换项的厄米共轭需一起列出。以下参数可给 `el_run_sim`。

```json
{
  "system": {
    "dynamic.mode":2, "manybody.want":"gs", "manybody.eq_backend":"idmrg",
    "manybody.charge_sector":1, "manybody.chi_max":8, "manybody.max_sweeps":6,
    "manybody.idmrg": {
      "cell":[{},{}],"cut":0,
      "terms":[
        {"kind":"pair","i":0,"j":1,"dx":0,"op_i":"P","op_j":"M","coeff":-1},
        {"kind":"pair","i":0,"j":1,"dx":0,"op_i":"M","op_j":"P","coeff":-1},
        {"kind":"pair","i":1,"j":0,"dx":1,"op_i":"P","op_j":"M","coeff":-0.3},
        {"kind":"pair","i":1,"j":0,"dx":1,"op_i":"M","op_j":"P","coeff":-0.3}
      ]
    }
  }
}
```

`manybody.calib` 和 `manybody.cylinder` 也可组合提交，用已有数值表替代 build。转换需要两个周期向量和 `bond_images`，以区分不同轴向偏移的键。`el_read_spec(expanded=true)` 返回转换后的 `cell` 和 `terms`，以及原数值标定和转换回执。

## PyTorch CUDA 局部求解

有限和无限 DMRG 都可把以下两个键加到已有的 `system`。将 `manybody.eq_backend` 设为 `dmrg` 或 `idmrg`。

```json
{"manybody.dmrg_diag_method":"cuda_lanczos","manybody.device":"cuda"}
```

双精度 CUDA 处理较大的局部本征问题。小矩阵、环境更新和 SVD 在 CPU。用 `el_read_job` 的 `result.performance` 核对实际 CUDA 更新数和耗时。已有 iDMRG 输入也可在 `manybody.idmrg.solver_options` 里设置 `diag_method`。 [本机对照](iDMRG长程MPO优化.md)

## 保存与重跑

`el_build_calib` 接受 `{"build":{…}}`，把数值标定写进当前配置。`build.source="file"` 时给 `file` 指定 calib 目录下的 JSON 文件，`build.source="arc"` 时给 `atoms` 和 `arc`。配置与历史会在同一数据目录中重启恢复。下列调用可读回任意已装配运行。

```json
{"run_id":"替换为运行回执中的 run_id","split":true,"expanded":true}
```

把 `el_read_spec` 回执的 `spec` 整体交给 `el_submit_job` 或 `el_run_sim` 即可重跑。`spec.system` 保存标定基值、build、扭角、失谐和本征值请求。`calibration` 保存这次装配后的站点与耦合，用于核账。已保存的 `spec` 会使用数值标定重跑。对已有两体或多体结果，`el_read_job` 同时返回运行状态和持久化的 `result`。
