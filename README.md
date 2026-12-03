# Energy Level

Energy Level（EL）是面向 Rb-87 里德堡原子实验的仿真软件。它可以从能级、偶极矩阵元和驱动场计算单原子与两体时序演化，也可以模拟三维质心运动、光反冲、重捕获和多原子阵列。

软件负责物理模型、数值计算、配置和运行记录；人和 AI 负责选择实验、探索参数和解释结果。GUI 与 AI 接口通过 mecha 接入写权与留痕机制。

> **新接手的 AI 或人请先读 [接手必读](docs/AI_HANDOFF.md)**：进程/端口铁律、配置与卡片、多体模型货币、MPS 四条硬规则、症状对照表与已验证基准值都在那里。

## 主要能力

| 研究问题 | 支持的计算与入口 |
|---|---|
| 哪些能级会被驱动 | 计算静磁场和静电场下的能级、偶极矩阵元、光移和跃迁谱。预览所选基组里的失谐、Rabi 频率和场极化。 [用户手册](docs/用户手册.md) |
| 脉冲怎样改变内态 | `mixed`、`sambe`、`hard` 支持按驱动时序演化单原子与两体。两体模型可指定原子间距和方向，从偶极耦合装配相互作用。 [引擎原理](docs/物理引擎原理-三引擎严格推导.md) |
| 光场怎样加热原子，关阱后能否重捕获 | `grid` / `grid2` 在三维 Torch 网格上传播波函数。`tn` 用张量网络描述质心运动与内态的关联，可在相空间或束缚模判据下做重捕获读出。 [三维外态配置](docs/grid-external.md) |
| 多体阵列的平衡态或动态如何 | 用点阵、周期键表或显式耦合定义模型，求基态、有限温、态密度、源态谱或含时演化。 [多体接口](docs/多体接口与维护约定.md) |
| 怎样试参数、对照并复现运行 | 通过 PyQt5 桌面界面配置和查看静态与动态结果，经 MCP 预览、估算并提交作业或扫描，通过运行卡片查看进度、结果和完整输入。 [MCP 操作指南](skills/energy-level/SKILL.md) |

### 三维单原子 TN

每条轨迹保留三维量子波函数以及内外态纠缠。传播支持任意方向的平面波和固定高斯束、可指定方向的匀重力、吸收边界、自发辐射及黑体跃迁。热制备与重捕获分别定义在时序的起点与读出时刻，重捕获阱光按读出配置单独装配。吸收和衰变出基组分别记录流失。 [制备、辐射与读出配置](docs/grid-external.md)

引擎根据算符结构选择张量布局。单坐标与内态联合时，其余两轴仍可各自推进。平面波用三个一维相因子，高斯复轮廓只编译一次并复用。关光后，事件时钟继续抽样剩余激发态的辐射尾巴，自由相位可以直接跨过多个时间格点。重捕获支持相空间判据与束缚模读出，直接束缚谱投影同时报告概率区间。 [TN 通用传播原理与优化工作流](docs/TN通用传播原理与优化工作流.md)

### 有限与无限多体

有限阵列可从显式站点和有向键、格点构造器或 ARC 标定结果装配。可指定固定电荷扇区和适用的阻塞约束，并测量局域占据、自旋、关联、任意阶 Pauli 串与纠缠。小系统可用 ED 或 Lanczos 对照，有限低纠缠系统可用 DMRG，含时演化可按几何与相互作用选择 TEBD 或 TDVP。CPU、GPU 与近似后端各有适用条件。 [多体接口与维护约定](docs/多体接口与维护约定.md) · [引擎能力边界](docs/引擎能力边界.md)

周期几何支持有限环面扭角谱与拓扑计算，以及无限圆柱或显式单胞的 iDMRG。参数路径可续用原生 checkpoint，便于做通量扫描、键维扫描与跨段计算。 [周期几何与续算](docs/多体周期几何与续算.md) · [多体论文复现示例](docs/多体论文复现-MCP.md)

## 安装

使用 Python 3.10 或更新版本。桌面模式需要可用的 Qt 图形环境。基础数值依赖和版本见 [requirements.txt](requirements.txt)。

```bash
git clone https://github.com/tomisnot/mecha.git
git clone https://github.com/tomisnot/energy-level.git
cd energy-level
python -m venv .venv
```

Windows PowerShell 用 `.venv/Scripts/Activate.ps1` 激活，Linux/macOS 用 `source .venv/bin/activate`。随后在项目根安装依赖。

```bash
python -m pip install -r requirements.txt
python -m pip install -e "../mecha[mcp]"
```

依赖清单引用 mecha 的 `v0.2.0` 发布点。最后一步接入同时检出的 mecha 源码，用于当前开发版本。按实际目录调整 `../mecha`。

GUI 与 AI 接口都依赖 mecha。静态能级依赖 ARC，可用 `python scripts/setup_arcdata.py` 查看数据准备步骤。TN 和 Grid2 的 CPU 运行也需要 PyTorch，CUDA 后端使用与系统和显卡匹配的构建。 [PyTorch 安装](https://pytorch.org/get-started/locally/)

## 启动

```bash
# 本地桌面界面
python app_entry.py --gui

# 本软件的 MCP 服务与只读监控
python app_entry.py --mcp

# 在同一个软件进程中提供 MCP 并打开 GUI
python app_entry.py --mcp --with-gui

# 整站：由 mecha 编排软件与 AI 宿主
python -m mecha --all --root .
```

## 从配置到结果

1. 描述物理系统。给定原子、场、波形时序、初态和读出，设置 `dynamic.time_ns` 作为观测时刻与结束时间。均匀采样可填 `{"end": 24000, "samples": 6}`，也可列出各个观测时刻。 [时间轴和 TN 配置](docs/grid-external.md#时间轴)
2. 选择求解设置。按需要选基组、求解器、网格、步长、光子阶和截断。MCP 的 `query_levels` 返回能级身份键，`preview_run` 展示实际装配的驱动或多体模型，`estimate_run` 估计规模与耗时。 [预览和估算](skills/energy-level/SKILL.md)
3. 运行并比较。短计算用 `run_sim`，长任务用 `submit_job` 后用 `read_job` 查看进度。扫等待时间、失谐或光强可用 `submit_group` 提交一组点，`read_group` 返回每点结果与 `run_id`。 [扫描与运行示例](skills/energy-level/SKILL.md)
4. 回看输入和误差。用 `read_spec(run_id, split=true)` 取回可重新提交的 `system` 和 `solve`，配合运行卡上的布居、读出、流失与性能指标对照。 [运行卡片说明](web/run_monitor/README.md)

### Python 示例

从仓库根目录运行下面的脚本，可在重力下推进一个自由高斯波包。脚本从实际 Rb-87 基组取初态身份键，通过 `RunSpec` 装配并执行 TN，返回四个观测时刻的存活率。

```python
from src.core import protocol, runspec
from src.core.atomic_levels import state_key

cache = protocol.make_cache("Rubidium87")
groups = [{"n": 5, "l": 0, "j": 0.5}]
ground = runspec.build_states(cache, groups)[0]
system = {
    "dynamic.psi_single": list(state_key(ground)),
    "dynamic.waves_single": [],
    "dynamic.decay_index": 1,
    "dynamic.time_ns": {"end": 1000, "samples": 4},
    "dynamic.external": {"sigma_um": 0.24, "gravity_m_s2": [0, 0, -9.80665]},
}
solve = {
    "groups.list": groups,
    "dynamic.method": "tn",
    "solve.N_XYZ": 32,
    "solve.DT_NS": 8,
    "dynamic.external": {"gpu": False, "box_um": [-2, 2]},
}
run = runspec.build_run(cache, system, solve=solve)
result = runspec.evolve_run(run, cache=cache)
print(result["t"], 1 - result["loss"])
```

完整的释放与重捕获入参、多体环面和扭角扫描见 [TN 重捕获运行示例](docs/grid-external.md#tn-重捕获运行示例) 与 [多体 MCP 示例](docs/多体论文复现-MCP.md)。

### AI 运行卡片

AI 服务启动时会尝试打开本机只读运行卡片；页面和 API 由 mecha cockpit 提供，端口保存在 `.monitor-port`。设置
`EL_OPEN_RUN_MONITOR=0` 可关闭自动打开。AI 的 `ElEngine.run`、GUI 的
`ElOps.prepare/execute` 与后台任务共用 RunRegistry；每次调用保留真实配置、进度、结果及失败原因，卡片视图通过 RunViewProvider 映射。
卡片根据结果展示能级布居、波形、阵列占据、自旋与关联、外态分布或扫描曲线。
组卡片汇总每点进度与成员结果，曲线保留真实物理坐标。 [运行卡片说明](web/run_monitor/README.md) · [mecha 运行模型架构](docs/架构整合-mecha运行模型-2026-11-15.md)

![运行卡片中的 STIRAP 扫描曲线与成员任务](docs/figs/group-folder-done.png)

单独查看小规模真实计算的效果可运行：

```bash
python scripts/preview_run_monitor.py
```

命令输出本机动态地址，依次计算六原子的基态、有限温、态密度与演化；产物放在
`.mecha-v2/visual-preview`，不混入正式运行记录。单独静态托管网页只显示等待连接，
不会伪造结果。多体核心的数据契约与后端能力边界见
[多体接口与维护约定](docs/多体接口与维护约定.md)。

独立 `--gui` 模式不启动网络端点。需要人机操作同一个运行实例时，使用 `--mcp --with-gui` 或统一启动器提供的手动面。

AI 服务与监控使用动态端口，通过项目根的发现文件供客户端读取。写权与进程存活独立：切换人/AI 写权不需要重启软件，也不需要删除运行记录。

整站 AI 界面需要 dsh 可执行命令和本仓的 `dsh/` 插件资产。插件通过本地 `file:` 引用共享面板；换目录布局时，请先将 `dsh/package.json` 的 `@mecha/dsh-panel` 指向所用 mecha 仓的 `mecha/host/dsh_adapter/assets/`，再在 `dsh/` 执行 `npm install` 和 `npm run bundle`。

## AI 与远程计算

双 Windows 设备可将 AI 提交的数值计算交给独立 worker。本机继续运行 dsh、mecha 和监控页面。部署步骤见 [Windows 远程计算](remote_compute/README.md)。

AI 经工具面读配置、查能级、预览模型、估计成本、发起演化和读取结果。工具参数、配置键与单位见 [操作指南](skills/energy-level/SKILL.md)。

- 配置写入经受控入口，留有操作理由与前后状态。
- `run_actions` 支持按步骤组合调用，使用 `spec_patch` 修改本次输入并通过 `pick` 选择结果字段。
- `submit_job` 返回 `run_id`。用同一标识调用 `read_job` 查看结果或用 `cancel_job` 请求取消，任务终态以运行查询为准。
- 固定参数网格可交给 `submit_group`。组结果汇总各点的进度、失败原因和目标量。独立 Python 扫描可使用 `src/sweep`。
- 物理索引与配置值应从查询取得，失败按结构化提示纠正。

mecha 提供连接与治理机制；原子模型、引擎适用条件、参数单位和物理判断属于本项目。

## 开发与验证

```bash
python run_checks.py                 # 主干 smoke（默认，~1 min）
python run_checks.py --cascade       # smoke 通过即停；失败展开 core
python run_checks.py --changed       # 按工作区改动选判据
python run_checks.py --core          # 核心契约与小尺寸物理结果
python run_checks.py --fast          # 提交前较宽场景
python run_checks.py --all           # 常规全量
python run_checks.py --only sambe    # 单项
```

默认只跑主干：一坏就必坏全局的契约与最小物理锚。`--cascade` 用“少量实验判断有没有问题，有问题再展开”；`--changed` 把改动路径映射到判据。`--all` 运行常规全量，`--slow` 加入慢物理基准，`--release` 单独进行发布扫描。可用 `--list` 查看范围，详见 [验证说明](checks/README.md)。

验证保护数值结果、引擎契约和实际接线。按改动范围选择测试，不要求每次开发执行慢基准，也不以文档措辞、历史文件名或额外红证作为开发门禁。

修改 dsh 接线时，在 `dsh/` 执行 `npm test`，检查 TypeScript 和浏览器构建。

## 代码与文档

```text
src/core/           物理模型、参数声明、数值引擎与统一运行分派
src/core/grid2/     单原子三维 Torch 网格引擎
src/core/tn/        单原子三维张量网络传播与读出
src/core/manybody/  有限与无限多体装配、求解与观测量
src/ui/             桌面界面
src/sweep/          独立扫描 runner
mecha_v2/           引擎适配、工具、GUI 桥与 MCP 服务
src/v2_bind.py      软件装配与服务接线
remote_compute/    计算设备登记、任务传输与远程执行
web/run_monitor/   只读运行卡片与观测量展示
dsh/                AI 宿主中的项目面板
skills/             AI 操作指南
checks/             结构、数值结果与集成验证
docs/               物理、使用与设计文档
```

物理层与框架分开；`mecha_v2/` 将本项目的能力接到 [mecha](https://github.com/tomisnot/mecha)。同一框架也用于 [ML Toolbox](https://github.com/tomisnot/ml-toolbox)、[PaperPilot](https://github.com/tomisnot/get-paper) 和 Tutor，各项目独立维护自己的领域内容。

- [用户手册](docs/用户手册.md)
- [开发者指南](docs/开发者指南.md)
- [引擎能力边界](docs/引擎能力边界.md)
- [单原子三维外态配置](docs/grid-external.md)
- [TN 通用传播原理与优化工作流](docs/TN通用传播原理与优化工作流.md)
- [多体接口与维护约定](docs/多体接口与维护约定.md)
- [多体周期几何、无限态续算与批量诊断](docs/多体周期几何与续算.md)
- [多体开发纲领](docs/多体开发纲领.md)
- [多体观测量与共享内核施工规划](docs/施工规划-多体观测量与共享内核.md)
- [有限 MPS 分析与资源契约](docs/有限MPS分析与资源契约.md)
- [扇区扫描与精确基线](docs/扇区扫描与精确基线.md)
- [代码总览](docs/代码总览.md)
- [远程计算接口现状与移交](docs/远程计算接口现状与移交.md)
- [远程计算接口 bug 清单](docs/远程计算接口bug清单.md)
- [文档索引](docs/README.md)
- [历史文档](docs/history/)

## 当前边界

数值方法的近似条件与成本各不相同，大基组和多原子体系需要先评估规模。后台运行由 mecha RunRegistry 记录；进程重启后的追踪与恢复应以 `run_id` 和持久运行事实为准。本地 GUI、真实协议与数值标杆分别验证，具体覆盖和环境依赖见验证说明。

GUI 处于维护态：主工作流是 AI/MCP；静态/动态页保持，多体页暂不大改。多体页旧键接线尚未迁移，多体/检视器/扫描栏的深测已归档，默认只保留静态/动态页与最小装配判据。

## 有限 MPS 静态计算与诊断

通用 DMRG 支持安全实数张量、原生基态接续、显式站点顺序、受预算约束的精确方差与块置换期望；Python API 还支持显式二阶置换扇区准备与投影权重、压缩泄漏报告。配置和能力边界见 [有限 MPS 分析与资源契约](docs/有限MPS分析与资源契约.md)。

## 许可

[MIT](LICENSE)。
