# 选运行设备

EL 的 `el_submit_job` 和 `el_run_sim` 支持每次提交指定 `device`。默认是 `local`。设备登记一次后，dsh 里可以直接说“这次在 slm 跑”，对应的参数是：

```json
{"device":"slm"}
```

任务状态、可视化和结果存档都由本机 EL 管理。SSH 连接由 EL 自动建立，远程 Python 随任务启动。

可以连续提交多个 `el_submit_job`。每个后台作业冻结自己的配置，并在一个独立计算进程中运行，本地和远程都可以重叠执行。每个作业分别用自己的 `run_id` 查询进度和请求取消。

CUDA TDVP、GPU TEBD、GPU Lanczos/KPM 使用 `manybody.memory_budget_fraction` 指定每个作业可用的显存比例。设置为 `0.4` 表示所选 CUDA 卡物理总显存的 40%，执行端读取 `manybody.device` 所选的 GPU 后再换算 MiB。回执的 `diagnostics` 给出比例、实际预算和设备总显存。并发作业的比例各自计入同一张卡的显存，设置上限不会为作业预留显存。CPU 工作区仍使用 `manybody.memory_budget_mb`，旧 CUDA 作业未设置比例时也继续接受 MiB。

有限多体提交优先使用 `manybody.calib`，其余情况由提交端通过与 `el_build_calib` 相同的构造器解析文件或 ARC。相对模型文件名从提交端的 `.mecha-v2/calib` 或 `EL_CALIB_DIR` 查找。装配后的数值模型进入任务快照，远端 JSON 的 `J/A` 与快照回放一样使用数字或 `[实部, 虚部]`。iDMRG 使用 `manybody.idmrg`，checkpoint 由执行设备读取。

完成回执的 `diagnostics` 在本地和远程都由求解器报告生成。它保留已有的标量和短诊断数据。比如 `device`（实际 CUDA 设备）、`charge_total`、`max_chi`、`gpu_memory` 和 `env_every`，只在求解器实际报告时出现。长历史和大数组仍在完整结果存档中。

## 第一次登记 SLM

在本地 EL 仓库根目录执行：

```powershell
python -m remote_compute setup slm atomicqpu@100.74.217.103
```

这条命令会调用 SLM 上已有的 `python`，上传当前工作区的 EL 计算源码，并生成本地 `remote_compute/devices.json`。远程源码放在该登录用户的 `%LOCALAPPDATA%\ELCompute\<源码版本>`。如果 SSH 登录后命令 `python` 指向其他环境，登记时加 `--python 'D:\你的环境\python.exe'`。登记成功后重启本地 mecha/EL，让 dsh 刷新工具选项。

后台 SSH 使用公钥登录。在本地可先用 `ssh -o BatchMode=yes atomicqpu@100.74.217.103 whoami` 验证。若普通 SSH 目前仍需要输密码，请让实验室管理员为该账号登记你的 SSH 公钥，再运行设备登记命令。已有私钥不是默认文件名时，可加 `--identity 'C:\路径\到\私钥'`，或者在本机已有的 SSH 配置里指定。

修改 EL 核心代码后，在本地执行以下命令同步新版本。正在运行的 EL 也需要重启，以便按新版本提交。

```powershell
python -m remote_compute sync slm
```

用 `python -m remote_compute sync slm --dry-run` 查看将同步的源码范围。MCP 的 `remote_probe` 可查看登记设备的 Python、PyTorch、GPU 和工作区状态。 [MCP 操作手册](../skills/energy-level/SKILL.md)

## 在 SLM 跑一份脚本

```powershell
python -m remote_compute script --device slm .\my_experiment.py
python -m remote_compute script --device slm .\my_experiment.py -- --size 24
```

命令把这份脚本送到 SLM，从已同步的 EL 源码目录运行。脚本可以直接导入 `src.core` 下的算法。日志和退出状态返回当前终端。脚本引用的数据、额外模块和输出文件使用 SLM 的文件系统，只有指定的脚本和登记时同步的 EL 计算源码会传过去。

## 用 checkpoint 续跑

本机和远程正式提交使用相同的含时演化参数。第一段设置 `manybody.checkpoint_out` 为相对文件名，例如 `experiment/part1.h5`。下一段将 `manybody.psi0_checkpoint` 设为这个文件名，按需把 `manybody.checkpoint_out` 改为 `experiment/part2.h5` 或清空。续跑依然需要匹配的求解器、原子数、MPS 顺序和电荷扇区。下一段的时长和驱动由本次参数决定。

本机 EL 默认在项目的 `.mecha-v2/checkpoints` 下读写，也可使用本机的 `EL_CHECKPOINT_DIR`。SLM 的正式任务和远程脚本默认共用该登录用户的 `%LOCALAPPDATA%\ELCompute\checkpoints`，同步源码不会移动这个目录。

完成回执的 `checkpoints` 包含设备、目录、读入的文件、写成的文件和仍保留的周期文件。远程的原生 MPS 保存在 HDF5，EL 回传数值结果和文件位置。已有 checkpoint 拒绝覆盖，周期保存沿用求解器的保留策略。

如果换设备，提交前可用 SCP 或脚本复制可信 HDF5 到目标设备的 checkpoint 目录，再按相对文件名续跑。缺失时，`checkpoint_not_found` 会给出目标设备和精确路径，方便按提示放置文件。系统不会自动复制或搜索其他设备。旧版脚本如果曾按默认目录写入，可在对应源码版本的 `.mecha-v2/checkpoints` 下找回并复制到新的固定目录。

正式提交的远程任务独立于 SSH 会话运行。连接超时或中途断线时，任务卡保留最后的进度，本地 EL 会逐步延长重试间隔（最多 30 秒），用原任务 ID 重连并取回进度和结果。不会重跑求解。SSH 身份验证或主机密钥错误会直接报告。

本地和远程都在求解器下一次检查取消信号时停止。断线期间发出的取消请求会在重连后送达；如果作业先算完，仍会收到已完成的结果。远程暂存数据位于 `%LOCALAPPDATA%\ELCompute\jobs`，后续提交会清理超过 7 天的已完成任务。自动重连要求本地 EL 进程仍运行；重启本地 EL 后不会恢复原任务卡。独立的 `remote_compute script` 命令仍使用当前 SSH 会话。远程主机或计算进程退出时，可用已保存的周期 checkpoint 提交下一段。
