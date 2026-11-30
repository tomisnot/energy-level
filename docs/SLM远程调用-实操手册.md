# SLM 远程调用 —— 实操手册（2026-11-28 实测）

> 目标：从本机 SSH 调用 SLM（15 GB A4000），跑任意 Python 脚本 / EL 作业。
> 下面都是当天真实执行过的命令与回显，不是从旧文档抄的。

---

## 1. 链路（事实）

| 项 | 值 |
|---|---|
| 网络 | **Tailscale mesh**。`100.64.0.0/10` 是 Tailscale 的地址段；SLM 的 `100.74.217.103` 不是普通公网 IP |
| SLM 节点 | `slm`，`atomicqpu@100.74.217.103`，主机名 `SLM`，用户 `slm\atomicqpu` |
| 本机 Tailscale | `laptop-q0cum687`，`100.72.217.97` |
| 私钥 | `C:\Users\LENOVO\.ssh\id_ed25519_el_slm`（`BatchMode=yes` 可用，无需口令） |
| 远程 Python | `D:\Anaconda\python.exe`（不在 PATH，必须绝对路径）→ 3.13.9，torch 2.13.0+cu130，CUDA True |
| GPU | NVIDIA RTX A4000，15352 MiB（探测时占用 421 MiB） |
| 远程 home | `C:\Users\DELL`（注意和登录名 `atomicqpu` 不同） |
| 设备登记 | `remote_compute/devices.json` |

**前提：Tailscale 必须在线。** 当天一开始 `ssh` 直接 `Connection timed out`，
排查发现 `tailscale status` 是 `offline` / `BackendState: NoState`（服务 Running 但守护进程没起来）。
期间执行了 `Restart-Service Tailscale -Force`（该命令本身报 `Cannot open service`），
随后 `tailscale status` 恢复为两节点在线，SSH 即通。因果未严格确认，
但**排查顺序：先 `tailscale status`，再 ping/TCP 22，最后看 SSH**。

---

## 2. 三种调用方式

### 2.1 原始 SSH（最快，查状态/跑命令）

```powershell
$id = "$env:USERPROFILE\.ssh\id_ed25519_el_slm"
ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 -o ServerAliveCountMax=10 `
    -i $id atomicqpu@100.74.217.103 "hostname & nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv"
```
回显：`SLM` / `NVIDIA RTX A4000, 15352 MiB, 421 MiB`。

**远程 shell 是 cmd**：多条命令用 `&` 连接；PowerShell 要用
`powershell.exe -NoProfile -NonInteractive -Command ...`（或 `-EncodedCommand`）。

直接 `python -c "import torch"` 会撞 OMP #15，必须加：
```
set KMP_DUPLICATE_LIB_OK=TRUE && D:\Anaconda\python.exe ...
```
回显：`PY 3.13.9 TORCH 2.13.0+cu130 CUDA True NVIDIA RTX A4000`。

### 2.2 scp + SSH 跑任意脚本（做新引擎/非 EL 代码用这条）

```powershell
scp -o BatchMode=yes -i $id D:\tmp\slm_hello.py atomicqpu@100.74.217.103:~/slm_hello.py
ssh -o BatchMode=yes -i $id atomicqpu@100.74.217.103 `
    "set KMP_DUPLICATE_LIB_OK=TRUE && D:\Anaconda\python.exe -u C:\Users\DELL\slm_hello.py"
```
实测回显：`HELLO_FROM SLM` / `TORCH 2.13.0+cu130 CUDA True NVIDIA RTX A4000`。
`~` 展开为 `C:\Users\DELL`。临时文件记得 `del /q` 清掉。

### 2.3 EL 正式路径（EL 库代码）

```powershell
cd D:\code-nosync\energy-level
D:/python310/python.exe -m remote_compute sync slm      # 源码按 code_version 上传
```
- 本地 code_version `0f51601430f1…`，同步集 127 文件 / 2.0 MB，无缺口；
  落到远程 `%LOCALAPPDATA%\ELCompute\<version>`（即 `C:\Users\DELL\AppData\Local\ELCompute\...`）。
- 提交作业用 `el_submit_job(device="slm")`（MCP 通道）；
  **顺序必须 `sync` → `close_software(EL)` → `open_software(EL)`**，反了会跑旧快照。
- worker 先 `import numpy` 再 `import torch`，所以正式路径**不会**撞 OMP #15。

---

## 3. 已知坑（当天确认）

1. **`el_remote_probe(device="slm")` 目前是坏的**：它直接 `import torch`，
   触发 OMP Error #15 → 退出码 255（MCP 侧显示 `reachable:true, error:"退出码 3"`）。
   **不是 SSH 或链路问题**；要查 SLM 状态就用 §2.1 的原生 SSH 命令。
2. **远程 stderr 有 CLIXML 噪声**（PowerShell 进度流），不要把 stderr 当 XML/JSON 解析。
3. **ssh 保活窗口**：`remote_compute/device.py` 用 `ServerAliveInterval=30 × CountMax=3 = 90 s`；
   旧文档说 45 s。长作业单步超过这个窗口仍可能超时，需心跳帧或调大。
4. **sshd 重启后短时抖动**：等 1–2 分钟再提交。
5. 远程有很多 Spyder/Jupyter 残留 python 进程（11 月 11 日创建），
   但不占 GPU；不是我们的 EL 作业。

---

## 4. 当天验证清单（全部 PASS）

- [x] `tailscale status` 两节点在线
- [x] SSH 公钥登录（BatchMode）
- [x] `hostname` / `whoami` / `nvidia-smi`
- [x] 远程 Python + torch + CUDA
- [x] `remote_compute sync slm`（dry-run + 实传）
- [x] `scp` 上传任意脚本并远程执行
- [x] 远程无遗留我们的 EL 作业
- [ ] `el_submit_job(device="slm")` 端到端（未跑；避免误用当前全局配置发大作业）
