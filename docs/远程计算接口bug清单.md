# 远程计算接口 bug 清单（2026-11-18，实测证据）

> 目标（用户语）：**"除了提交时候那个参数之外，别的啥啥都一样"**。
> 下面每一条都是实测复现过的、打破这个目标的差异/bug，按严重度排序。
> 前两条是这次 S6 长跑失败的直接原因，必须修。

---

## Bug 1【P0，阻塞长跑】SSH 保活窗口 45 s < 单步耗时 ~50 s

**位置**：`remote_compute/device.py:49-57`，`SshDevice.ssh()`

```python
options = ["ssh", "-T", "-o", "StrictHostKeyChecking=yes",
           "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=15",
           "-o", "ServerAliveCountMax=3"]
```

**问题**：15 × 3 = **45 秒**没有数据回传，OpenSSH 就判定连接无响应。
而 tdvp-cuda χ≈800 时**单步实测 51 s**，SVD / checkpoint HDF5 写入时更久。
于是任何一步卡过 45 s 都可能触发 `Timeout, server 100.74.217.103 not responding`，
整个作业 fail——即使计算本身完全正常。

**实测**：`run-f000b8fb6d934be4` 正常跑了 1 小时到 frac=17.8%，
然后以 SSH 层超时失败（错误文本是 `Timeout, server ... not responding`，
**没有任何 Python/numerical 异常**）。远程 GPU 随后空闲，worker 进程随会话终止。

**修复**：把保活窗口调大到明显超过单步耗时，例如
`ServerAliveInterval=30, ServerAliveCountMax=10`（=300 s）；
更稳妥的做法是在 worker 计算循环里定期输出一个心跳帧（即使 progress 不变），
让 SSH 始终有数据流。后者对"checkpoint 写大文件"这类长时间无输出也有效。

**附带确认**：会话断开时 worker 确实做了"尽力落盘"——周期档
`S6_slm_finish__t4.741085ns.h5` 已生成。这个机制是对的。

---

## Bug 2【P0，比例预算必现】`cuda_memory_budget` 对无索引 device 报错

**位置**：`src/core/manybody/resources.py:28-46`

```python
target = torch.device(device)          # device="cuda" → index=None
...
previous = get_fraction(target) if get_fraction else 1.0
torch.cuda.set_per_process_memory_fraction(fraction, target)
```

**问题**：PyTorch 2.7 的 `get/set_per_process_memory_fraction` 要求 device
带索引（`cuda:0`），传 `torch.device("cuda")` 会抛
`ValueError: Expected a torch.device with a specified index or an integer, but got:cuda`。
而默认配置 `manybody.device` 就是 `"cuda"`——**任何用 `memory_budget_fraction` 的默认配置都必现**。

**实测**（本地离线可复现）：
```
cuda    FAIL  ValueError: Expected a torch.device ... got:cuda
cuda:0  OK    {'memory_budget_fraction':0.9, 'memory_budget_mb':5526.45, ...}
```

**修复**：第 34 行后补：
```python
if target.type == 'cuda' and target.index is None:
    target = torch.device('cuda', torch.cuda.current_device())
```
（或对所有需要传 device 的 torch.cuda API 统一做此规范化。）

**临时 workaround**（本次在用）：配置 `manybody.device="cuda:0"`。
注意这是配置层的权宜之计，默认 `cuda` 仍应能工作。

---

## Bug 3【P1，体验】`manybody.build` 远程不 resolve

**现象**：远程提交若只给 `manybody.build={source:"file",...}` 而不给 inline `manybody.calib`，
worker 报"多体需要 manybody.calib"，本机则正常（引擎层会 resolve build）。

**实测**：`run-...` 报 build_failed；必须先 `el_build_calib` 转 inline calib 才能提交。
**修复**：让 worker 的 `protocol.build_run` 与本地走同一层 build 解析
（README §5 已说"提交端会先用同一构造器解析"，但实际远程路径没做到）。
或至少在远程报出更明确的 hint（"请先 el_build_calib"）。

---

## Bug 4【P1，体验】checkpoint 跨设备不自动复制

**现象**：本机与远程 checkpoint 目录独立（本机 `.mecha-v2/checkpoints/`，
远程 `%LOCALAPPDATA%\ELCompute\checkpoints`），系统不搬文件。
换设备续跑报 `checkpoint_not_found`，要人工 SCP 218 MB。

**做得好的地方**：报错给出了目标设备的精确路径，便于定位。

**改进建议**：提交时若本机有同名 checkpoint 而目标设备没有，
给出可确认的提示（"是否复制？"），或由调用方显式传 `copy_checkpoint=true`。
不要求自动静默复制（HDF5 体积大、可信来源需确认），但当前完全靠人工也偏繁琐。

---

## Bug 5【P2，环境】EL 重启后 SSH 短时抖动

**现象**：`close/open EL` 后立刻提交，偶发 `ssh: connect to host ... timed out`；
手动连 3/3 成功，等 1–2 分钟再提交就正常。
**建议**：文档注明"重启 EL 后等 SSH 稳定再提交"；或在 client 里对首次连接加重试。

---

## 与修复无关的"差异"（属于设计，文档说清即可）

- 远程取消经 stdin 一字节，本地是 cancel event；远程有网络不确定性。
- 远程完成回执的 `summary` 里 error_report 诊断字段（charge_total/gpu_memory/...）
  透传不全，本机靠 `diag_ckpt.py` 补算。

---

## 复现命令

```powershell
cd D:\code-nosync\energy-level
# Bug 2 离线复现
python -c "from src.core.manybody.resources import cuda_memory_budget; \
  ctx=cuda_memory_budget('cuda',0.9); ctx.__enter__()"     # → ValueError
# Bug 1 证据：跑一次长作业，观察单步秒数 > ServerAliveInterval*ServerAliveCountMax
```
