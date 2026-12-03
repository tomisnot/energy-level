# EL 束缚谱投影读出异常（`recapture.projector`）—— 待解决记录

> 2026-11-24 的 Grid2 历史复现。当前实现中的对应情况待复核。现行配置见 [Grid2 直接谱投影](grid-external.md#直接束缚谱投影)。

## 一句话

`recapture.projector`（Lanczos 束缚谱投影，无自由参数的那个读出）在"原子几乎全部回到 5S 且停在阱心"时返回 **≈0**，物理上应 **≈1**。

## 复现（最小、快）

配置（几秒到 1 分钟级）：

- 基组：5S/5P/6S/6P/4D + 60S（96 态，**不含 59P/60P**，以便 `M=1`）
- 场：420 nm 高斯(1260,212) + 1013 nm 高斯(870,176.8) + 1013 nm DEX 方波 **[1400, 2400] ns** + 840 nm 深阱（方波置于时窗外，仅作读出场）
- `dynamic.time_ns=[0,2500]`、`dynamic.decay_index=0`、`solve.DT_NS=32`、`solve.PER_FREQ_M=1`、`subspace="exact"`、盒子 12³~48³ 均可复现
- `recapture = {field:"840nm capture", projector:{orders:[8/16/32], tolerance:0.02..0.2}}`

**DEX 提前到 1.4–2.4 µs** 是关键：这样 t=2.5 µs 时原子已回到 5S 且位移可忽略。

结果：

| orders | 末态 5S 总布居 | `recapture_probability` | 区间 `[lower,upper]` |
|---:|---:|---:|---|
| 8 | 0.997 | **9.3e-11** | [0, 1.2e-9] |
| 32 | **0.99996** | **2.6e-17** | [0, 1.0e-9] |
| 16（12³） | 0.99996 | **7.2e-18** | [0, 1.0e-9] |

`gram_error` 恒为 1.9e-5（远小于 1），即"多光子块相干重构"的误差界没问题。

## 已排除（逐条都有实测）

| 假设 | 判定 | 依据 |
|---|---|---|
| `orders` 太小 | **否** | 8 / 16 / 32 结果相同 |
| `threshold = 1/σ` 符号错 | **否** | `op=−(H−σ)⁻¹` 在 `E<0` 时满足 `op<1/σ`，逐项核算正确 |
| `gram_error` 过大 | **否** | 1.9e-5 |
| 探针（列/槽/相位）映射错 | **否** | `interior`/`gauge†`/`phase†`/`slots` 逐行核对 |
| 网格分辨率 | **否** | 12³ 与 20³ 同结果 |
| 盒子太小 | **否** | 0.36 / 0.9 / 2.16 µm 结果相同 |
| 目标态不在活跃分量（曾怀疑并加了报错） | **否**（不是本次成因） | 该缺陷已修成显式报错，本次仍为 0 |
| `krylov_applications: 0` 代表没调用 | **否** | 那是装配期快照，投影发生在传播末尾 |

## 仍未被证伪的一环（下一步就在这里）

多目标分组（MCP 那次把 8 个 `state_labels` 分成每组 4 个）能通过 `_bound_partition`，之后投影仍为 0。所以错在**通过 partition 之后**的某一步，二选一：

1. **喂给 Lanczos 的探针范数 ≈ 0**（探针构造问题）；
2. **tridiagonal 里没有任何节点落在阈值以下**（算符/阈值问题）。

### 为什么还没测出来

- MCP 调用拿不到引擎 stdout（调试打印看不到）；
- 本地单目标探针在 `_bound_partition` 处被拒：
  `grid 连通补空间的低阈值谱可能进入目标能窗（谱上界 −29.41 MHz，能窗下界 −40.14 MHz）`
  ——注意这条拒绝**与盒子无关**（0.36 µm 与 2.16 µm 几乎同值），是补空间低阈值谱与目标能窗的固有重叠；**单目标必被拒，多目标才通过**。

### 调试工具（已就位，可复用）

- `dynamic.external.recapture.projector.debug = true` → 在 `BoundSpectralProjector.estimate()` 里打印
  `cols / shared / probe_norm2 / dv / norm / weight / thr / P / bounds`；
- `estimate_projector(..., debug=True)` → 在 `spectral_projector` 里打印
  `order / threshold / energies 范围 / 阈值以下节点数 / 阈值以下质量`；
- 另有一组既有开关：`debug_blocks` / `debug_columns` / `debug_probe` / `debug_pop`（默认全关）。

**下一步只需**：本地跑一个**多目标**单元探针（复刻 4 目标分组以绕过 partition），打开上面两个 debug，读出那两组数即可定性。

## 结论与建议

- 这是**正确性**问题，不是性能问题。正确性未解决前不要做 GPU 迁移（只会更快地返回同一个 0）。
- 该读出是唯一"无自由参数"的判据（阱深/阱腰/束缚谱全部由 840 nm 场派生，并给出误差区间），比 `detector` 的区域判据更符合物理，值得修而不是弃用。
- 修好后的验收建议：同一配置下与**显式束缚模**路径（`recapture` + `max_modes`/`edge_tolerance`）对拍，文档明确两者"使用相同的连通块与束缚阈值"，故显式模就是参考答案。
