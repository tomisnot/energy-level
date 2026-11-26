# archive —— 历史归档（**不是生产代码**）

生产引擎是 **`src/core/grid2/`**（torch）。`dynamic.method="grid"` 现在也走它。

## 内容
| 文件 | 是什么 | 为什么在这 |
|---|---|---|
| `evolve_grid_legacy.py` | 旧的 numpy/cupy 单体三维外态引擎（FFT + Sambe 块 + 逐轨迹量子跳跃） | 2026-11-26 起被 `grid2` 取代。**只被 `checks/grid_external_selfcheck.py` 用作回归对照**，生产路径不导入它。 |

## 为什么保留
`grid_external_selfcheck.py` 的基线数字（`recapture 0.9999999875631733 / 0.38442141105240235`）
是由这个引擎产生的。保留它，是为了让那条基线继续可复现；不是因为它还该被用。

## 不要做的事
- 不要在 `src/` 里 import `archive`；
- 不要把新功能加到归档文件上（要改就改 `src/core/grid2/`）；
- `archive/` 已从源码指纹里排除（改归档不会触发"源码比进程新"的守卫）。
