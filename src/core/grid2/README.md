# Grid2 三维外态引擎

`dynamic.method = "grid"` 和 `"grid2"` 都经 RunSpec 调用本目录的 PyTorch 引擎。传播使用包含轨迹维、三个空间坐标和内态光子列的批张量。局域推进可在同一批轨迹间共享算子。 [三维外态配置](../../../docs/grid-external.md)

| 模块 | 责任 |
|---|---|
| [engine.py](engine.py) | 批轨迹调度、状态制备、传播和读出 |
| [kernel.py](kernel.py) | Torch 网格、动能与局域推进、批观测量 |
| [gaussian_mixture.py](gaussian_mixture.py) | 验证外部高斯分量表，生成带权初态 |
| [selfcheck.py](selfcheck.py) | 物理基准、输出采样独立性、截断与设备对照 |

场、网格和读出装配复用 `src/core/grid_*.py` 中的公共模块。冻结的 NumPy/CuPy 参考实现用于对照验证。 [参考实现说明](../../../archive/README.md)

## 高斯混合制备

指定 `dynamic.external.prepare.kind = "gaussian_mixture"` 和 `table_file`，由外部表提供分量。每一行包含 `x_um`、`y_um`、`z_um`、`sx_um`、`sy_um`、`sz_um`、`kx_per_um`、`ky_per_um`、`kz_per_um` 和 `weight`。宽度是位置密度的标准差，动量坐标单位是 rad/µm。权重非负且归一化。

每个分量在同一内态上生成纯高斯波包，系综用权重加和观测量。初态内态由 `state_labels` 或单一的 `dynamic.psi_single` 确定。`mirror_kz` 可将每行拆为 ±kz 等权分量。 [分量表实现](gaussian_mixture.py)

## 自检

从仓库根目录执行：

```powershell
python -m src.core.grid2.selfcheck --expm --npts --photon
python -m src.core.grid2.selfcheck --bound --ps --harmonic
python -m src.core.grid2.selfcheck --speed
```

`--speed` 单独测大网格性能。数值精度可用 `--devices` 对照 CPU 与 CUDA，`--gibbs` 检查带权制备的收敛与加权账目。 [自检实现](selfcheck.py)
