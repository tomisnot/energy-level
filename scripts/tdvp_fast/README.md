# 有限 TDVP 性能基准

[bench.py](bench.py) 使用仓库中的 kagome 夹具比较稠密 CPU、CUDA 和参考求解器。三者在同一时序与键维预算下对照耗时和布居。CUDA 配置见 [CUDA TDVP](../../docs/tdvp_cuda.md)。

```powershell
python scripts/tdvp_fast/bench.py --case n12 --chi 64 --device cpu --runs 3 --reference tenpy
python scripts/tdvp_fast/bench.py --case n24 --chi 64 --device gpu --dtype complex64 --runs 3
python run_checks.py --only manybody_tdvp_dense
```

[bench_exp_mpo.py](bench_exp_mpo.py) 对照一维幂律的精确有限 MPO 与指数和拟合 MPO，输出拟合误差、演化误差与耗时。此基准的构造器位于 [exp_mpo.py](exp_mpo.py)。它在指定距离范围内拟合，精度由链长、指数项数和实际观测量误差判断。

```powershell
python scripts/tdvp_fast/bench_exp_mpo.py --n 96 --k 8
```
