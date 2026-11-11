# -*- coding: utf-8 -*-
"""GPU 显存计量与有界释放：长任务不把分配器缓存当成泄漏。

判据分两层：

1. **语义层**（无 CUDA 也能跑）：`gpu_memory` 的字段口径、`release_if_fragmented`
   的判决条件（空闲缓存不够时不许乱清）、`release_all` 的幂等。
2. **真机层**（有 CUDA 才跑）：连续跑两次 TDVP-CUDA，要求
   * `error_report.gpu_memory` 字段齐全且 **peak ≥ allocated**；
   * 两次运行之间 **allocated 不增长**（真泄漏会涨）；
   * `gpu_cache_releases` 是整数（说明释放钩子确实接在执行路径上）。

⚠ 明确不判的东西：`memory_allocated()` **不会**归零 —— cuBLAS/cuSOLVER 的
workspace 是 C++ 侧常驻的（实测 8.125 MB，与体系大小无关）。把它当泄漏会
永远红，所以这里只判"跨运行不增长"。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from checks.checklib import Checker
from src.core.manybody.gpu_memory import (gpu_memory, release_all,
                                          release_if_fragmented, reset_peak)

C = Checker('manybody_gpu_memory')


class _FakeCuda:
    """最小的 torch.cuda 门面：只实现被计量的四个函数。"""

    def __init__(self, allocated, reserved, peak_alloc=0, peak_res=0):
        self.a, self.r, self.pa, self.pr = allocated, reserved, peak_alloc, peak_res
        self.cleared = 0
        self.reset = 0

    def is_available(self):
        return True

    def memory_allocated(self, device=None):
        return self.a

    def memory_reserved(self, device=None):
        return self.r

    def max_memory_allocated(self, device=None):
        return self.pa

    def max_memory_reserved(self, device=None):
        return self.pr

    def empty_cache(self):
        self.cleared += 1
        self.r = self.a

    def reset_peak_memory_stats(self, device=None):
        self.reset += 1
        self.pa, self.pr = self.a, self.r


class _FakeTorch:
    def __init__(self, cuda):
        self.cuda = cuda


MB = 2 ** 20
#: 空闲缓存不够时不清理（否则每次调用都同步一次，白付开销）
tight = _FakeCuda(allocated=1000 * MB, reserved=1100 * MB)
C.check('空闲 100 MB < 阈值 256 MB ⇒ 不清理',
        release_if_fragmented(_FakeTorch(tight)) is False)
C.check('…且确实没动空的缓存', tight.cleared == 0)

#: 空闲缓存够多、且超过 reserved 的 25% 时才清理
loose = _FakeCuda(allocated=200 * MB, reserved=2000 * MB)
C.check('空闲 1.8 GB ⇒ 清理一次',
        release_if_fragmented(_FakeTorch(loose)) is True and loose.cleared == 1)

#: 字段口径：peak 不得小于当前值（否则读数自相矛盾）
cuda = _FakeCuda(allocated=300 * MB, reserved=500 * MB,
                 peak_alloc=400 * MB, peak_res=900 * MB)
info = gpu_memory(_FakeTorch(cuda))
C.group('gpu_memory 字段口径', [
    ('四个键齐全', set(info) == {'allocated_mb', 'reserved_mb',
                                 'peak_allocated_mb', 'peak_reserved_mb'}),
    ('peak ≥ 当前', info['peak_allocated_mb'] >= info['allocated_mb']
     and info['peak_reserved_mb'] >= info['reserved_mb']),
    ('单位是 MB', abs(info['allocated_mb'] - 300) < 1e-9),
])

C.check('reset_peak 调到底层并把峰值归到当前值',
        reset_peak(_FakeTorch(cuda)) is True
        and cuda.reset == 1 and cuda.pa == cuda.a)
C.check('release_all 清一次', release_all(_FakeTorch(loose)) is True and loose.cleared == 2)

# ---- 真机：跨运行不增长 -------------------------------------------------
try:
    import torch
except Exception:                                             # noqa: BLE001
    torch = None
if torch is None or not torch.cuda.is_available():
    print('[manybody_gpu_memory] SKIP 真机层：CUDA 不可用')
    sys.exit(0 if C.summary() else 1)

from src.core.manybody.tdvp_cuda import evolve_tdvp_cuda

n = 6
calib = dict(atoms=[dict(id=i, pos=[float(i), 0., 0.]) for i in range(n)],
             pairs=[dict(i=i, j=i + 1, J=0.4, V=0.0, A=0.0) for i in range(n - 1)],
             terms=['I2'])
Om = np.full(n, 0.8)
de = np.linspace(-2.0, 2.0, n)
t = np.linspace(0.0, 6.0, 7)


def one_run():
    out = evolve_tdvp_cuda(calib, psi0='g' * n, t_grid=t, Om=Om, delta=de,
                           chi_max=16, truncerr=1e-10, max_step_ns=0.5,
                           dtype='float32', svd_device='cuda',
                           want_observables=True, want_entropy=True)
    return out['error_report']


first = one_run()
second = one_run()
mem1, mem2 = first.get('gpu_memory'), second.get('gpu_memory')
C.group('真机：跨运行不累积', [
    ('error_report 带 gpu_memory', isinstance(mem1, dict) and isinstance(mem2, dict)),
    ('peak ≥ allocated（第一次）', mem1['peak_allocated_mb'] >= mem1['allocated_mb']),
    ('allocated 两次之间不增长（真泄漏会涨）',
     mem2['allocated_mb'] <= mem1['allocated_mb'] + 1.0),
    ('reserved 两次之间不增长（缓存碎片已归还）',
     mem2['reserved_mb'] <= mem1['reserved_mb'] + 16.0),
    ('gpu_cache_releases 是整数',
     isinstance(first.get('gpu_cache_releases'), int)
     and isinstance(second.get('gpu_cache_releases'), int)),
])

# ---- 取消/异常路径：引擎层 finally 必须兜底释放 -------------------------
from src.core.manybody.gpu_memory import release_all_if_cuda

n = 6
_calib = dict(atoms=[dict(id=i, pos=[float(i), 0., 0.]) for i in range(n)],
              pairs=[dict(i=i, j=i + 1, J=.4, V=0., A=0.) for i in range(n - 1)],
              terms=['I2'])
prog = [0.0, 1, "", ""]          # 一开跑就置取消位
try:
    evolve_tdvp_cuda(_calib, psi0='g' * n, t_grid=np.linspace(0, 40., 11),
                     Om=np.full(n, .8), delta=np.linspace(-1, 1, n), chi_max=32,
                     truncerr=1e-10, max_step_ns=.5, dtype='float32',
                     svd_device='cuda', want_observables=True,
                     want_entropy=True, progress_arr=prog)
    cancelled = False
except RuntimeError:
    cancelled = True
leaked = gpu_memory(torch)['reserved_mb']
released = release_all_if_cuda()
after = gpu_memory(torch)['reserved_mb']
C.group('取消路径可回收（引擎 finally 调的就是它）', [
    ('取消真的抛了 RuntimeError', cancelled),
    ('release_all_if_cuda 报告已释放', released is True),
    ('reserved 不升', after <= leaked + 0.5),
])

# 无 CUDA/无 torch 时必须是静默 no-op（先钉住语义，防止以后拿它抛错）
C.check('release_all_if_cuda 幂等（连调两次不抛）',
        release_all_if_cuda() is True and release_all_if_cuda() is True)

sys.exit(0 if C.summary() else 1)
