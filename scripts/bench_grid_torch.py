# -*- coding: utf-8 -*-
"""16³ 同一段传播的 cupy / torch / numpy 基准，以及三量跨后端对拍。

用法：
    python scripts/bench_grid_torch.py                 # 基准表（eigh 次数 + 墙钟 + 分派命中）
    python scripts/bench_grid_torch.py --crosscheck    # pops / detector / recapture 三量对拍表
    python scripts/bench_grid_torch.py --n 16 --reps 3 # 改规模/重复次数

为什么 eigh 单独计时：`_local_propagator` 每一步把 H 按 (batch, dim, dim) 批量对角化，
dim 是内态×光子块维度、batch 是这一批格点数，所以 grid 的墙钟约九成在 eigh 上。
cupy 的批量 eigh（cuSOLVER syevj-batched）在大 batch 上比 torch 慢一个量级，
这就是本后端存在的实测理由。缓存被显式关掉（cache_mb=0），以保证每一步都真做一次 eigh。
"""
import argparse
import os
import sys
import time

import numpy as np

if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

from src.core.evolve_grid import evolve_grid                        # noqa: E402

CARRIER = 250.
COUPLING = np.array([[0., 60.], [60., 0.]])
STATES = [dict(E_mhz=0., label='g'), dict(E_mhz=CARRIER, label='e')]
DETECTOR = dict(region_um=[[-.3, .3], None, [-.2, .4]], state_labels=['e'])
# 时间包络逐样本变化 ⇒ 每一步的 envs 不同 ⇒ 传播子不能缓存，每一步都真做 eigh。
ENVELOPE = lambda t: np.exp(-0.5 * ((np.asarray(t, float) - 0.5) / 0.3) ** 2)
DRIVEN_FIELD = dict(label='drive', omega_L_mhz=CARRIER, A=np.abs(COUPLING),
                    A_plus=COUPLING, waveform=ENVELOPE,
                    space=dict(kind='gaussian', w0_um=.5, direction=[0, 0, 1]))
TRAP = dict(label='trap', omega_L_mhz=380., A=np.array([[0., 490.], [490., 0.]]),
            waveform=lambda t: t * 0.,
            space=dict(kind='gaussian', w0_um=.20, direction=[0, 0, 1]))
TRAP_STATES = [dict(E_mhz=0., label='g'), dict(E_mhz=380. + 2.e6, label='e')]
TRAP_SPEC = dict(field='trap', max_modes=12, edge_tolerance=.05)


def driven_box(n, **extra):
    """n³ 驱动传播：Gaussian 空间因子 ⇒ 每个格点一套局部传播子 ⇒ 批量 eigh。"""
    return dict(n_xyz=[n, n, n], x_max_um=1.2, y_max_um=1.2,
                z_min_um=-1.2, z_max_um=1.2, sigma_z_um=.22,
                dt_ns=.05, keep_psi=True, M=4, detector=DETECTOR,
                external_view=False, cache_mb=0.0, **extra)


TRAP_BOX = dict(n_xyz=[10, 10, 12], x_max_um=.9, y_max_um=.9, z_min_um=-1.1,
                z_max_um=1.1, dt_ns=2.e4, external_view=False)


class EighClock:
    """把 eigh 次数与墙钟统一量出来（cupy / numpy / torch 三条路径各挂各的钩子）。"""

    def __init__(self):
        self.calls = 0
        self.wall = 0.0
        self._restore = []

    def patch_numpy(self):
        original = np.linalg.eigh

        def wrapper(matrix):
            start = time.perf_counter()
            value = original(matrix)
            self.calls += 1
            self.wall += time.perf_counter() - start
            return value

        np.linalg.eigh = wrapper
        self._restore.append(lambda: setattr(np.linalg, 'eigh', original))

    def patch_cupy(self):
        try:
            import cupy
            import cupyx
        except Exception:
            return
        original = cupy.linalg.eigh
        sync = cupy.cuda.Stream.null.synchronize

        def wrapper(matrix):
            start = time.perf_counter()
            value = original(matrix)
            sync()
            self.calls += 1
            self.wall += time.perf_counter() - start
            return value

        cupy.linalg.eigh = wrapper
        self._restore.append(lambda: setattr(cupy.linalg, 'eigh', original))

    def patch_torch(self):
        """torch 后端的 eigh 是命名空间实例方法，等价做法是临时换掉类方法。"""
        from src.core.grid_torch import TorchBackend
        original = TorchBackend.eigh

        def wrapper(backend, matrix):
            start = time.perf_counter()
            value = original(backend, matrix)
            backend._sync()
            self.calls += 1
            self.wall += time.perf_counter() - start
            return value

        TorchBackend.eigh = wrapper
        self._restore.append(lambda: setattr(TorchBackend, 'eigh', original))

    def close(self):
        for restore in self._restore:
            restore()
        self._restore = []


def run_case(options, times=(0., 1.0), n=16):
    clock = EighClock()
    is_torch = str(options.get('backend') or '') == 'torch'
    if is_torch:
        clock.patch_torch()
    else:
        clock.patch_numpy()
        clock.patch_cupy()
    try:
        start = time.perf_counter()
        result = evolve_grid(STATES, [DRIVEN_FIELD], 0, list(times),
                             external=driven_box(n, **options))
        wall = time.perf_counter() - start
    finally:
        clock.close()
    return result, wall, clock


def benchmark(n=16, reps=2):
    configs = [
        ('numpy/CPU', dict(backend='numpy', single_precision=False), 'complex128'),

        ('torch/CPU', dict(backend='torch', gpu=False), 'complex128'),
        ('torch/GPU', dict(backend='torch', single_precision=False), 'complex128'),
        ('torch/GPU', dict(backend='torch'), 'complex64'),
        ('cupy/GPU', dict(gpu=True, single_precision=False), 'complex128'),
        ('cupy/GPU', dict(gpu=True), 'complex64'),
    ]
    rows = []
    for label, options, dtype in configs:
        best = None
        for _ in range(max(1, reps)):
            result, wall, clock = run_case(options, n=n)
            if best is None or wall < best[0]:
                best = (wall, clock.calls, clock.wall, result)
        wall, calls, eigh_wall, result = best
        error = result['error_report']
        rows.append(dict(label=label, dtype=dtype, wall=wall, eigh_wall=eigh_wall,
                         eigh_calls=calls, steps=error['n_steps'], dim=error['dim'],
                         pops=float(result['pops'][-1, 0]),
                         detector=float(result['detector']['probability'][-1]),
                         hits=(error.get('torch') or {}).get('eigh_hits'),
                         policy=(error.get('torch') or {}).get('eigh_policy')))
    print('\n=== %d³ 驱动传播基准（%d 次取最快；dt=0.05 ns，总时长 1 ns，传播子缓存关闭）==='
          % (n, reps))
    print('%-11s %-11s %5s %6s %10s %9s %9s %5s %11s %11s'
          % ('后端', 'dtype', '步数', 'eigh次', 'eigh墙钟', 'eigh占比', '总墙钟',
             'dim', 'pops(g)', 'detector'))
    for row in rows:
        share = row['eigh_wall'] / row['wall'] if row['wall'] else 0.
        print('%-11s %-11s %5d %6d %9.1fms %8.0f%% %8.1fms %5d %11.6f %11.6f'
              % (row['label'], row['dtype'], row['steps'], row['eigh_calls'],
                 row['eigh_wall'] * 1e3, share * 100, row['wall'] * 1e3, row['dim'],
                 row['pops'], row['detector']))
    print('\n分派命中（torch 后端；键是 (batch, n) 数组成的分派档）：')
    for row in rows:
        if row['hits']:
            print('  %-11s %-11s %s' % (row['label'], row['dtype'], row['hits']))
    print('\n相对同 dtype 的 cupy/GPU 墙钟：')
    by_dtype = {}
    for row in rows:
        by_dtype.setdefault(row['dtype'], {})[row['label']] = row['wall']
    for dtype, values in by_dtype.items():
        if 'cupy/GPU' not in values:
            continue
        for label, wall in values.items():
            print('  %-11s %-11s ×%.2f' % (dtype, label, values['cupy/GPU'] / wall))
    return rows


def crosscheck():
    """pops / detector / recapture 三量：cupy 后端 vs torch 后端（同一配置）。"""
    print('=== 三量跨后端对拍（同一配置，只换后端）===')
    for dtype, precision in [('complex128', False), ('complex64', True)]:
        print('\n[%s]' % dtype)
        driven = {}
        for label, options in [('cupy', dict(gpu=True)), ('torch', dict(backend='torch'))]:
            driven[label] = evolve_grid(STATES, [DRIVEN_FIELD], 0, [0., 1.0],
                                        external=driven_box(8, **dict(
                                            options, single_precision=precision)))
        trap = {}
        for label, options in [('cupy', dict(gpu=True)), ('torch', dict(backend='torch'))]:
            trap[label] = evolve_grid(TRAP_STATES, [TRAP], 0, [0., 200.],
                                      external=dict(TRAP_BOX, prepare=TRAP_SPEC,
                                                    recapture=TRAP_SPEC,
                                                    single_precision=precision, **options))
        for key, left, right in [
                ('pops', driven['cupy']['pops'][-1], driven['torch']['pops'][-1]),
                ('detector', driven['cupy']['detector']['probability'][-1],
                 driven['torch']['detector']['probability'][-1]),
                ('recapture', np.array(trap['cupy']['recapture_probability']),
                 np.array(trap['torch']['recapture_probability']))]:
            scale = np.max(np.abs(left))
            diff = np.max(np.abs(np.asarray(left) - np.asarray(right)))
            print('  %-10s cupy=%-24s torch=%-24s 相对差=%.3e'
                  % (key, np.array2string(np.asarray(left), precision=16),
                     np.array2string(np.asarray(right), precision=16),
                     diff / max(scale, 1e-300)))


EIGH_SHAPES = ((256, 18), (64, 90), (32, 96), (1, 200), (4096, 6),
               (64, 200), (32, 440))


def _sustained(function, seconds=0.7, repeats=2):
    """持续压 0.7 s：笔记本 GPU 在"每秒一次短突发"下永远到不了 boost 频率，
    单次微基准会把 cupy/torch 都量慢；持续负载才是网格里真实发生的事。"""
    function()
    try:
        import torch
        torch.cuda.synchronize()
    except Exception:
        pass
    best = float('inf')
    for _ in range(repeats):
        count, start = 0, time.perf_counter()
        while time.perf_counter() - start < seconds:
            function()
            count += 1
        try:
            import torch
            torch.cuda.synchronize()
        except Exception:
            pass
        elapsed = time.perf_counter() - start
        best = min(best, elapsed / max(count, 1))
    return best


def eigh_table(seconds=0.7):
    """纯 eigh 对拍（持续负载）：这张表就是分派阈值的依据。"""
    import scipy.linalg
    try:
        import cupy
    except Exception:
        cupy = None
    try:
        import torch
    except Exception:
        torch = None
    print('\n=== 批量 complex128 eigh（密集随机 Hermitian 的最坏情形，持续负载 %.1fs/点，ms/次）==='
          % seconds)
    print('%-11s %10s %10s %10s %8s' % ('shape', 'torch/GPU', 'cupy/GPU', 'scipy/CPU',
                                        'torch/cupy'))
    for batch, n in EIGH_SHAPES:
        rng = np.random.default_rng(20261124)
        base = rng.normal(size=(batch, n, n)) + 1j * rng.normal(size=(batch, n, n))
        base = base + base.conj().swapaxes(-1, -2)
        row = {}
        if torch is not None and torch.cuda.is_available():
            matrix = torch.as_tensor(base, device='cuda')
            row['torch'] = _sustained(lambda: torch.linalg.eigh(matrix), seconds)
        if cupy is not None:
            matrix = cupy.asarray(base)
            row['cupy'] = _sustained(lambda: cupy.linalg.eigh(matrix), seconds)
        if batch == 1:
            matrix = np.ascontiguousarray(base[0])
            row['scipy'] = _sustained(lambda: scipy.linalg.eigh(matrix), seconds)
        torch_text = '%.1f' % (row['torch'] * 1e3) if 'torch' in row else '-'
        cupy_text = '%.1f' % (row['cupy'] * 1e3) if 'cupy' in row else '-'
        scipy_text = '%.1f' % (row['scipy'] * 1e3) if 'scipy' in row else '-'
        ratio = ('%.2fx' % (row['cupy'] / row['torch'])
                 if 'torch' in row and 'cupy' in row else '-')
        print('%-11s %10s %10s %10s %8s'
              % ('%dx%d' % (batch, n), torch_text, cupy_text, scipy_text, ratio))


def main():
    parser = argparse.ArgumentParser(description='grid torch 后端基准 / 对拍')
    parser.add_argument('--crosscheck', action='store_true')
    parser.add_argument('--eigh', action='store_true', help='只跑批量 eigh 对拍表')
    parser.add_argument('--n', type=int, default=16)
    parser.add_argument('--reps', type=int, default=2)
    arguments = parser.parse_args()
    if arguments.crosscheck:
        crosscheck()
    elif arguments.eigh:
        eigh_table()
    else:
        benchmark(n=arguments.n, reps=arguments.reps)
        eigh_table()


if __name__ == '__main__':
    main()
