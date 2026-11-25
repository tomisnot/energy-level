# -*- coding: utf-8 -*-
"""torch 后端判据：DST-I、eigh 分派、传播与束缚谱读出的跨后端对拍。

`dynamic.external.backend = "torch"` 是**新增**的一路；本判据同时钉住两件事：
1. torch 后端在传播（pops / detector / psi）与束缚谱读出（recapture / 束缚能 /
   投影区间）上与 numpy、cupy 后端一致：complex128 相对差 ≤1e-10、complex64 ≤1e-5；
2. 不设置 ``backend`` 时逐位仍是历史路径（缺省与显式 ``numpy`` 必须逐位相同，
   且 error_report 里不出现 torch 段）。

DST-I 是 torch.fft 没有的变换，单独对拍 `scipy.fft.dstn(type=1, norm='ortho')` 到 1e-12。
"""
import os
import sys

import numpy as np

if sys.platform == 'win32' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT)
sys.path.insert(0, _HERE)

from checklib import Checker                                        # noqa: E402
from src.core.evolve_grid import evolve_grid                        # noqa: E402

BOX = dict(n_xyz=[8, 8, 8], x_max_um=1., y_max_um=1., z_min_um=-1., z_max_um=1.,
           sigma_z_um=0.2, external_view=True)
CARRIER = 100.
COUPLING = np.array([[0., 25.], [25., 0.]])
TRAP_CARRIER = 380.     # MHz
TRAP = dict(label='trap', omega_L_mhz=TRAP_CARRIER,
            A=np.array([[0., 490.], [490., 0.]]), waveform=lambda t: t * 0.,
            space=dict(kind='gaussian', w0_um=.20, direction=[0, 0, 1]))
TRAP_STATES = [dict(E_mhz=0., label='g'), dict(E_mhz=TRAP_CARRIER + 2.e6, label='e')]
TRAP_SPEC = dict(field='trap', max_modes=12, edge_tolerance=.05)


def _have(module, attribute=None):
    try:
        imported = __import__(module)
        if attribute is not None:
            imported = getattr(imported, attribute)
    except Exception as exc:                                        # pragma: no cover
        return None, str(exc)
    return imported, ''


def _relative(left, right):
    scale = np.max(np.abs(right))
    return float(np.max(np.abs(np.asarray(left) - np.asarray(right))) / max(scale, 1e-300))


def _propagation(backend_options, subspace='off', full_precision=True):
    """一段固定的驱动传播：Gaussian 空间因子 + 探测器 + 末态波函数。"""
    states = [dict(E_mhz=0., label='g'), dict(E_mhz=CARRIER, label='e')]
    field = dict(label='drive', omega_L_mhz=CARRIER, A=np.abs(COUPLING), A_plus=COUPLING,
                 waveform=lambda t: np.ones_like(np.asarray(t, float)),
                 space=dict(kind='gaussian', w0_um=.45, direction=[0, 0, 1]))
    detector = dict(region_um=[[-.3, .3], None, [-.2, .4]], state_labels=['e'])
    options = dict(BOX, dt_ns=0.05, keep_psi=True, M=4, detector=detector,
                   subspace=subspace, single_precision=not full_precision,
                   **backend_options)
    return evolve_grid(states, [field], np.array([1., 1j]) / np.sqrt(2.),
                       [0., 0.2, 0.4], external=options)


def _trap_case(extra=None, projector=False, times=(0., 200.)):
    """`test_bound` 的缩版：同一束高斯阱做制备与重捕获读出。"""
    options = dict(BOX, n_xyz=[10, 10, 12], x_max_um=.9, y_max_um=.9,
                   z_min_um=-1.1, z_max_um=1.1, dt_ns=2.e4,
                   prepare=TRAP_SPEC, recapture=TRAP_SPEC)
    if projector:
        options['recapture'] = dict(TRAP_SPEC, max_modes=1,
                                    projector=dict(orders=[8, 16], tolerance=1e-3))
    if extra:
        options.update(extra)
    return evolve_grid(TRAP_STATES, [TRAP], 0, list(times), external=options)


def test_dst(checker, torch):
    from scipy.fft import dstn
    from src.core.grid_torch import SineOps, dstn1

    rng = np.random.default_rng(11)
    subs = []
    for shape in [(8,), (9,), (16,), (17,), (8, 10, 12), (16, 16, 20)]:
        axes = tuple(range(len(shape)))
        value = rng.normal(size=shape) + 1j * rng.normal(size=shape)
        reference = dstn(value, type=1, norm='ortho', axes=axes)
        got = dstn1(torch.as_tensor(value), axes).numpy()
        subs.append(('complex128 DST-I %s ≤1e-12' % (shape,),
                     _relative(got, reference) <= 1e-12))
        subs.append(('DST-I 自逆 %s ≤1e-12' % (shape,),
                     _relative(dstn1(torch.as_tensor(got), axes).numpy(), value) <= 1e-12))
    shape = (8, 10, 12)
    axes = (0, 1, 2)
    value = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(np.complex64)
    reference = dstn(value, type=1, norm='ortho', axes=axes)
    subs.append(('complex64 DST-I ≤1e-6',
                 _relative(dstn1(torch.as_tensor(value), axes).numpy(), reference) <= 1e-6))

    dim = 3
    spatial = rng.normal(size=(*shape, dim)) + 1j * rng.normal(size=(*shape, dim))
    multiplier = rng.normal(size=(*shape, dim)) + 1j * rng.normal(size=(*shape, dim))
    phase = np.exp(1j * rng.normal(size=(*shape, dim)))
    sine = SineOps(shape, device='cpu', dtype=np.complex128)

    def numpy_apply(spatial, multiplier, phase):
        lab = phase * spatial
        transformed = dstn(lab, type=1, norm='ortho', axes=(0, 1, 2))
        return phase.conj() * dstn(multiplier * transformed, type=1, norm='ortho',
                                   axes=(0, 1, 2))

    reference = numpy_apply(spatial, multiplier, phase)
    subs.append(('SineOps.apply 对拍 numpy spectral_apply ≤1e-12',
                 _relative(sine.apply(spatial, multiplier, phase), reference) <= 1e-12))
    checker.group('DST-I（FFT + 奇延拓）与 scipy.fft.dstn 对拍', subs,
                  'torch.fft 没有 dstn；ortho 因子 i/sqrt(2(n+1))')


def test_eigh_dispatch(checker, torch):
    from src.core.grid_torch import TorchBackend

    rng = np.random.default_rng(23)
    subs = []

    def hermites(batch, size):
        value = rng.normal(size=(batch, size, size)) + 1j * rng.normal(size=(batch, size, size))
        return value + value.conj().swapaxes(-1, -2)

    # 阈值可配置：把 single_max 压到 4，单个 8x8 就不再走 CPU scipy。
    subs.append(('torch_eigh_single_max=4 时 batch=1,n=8 不走 scipy',
                 TorchBackend(dict(gpu=False, torch_eigh_single_max=4))
                 ._decide_eigh(1, 8) != 'scipy'))
    subs.append(('默认阈值 batch=1,n<=512 → scipy',
                 TorchBackend(dict(gpu=False))._decide_eigh(1, 96) == 'scipy'))
    subs.append(('默认阈值 batch=1,n=600 → 非 scipy',
                 TorchBackend(dict(gpu=False))._decide_eigh(1, 600) != 'scipy'))
    subs.append(('torch_eigh_policy=scipy 强制 CPU LAPACK',
                 TorchBackend(dict(gpu=False, torch_eigh_policy='scipy'))
                 ._decide_eigh(64, 12) == 'scipy'))
    subs.append(('torch_eigh_policy=torch_cpu 强制 torch',
                 TorchBackend(dict(gpu=False, torch_eigh_policy='torch_cpu'))
                 ._decide_eigh(1, 8) == 'torch_cpu'))
    subs.append(('torch_eigh_single_autotune 可配置（默认关，保持"n<=512 走 scipy"）',
                 TorchBackend(dict(gpu=False)).eigh_policy['single_autotune'] is False
                 and TorchBackend(dict(gpu=False, torch_eigh_single_autotune=True))
                 .eigh_policy['single_autotune'] is True))
    subs.append(('torch_eigh_batch_gpu_min 可配置',
                 TorchBackend(dict(gpu=False, torch_eigh_batch_gpu_min=64))
                 .eigh_policy['batch_gpu_min'] == 64))

    backend = TorchBackend(dict(gpu=False))
    matrix = hermites(1, 8)[0]
    energies, vectors = backend.eigh(torch.as_tensor(matrix))
    reference = np.linalg.eigh(matrix)
    subs.append(('2D 入参形状 (n,)/(n,n)',
                 tuple(energies.shape) == (8,) and tuple(vectors.shape) == (8, 8)))
    subs.append(('2D 特征值 ≤1e-12', _relative(energies.numpy(), reference[0]) <= 1e-12))
    subs.append(('2D 残余 ||A v - v w|| ≤1e-10',
                 float(np.max(np.abs(matrix @ vectors.numpy()
                                     - vectors.numpy() * energies.numpy()))) <= 1e-10))
    batched = torch.as_tensor(hermites(5, 6))
    energies, vectors = backend.eigh(batched)
    reference = np.linalg.eigh(batched.numpy())
    subs.append(('批量入参形状 (b,n)/(b,n,n)',
                 tuple(energies.shape) == (5, 6) and tuple(vectors.shape) == (5, 6, 6)))
    subs.append(('批量特征值 ≤1e-12', _relative(energies.numpy(), reference[0]) <= 1e-12))
    energies, vectors = backend.eigh(torch.as_tensor(hermites(2, 4), dtype=torch.complex64))
    subs.append(('complex64 → w=float32 / v=complex64',
                 energies.dtype == torch.float32 and vectors.dtype == torch.complex64))
    subs.append(('分派命中被计数',
                 backend.report()['eigh_calls'] >= 3
                 and sum(backend.report()['eigh_hits'].values()) >= 3))
    checker.group('eigh 分派（阈值可配置 + 形状 + 复数 dtype + 命中计数）', subs)


def test_propagation_cross(checker, torch, cupy):
    subs = []
    reference = _propagation(dict(backend='numpy'))
    cases = [('torch-cpu', _propagation(dict(backend='torch', gpu=False)))]
    if torch.cuda.is_available():
        cases.append(('torch-cuda', _propagation(dict(backend='torch'))))
    if cupy is not None:
        cases.append(('cupy-cuda', _propagation(dict(gpu=True))))
    for name, result in cases:
        # complex64（GPU 默认）与 complex128（CPU 默认）分开定门槛。
        full = 'cpu' in name
        tolerance = 1e-10 if full else 1e-5
        subs.append(('%s pops rel≤%.0e' % (name, -np.log10(tolerance)),
                     _relative(result['pops'], reference['pops']) <= tolerance))
        subs.append(('%s detector rel≤%.0e' % (name, -np.log10(tolerance)),
                     _relative(result['detector']['probability'],
                               reference['detector']['probability']) <= tolerance))
        subs.append(('%s psi_phys rel≤%.0e' % (name, -np.log10(tolerance)),
                     _relative(result['psi_phys'], reference['psi_phys']) <= tolerance))
    if cupy is not None and torch.cuda.is_available():
        cupy_result = _propagation(dict(gpu=True))
        torch_result = _propagation(dict(backend='torch'))
        subs.append(('cupy/torch complex64 pops 相对差 ≤1e-5',
                     _relative(cupy_result['pops'], torch_result['pops']) <= 1e-5))
        subs.append(('cupy/torch complex64 detector 相对差 ≤1e-5',
                     _relative(cupy_result['detector']['probability'],
                               torch_result['detector']['probability']) <= 1e-5))
        subs.append(('cupy/torch complex64 psi 相对差 ≤1e-5',
                     _relative(cupy_result['psi_phys'], torch_result['psi_phys']) <= 1e-5))
    # 紧凑子空间（逐可达块传播 + 光子块累加）也要过同一门槛。
    compact_reference = _propagation(dict(backend='numpy'), subspace='exact')
    compact_torch = _propagation(dict(backend='torch', gpu=False), subspace='exact')
    subs.append(('subspace=exact torch pops ≤1e-10',
                 _relative(compact_torch['pops'], compact_reference['pops']) <= 1e-10))
    subs.append(('subspace=exact torch psi ≤1e-10',
                 _relative(compact_torch['psi_phys'], compact_reference['psi_phys']) <= 1e-10))
    if cupy is not None and torch.cuda.is_available():
        compact_cupy = _propagation(dict(gpu=True), subspace='exact')
        subs.append(('subspace=exact cupy/torch pops ≤1e-5',
                     _relative(compact_cupy['pops'], compact_torch['pops']) <= 1e-5))
    checker.group('传播跨后端对拍（pops / detector / psi_phys）', subs)


def test_bound_cross(checker, torch):
    subs = []
    reference = _trap_case(dict(backend='numpy'))
    cases = [('torch-cpu', _trap_case(dict(backend='torch', gpu=False)))]
    if torch.cuda.is_available():
        # 束缚谱读出本身是 complex128（CPU 上的 torch DST），所以这里的 GPU 传播
        # 也显式要 complex128：单精度传播会把 recapture 推到 ~1e-7。
        cases.append(('torch-cuda', _trap_case(dict(backend='torch',
                                                    single_precision=False))))
    for name, result in cases:
        value = _relative(result['recapture_probability'],
                          reference['recapture_probability'])
        subs.append(('%s recapture rel=%.2e ≤1e-10' % (name, value), value <= 1e-10))
        value = _relative(result['recapture_energies_mhz'],
                          reference['recapture_energies_mhz'])
        subs.append(('%s 束缚能 rel=%.2e ≤1e-10' % (name, value), value <= 1e-10))
        subs.append(('%s 谱变换走 torch' % name,
                     result['error_report']['bound_readout'][-1]
                     .get('spectral_backend', '').startswith('torch')))

    projected_ref = _trap_case(dict(backend='numpy'), projector=True)
    projected_torch = _trap_case(dict(backend='torch', gpu=False), projector=True)
    value = _relative(projected_torch['recapture_probability'],
                      projected_ref['recapture_probability'])
    subs.append(('projector torch/numpy recapture rel=%.2e ≤1e-10' % value,
                 value <= 1e-10))
    subs.append(('projector torch 的 Lanczos 区间与 numpy 一致（1e-10）',
                 _relative([projected_torch['recapture_projection']['lower'],
                            projected_torch['recapture_projection']['upper']],
                           [projected_ref['recapture_projection']['lower'],
                            projected_ref['recapture_projection']['upper']]) <= 1e-10))
    subs.append(('projector 区间仍夹住估计值',
                 projected_torch['recapture_projection']['lower']
                 <= projected_torch['recapture_probability']
                 <= projected_torch['recapture_projection']['upper']))

    # 稀疏算符直接喂谱投影内核（不经过束缚谱包装）也要与 CPU 一致。
    from scipy.sparse import csr_matrix
    from src.core.spectral_projector import estimate_projector
    rng = np.random.default_rng(19)
    size = 16
    thresholds = np.array([-.2, .05, .2])
    probes = (rng.normal(size=(size, 3)) + 1j * rng.normal(size=(size, 3)))
    upper = np.diag(np.full(size - 1, -.3), 1)
    operator = np.diag(np.linspace(-2, 2, size)) + upper + upper.conj().T
    sparse = csr_matrix(operator)
    cpu_weights, cpu_norms = estimate_projector(sparse, probes, [8, size], thresholds,
                                                backend='cpu')
    torch_weights, torch_norms = estimate_projector(sparse, probes, [8, size], thresholds,
                                                    backend='torch')
    subs.append(('稀疏算符 torch 谱投影权重 rel=%.1e ≤1e-12'
                 % _relative(torch_weights[size], cpu_weights[size]),
                 _relative(torch_weights[size], cpu_weights[size]) <= 1e-12))
    subs.append(('稀疏算符 torch 探针范数 ≤1e-12',
                 _relative(torch_norms, cpu_norms) <= 1e-12))

    immediate_ref = _trap_case(dict(backend='numpy'), times=(0., .0001))
    immediate_torch = _trap_case(dict(backend='torch', gpu=False), times=(0., .0001))
    subs.append(('立即读出 numpy recapture≈1',
                 abs(immediate_ref['recapture_probability'] - 1.) < 1e-6))
    subs.append(('立即读出 torch/numpy rel≤1e-10',
                 _relative(immediate_torch['recapture_probability'],
                           immediate_ref['recapture_probability']) <= 1e-10))
    checker.group('束缚谱读出跨后端对拍（recapture / 束缚能 / 投影区间）', subs)


def test_eigh_precision_knobs(checker, torch):
    """eigh 精度/批量旋钮：默认不变、compute 有硬闸门、批量键可配。"""
    from scipy.constants import c
    from src.core.evolve_grid import _fp32_phase_error
    subs = []

    rf_scale = np.array([0., 250., 1250., -1250.])
    optical_scale = np.array([0., c / .84 * 4.])
    subs.append(('fp32 相位误差估计（微波 %.1e rad 安全）' % _fp32_phase_error(rf_scale, .05),
                 _fp32_phase_error(rf_scale, .05) < 1e-6))
    subs.append(('fp32 相位误差估计（光学 %.2e rad 越界）' % _fp32_phase_error(optical_scale, .05),
                 _fp32_phase_error(optical_scale, .05) > 1e-2))

    states = [dict(E_mhz=0., label='g'), dict(E_mhz=CARRIER, label='e')]
    field = dict(label='drive', omega_L_mhz=CARRIER, A=np.abs(COUPLING), A_plus=COUPLING,
                 waveform=None, space=dict(kind='gaussian', w0_um=.5, direction=[0, 0, 1]))

    def small(**extra):
        return dict(BOX, dt_ns=.05, M=4, external_view=False, **extra)

    default = evolve_grid(states, [field], 0, [0., .2], external=small(backend='torch'))
    subs.append(('缺省 eigh 设置不写 error_report',
                 'eigh' not in default['error_report']))
    compute = evolve_grid(states, [field], 0, [0., .2],
                          external=small(backend='torch', eigh_dtype='compute'))
    subs.append(('compute 在 GPU 上用 complex64 对角化',
                 compute['error_report']['eigh']['dtype']
                 == ('complex64' if torch.cuda.is_available() else 'complex128')))
    tolerance = 1e-5 if torch.cuda.is_available() else 1e-12
    subs.append(('compute 的 pops 与缺省相对差 ≤%.0e' % tolerance,
                 _relative(compute['pops'], default['pops']) <= tolerance))
    big = evolve_grid(states, [field], 0, [0., .2],
                      external=small(backend='torch', eigh_batch_max=512, eigh_batch_mb=64.))
    subs.append(('eigh_batch_* 写进 error_report 且不改结果',
                 big['error_report']['eigh']['batch_max'] == 512
                 and np.array_equal(big['pops'], default['pops'])))

    optical_states = [dict(E_mhz=0., label='g'), dict(E_mhz=c / .84, label='e')]
    optical_field = dict(label='drive', omega_L_mhz=c / .84,
                         A=np.array([[0., 490.], [490., 0.]]), waveform=None,
                         space=dict(kind='gaussian', w0_um=.5, direction=[0, 0, 1]))
    optical_box = dict(BOX, dt_ns=.05, M=1, external_view=False, backend='torch',
                       gpu=False)
    try:
        evolve_grid(optical_states, [optical_field], 0, [0., .05],
                    external=dict(optical_box, eigh_dtype='compute'))
        refused = False
    except ValueError:
        refused = True
    subs.append(('光学载频下 compute 被量程闸门拒绝', refused))
    for bad in (dict(eigh_dtype='complex64'), dict(eigh_batch_max=0),
                dict(eigh_batch_mb=0.)):
        try:
            evolve_grid(states, [field], 0, [0., .2], external=small(backend='torch', **bad))
            rejected = False
        except ValueError:
            rejected = True
        subs.append(('非法 %s 被拒' % list(bad)[0], rejected))
    checker.group('eigh 精度与批量旋钮（compute 有 fp32 量程闸门，默认不变）', subs)


def test_default_untouched(checker):
    """不设置 backend 时逐位是历史路径。"""
    subs = []
    default = _propagation({})
    explicit = _propagation(dict(backend='numpy'))
    subs.append(('缺省 backend 的 pops 与显式 numpy 逐位相同',
                 np.array_equal(default['pops'], explicit['pops'])))
    subs.append(('缺省 backend 的 psi 与显式 numpy 逐位相同',
                 np.array_equal(default['psi_phys'], explicit['psi_phys'])))
    subs.append(('缺省 backend 的 detector 逐位相同',
                 np.array_equal(default['detector']['probability'],
                                explicit['detector']['probability'])))
    subs.append(('缺省 backend 的 error_report 没有 torch 段',
                 'torch' not in default['error_report']))
    subs.append(('缺省 backend 的 gpu 标记为 False',
                 default['error_report']['gpu'] is False))
    try:
        evolve_grid([dict(E_mhz=0.)], [], 1, [0., 1.],
                    external=dict(BOX, backend='tensorflow'))
        rejected = False
    except ValueError:
        rejected = True
    subs.append(('非法 backend 明确报错', rejected))
    checker.group('默认行为零变化（缺省 = 历史 numpy/cupy 分派）', subs)


def main():
    checker = Checker('grid_torch_backend_selfcheck')
    torch, why = _have('torch')
    if torch is None:
        checker.skip('torch 后端判据', 'torch 不可用：%s' % why)
        checker.summary()
        return 0
    cupy, cupy_why = _have('cupy')
    if cupy is not None:
        try:
            if cupy.cuda.runtime.getDeviceCount() == 0:
                cupy, cupy_why = None, '无 CUDA 设备'
        except Exception as exc:
            cupy, cupy_why = None, str(exc)
    if not torch.cuda.is_available():
        print('  [INFO] 本机 torch 无 CUDA：GPU 对拍 SKIP，仅验 CPU torch')
    if cupy is None:
        print('  [INFO] cupy 不可用（%s）：cupy 对拍 SKIP' % cupy_why)

    test_dst(checker, torch)
    test_eigh_dispatch(checker, torch)
    test_propagation_cross(checker, torch, cupy)
    test_bound_cross(checker, torch)
    test_eigh_precision_knobs(checker, torch)
    test_default_untouched(checker)

    report = _propagation(dict(backend='torch'))['error_report']['torch']
    print('  [INFO] torch 分派命中：%s' % report['eigh_hits'])
    print('  [INFO] torch 策略：%s' % report['eigh_policy'])
    print('  [INFO] torch 设备：%s' % report['device'])
    ok = checker.summary()
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
