# -*- coding: utf-8 -*-
"""单原子三维外态的 PyTorch 后端（传播 + 束缚谱读出）。

只有 ``dynamic.external.backend = "torch"`` 才会惰性导入本模块；不设置该键时
``evolve_grid`` 仍走历史的 numpy/cupy 分派，逐位不变。

三块内容：

1. `TorchBackend` —— ``xp`` 抽象的 torch 版命名空间。`evolve_grid`、`grid_diagnostics`
   用到的逐元素运算、归约、索引、FFT 与 eigh 全部落到 torch 张量；dtype 属性
   （``complex64/complex128/float64``）对外仍是 **numpy dtype**，这样 ``np.dtype(dtype)``
   之类的写法在历史代码里继续成立，进入 torch 时再翻译成 ``torch.dtype``。
2. `dstn1` —— ``torch.fft`` 没有 ``dstn``。长度 n 的 DST-I 等价于把数据奇延拓到
   2(n+1) 后做 FFT。DST-I 的矩阵是对称正交矩阵，所以逆变换就是它自己（``idstn == dstn``）。
3. `SineOps` / `HostOperator` —— 束缚谱读出路径的重活（三次 3D 正弦变换）在 torch 上，
   scipy 的 Krylov/ARPACK 外壳保持不变：torch 没有 ``LinearOperator`` 的对应物，
   用一个带 ``matvec``/``__matmul__`` 的可调用包装把宿主导数和稀疏求解器接起来。

eigh 分派是可配置的（见 `resolve_eigh_policy`）：默认 ``batch == 1 且 n <= 512`` 走 CPU 的
``scipy.linalg.eigh``；``batch >= 8`` 走 ``torch.linalg.eigh``（GPU）；其余规模实测择优
（每个 (batch, n) 只测一次并缓存）。
"""
import time

import numpy as np
import scipy.linalg
import torch

#: numpy dtype → torch dtype。历史代码里的 dtype 常量都是 numpy 的，统一在此翻译。
_NUMPY_TO_TORCH = {
    np.dtype(np.complex64): torch.complex64,
    np.dtype(np.complex128): torch.complex128,
    np.dtype(np.float64): torch.float64,
    np.dtype(np.float32): torch.float32,
    np.dtype(np.float16): torch.float16,
    np.dtype(np.int64): torch.int64,
    np.dtype(np.int32): torch.int32,
    np.dtype(np.int8): torch.int8,
    np.dtype(bool): torch.bool,
}
_TORCH_TO_NUMPY = {value: key for key, value in _NUMPY_TO_TORCH.items()}


def to_torch_dtype(dtype):
    """numpy/内置/torch dtype → torch.dtype；``None`` 原样返回。"""
    if dtype is None or isinstance(dtype, torch.dtype):
        return dtype
    if dtype is complex:
        return torch.complex128
    if dtype is float:
        return torch.float64
    if dtype is int:
        return torch.int64
    if dtype is bool:
        return torch.bool
    try:
        return _NUMPY_TO_TORCH[np.dtype(dtype)]
    except KeyError:
        raise TypeError('torch 后端不支持 dtype %r' % (dtype,)) from None


def to_numpy_dtype(dtype):
    """torch.dtype → numpy dtype（反向；非 torch dtype 原样返回）。"""
    if isinstance(dtype, torch.dtype):
        return np.dtype(_TORCH_TO_NUMPY[dtype])
    return dtype


_REAL_OF = {np.dtype(np.complex64): np.dtype(np.float32),
            np.dtype(np.complex128): np.dtype(np.float64)}


def real_of(dtype):
    """复数 dtype 对应的实部 dtype（numpy 表示）。

    torch 的原地运算不允许 ``complex128`` 结果塞回 ``complex64``，所以衰减因子、
    gamma 这类实值数组必须按传播 dtype 的实部宽度建出来。
    """
    kind = np.dtype(to_numpy_dtype(dtype))
    if kind not in _REAL_OF:
        raise TypeError('real_of 需要复数 dtype（当前 %r）' % (dtype,))
    return _REAL_OF[kind]


# =====================================================================
# 1. DST-I（norm='ortho'）—— FFT + 奇延拓
# =====================================================================
def _odd_extend(value, axis):
    """[0, x, 0, -reverse(x)] 沿 axis：长度 n → 2(n+1)，即 DST-I 的奇延拓。"""
    zero = value.narrow(axis, 0, 1).clone().zero_()
    tail = torch.flip(value, [axis]).neg()
    return torch.cat([zero, value, zero, tail], dim=axis)


def dstn1(value, axes=(0, 1, 2)):
    """DST-I（``norm='ortho'``）沿 ``axes``；DST-I 自逆，所以逆变换调用同一函数。

    推导：奇延拓后长度 M = 2(n+1)，对 k = 1..n
        F[k] = sum_j x_j (e^{-2πijk/M} - e^{+2πijk/M})
             = -2i sum_j x_j sin(πjk/(n+1))，
    ``norm='ortho'`` 的前因子是 sqrt(2/(n+1))，故
        DST[k] = sqrt(2/(n+1)) * sum_j x_j sin(...) = i * F[k] / sqrt(2(n+1))。
    对复输入同样成立（``-iF/2`` 只用线性性，不假设实部为零），所以统一写成
    ``i * F / sqrt(2(n+1))`` 而不是 ``-Im(F)``。三维是张量积，相位因子 i^len(axes)。
    """
    if not isinstance(value, torch.Tensor):
        raise TypeError('dstn1 需要 torch 张量')
    axes = tuple(axes)
    if not axes:
        return value
    sizes = [int(value.shape[axis]) for axis in axes]
    transformed = value
    for axis in axes:
        transformed = _odd_extend(transformed, axis)
    spectrum = torch.fft.fftn(transformed, dim=axes)
    index = [slice(None)] * spectrum.dim()
    for axis, size in zip(axes, sizes):
        index[axis] = slice(1, size + 1)
    scale = (1j ** len(axes)) / float(np.prod([np.sqrt(2.0 * (size + 1)) for size in sizes]))
    return spectrum[tuple(index)] * scale


def _host_array(value):
    """numpy → torch：只读视图（例如 np.broadcast_to）先复制，否则 torch 会警告。

    torch 不允许对不可写数组建张量，而这种数组在这里到处都是（profile 就是
    broadcast 出来的）。复制只发生一次，数值逐位不变。
    """
    array = np.asarray(value)
    if not array.flags.writeable:
        array = array.copy()
    return array


class SineOps:
    """束缚谱路径的 torch 正弦变换：numpy 进 / numpy 出，中间在 torch 上。"""

    #: torch 侧的正弦变换沿这三条轴（束缚盒永远是三维）
    DST_AXES = (0, 1, 2)

    def __init__(self, shape, axes=DST_AXES, device='cpu', dtype=np.complex128):
        self.shape = tuple(shape)
        self.axes = tuple(axes)
        self.device = torch.device(device)
        self.dtype = to_torch_dtype(dtype)
        self.calls = 0

    def _in(self, value):
        tensor = value if isinstance(value, torch.Tensor) else torch.as_tensor(
            _host_array(value))
        if tensor.dtype != self.dtype:
            tensor = tensor.to(self.dtype)
        if tensor.device != self.device:
            tensor = tensor.to(self.device)
        return tensor

    @staticmethod
    def _out(tensor):
        return tensor.detach().to('cpu').numpy()

    def dst(self, value):
        self.calls += 1
        return dstn1(self._in(value), self.axes)

    def idst(self, value):
        # DST-I 正交自逆：idstn(x) == dstn(x)，不需要额外的归一化。
        return self.dst(value)

    def dstn(self, value):
        return self._out(self.dst(value))

    def idstn(self, value):
        return self._out(self.idst(value))

    def apply(self, spatial, multiplier, phase=None):
        """``phase.conj() * idstn(multiplier * dstn(phase * spatial))``，中间全在 torch。"""
        lab = spatial if phase is None else phase * spatial
        transformed = self.dst(lab) * self._in(multiplier)
        value = self._out(self.idst(transformed))
        return value if phase is None else phase.conj() * value

    def report(self):
        return dict(device=str(self.device), dtype=str(self.dtype), calls=int(self.calls))


# =====================================================================
# 2. 设备与 eigh 分派策略（全部可从 dynamic.external 覆写）
# =====================================================================
DEFAULT_EIGH_POLICY = dict(mode='auto', single_max=512, batch_gpu_min=8,
                          autotune=True, single_autotune=False)


def resolve_eigh_policy(external):
    ext = external or {}
    policy = dict(DEFAULT_EIGH_POLICY)
    mode = str(ext.get('torch_eigh_policy') or policy['mode']).strip().lower()
    if mode not in ('auto', 'scipy', 'torch_cpu', 'torch_gpu'):
        raise ValueError('dynamic.external.torch_eigh_policy 须为 auto/scipy/torch_cpu/torch_gpu')
    single_max = int(ext.get('torch_eigh_single_max', policy['single_max']))
    batch_gpu_min = int(ext.get('torch_eigh_batch_gpu_min', policy['batch_gpu_min']))
    if single_max < 1 or batch_gpu_min < 1:
        raise ValueError('torch_eigh_single_max / torch_eigh_batch_gpu_min 须为正整数')
    policy.update(mode=mode, single_max=single_max, batch_gpu_min=batch_gpu_min,
                  autotune=bool(ext.get('torch_eigh_autotune', policy['autotune'])),
                  single_autotune=bool(ext.get('torch_eigh_single_autotune',
                                               policy['single_autotune'])))
    return policy


def resolve_device(external):
    """``torch_device`` 优先；否则由 ``gpu`` 决定，未设置时按可用性自动选。"""
    ext = external or {}
    name = ext.get('torch_device')
    if name is None:
        flag = ext.get('gpu')
        name = ('cuda' if torch.cuda.is_available() else 'cpu') if flag is None \
            else ('cuda' if flag else 'cpu')
    device = torch.device(str(name))
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('dynamic.external.backend=torch 要求 CUDA，但 torch 看不到可用设备')
    return device


# =====================================================================
# 3. xp 命名空间
# =====================================================================
class _FFT:
    def __init__(self, backend):
        self.backend = backend

    def fftn(self, value, axes=None, norm=None):
        self.backend.fft_calls += 1
        return torch.fft.fftn(value, dim=None if axes is None else tuple(axes),
                              norm='backward' if norm is None else norm)

    def ifftn(self, value, axes=None, norm=None):
        self.backend.fft_calls += 1
        return torch.fft.ifftn(value, dim=None if axes is None else tuple(axes),
                               norm='backward' if norm is None else norm)

    def fftshift(self, value):
        return torch.fft.fftshift(value)


class _Linalg:
    def __init__(self, backend):
        self.backend = backend

    def eigh(self, matrix):
        return self.backend.eigh(matrix)

    def norm(self, value, axis=None):
        return torch.linalg.norm(value, dim=axis)


class _Runtime:
    def __init__(self, backend):
        self.backend = backend

    def memGetInfo(self):
        if not self.backend.is_gpu:
            raise RuntimeError('torch 后端在 CPU 上，没有显存信息')
        free, total = torch.cuda.mem_get_info(self.backend.device)
        return (free, total)


class _Cuda:
    def __init__(self, backend):
        self.runtime = _Runtime(backend)


class _MemoryPool:
    def __init__(self, backend, pinned=False):
        self.backend = backend
        self.pinned = pinned

    def free_all_blocks(self):
        if self.backend.is_gpu and not self.pinned:
            torch.cuda.empty_cache()


class TorchBackend:
    """numpy 风格命名空间：既能当 ``xp`` 用，又持有 dtype/device/分派策略与命中统计。"""

    is_torch = True
    complex64 = np.complex64
    complex128 = np.complex128
    float64 = np.float64
    float32 = np.float32
    float16 = np.float16
    int64 = np.int64

    def __init__(self, external=None, device=None):
        ext = external or {}
        self.external = ext
        self.device = torch.device(device) if device is not None else resolve_device(ext)
        self.is_gpu = self.device.type == 'cuda'
        self.eigh_policy = resolve_eigh_policy(ext)
        self.fft = _FFT(self)
        self.linalg = _Linalg(self)
        self.cuda = _Cuda(self)
        self.fft_calls = 0
        self.eigh_calls = 0
        self.eigh_hits = {'scipy': 0, 'torch_cpu': 0, 'torch_gpu': 0, 'torch_gpu->cpu': 0}
        self._eigh_choice = {}
        self._autotuned = {}

    # ---- 数组构造 ------------------------------------------------------
    def asarray(self, value, dtype=None):
        tensor = value if isinstance(value, torch.Tensor) else torch.as_tensor(
            _host_array(value))
        wanted = to_torch_dtype(dtype)
        if wanted is not None and tensor.dtype != wanted:
            tensor = tensor.to(wanted)
        if tensor.device != self.device:
            tensor = tensor.to(self.device)
        return tensor

    @staticmethod
    def _shape(shape):
        """torch 的 `zeros(3)` 与 numpy 的 `zeros((3,))` 形状参数不同源，统一收口。"""
        if isinstance(shape, (tuple, list, torch.Size)):
            return tuple(shape)
        return (int(shape),)

    def zeros(self, shape, dtype=np.float64):
        return torch.zeros(self._shape(shape), dtype=to_torch_dtype(dtype), device=self.device)

    def empty(self, shape, dtype):
        return torch.empty(self._shape(shape), dtype=to_torch_dtype(dtype), device=self.device)

    def zeros_like(self, value):
        return torch.zeros_like(value)

    def asnumpy(self, value):
        return value.detach().to('cpu').numpy()

    @staticmethod
    def numpy_dtype(dtype):
        return to_numpy_dtype(dtype)

    def ascontiguousarray(self, value):
        return value.contiguous()

    def broadcast_to(self, value, shape):
        return torch.broadcast_to(value, tuple(shape))

    # ---- 逐元素 / 归约 --------------------------------------------------
    def exp(self, value):
        return torch.exp(value)

    def abs(self, value):
        return torch.abs(value)

    def sqrt(self, value):
        return torch.sqrt(value)

    def sum(self, value, axis=None, dtype=None, keepdims=False):
        if axis is None:
            dim = None
        elif isinstance(axis, (tuple, list)):
            dim = tuple(int(item) for item in axis)
        else:
            dim = int(axis)
        return torch.sum(value, dim=dim, keepdim=bool(keepdims),
                         dtype=to_torch_dtype(dtype))

    def maximum(self, left, right):
        if not isinstance(right, torch.Tensor):
            right = torch.as_tensor(right, dtype=left.dtype, device=left.device)
        return torch.maximum(left, right)

    def where(self, condition, left, right):
        return torch.where(condition, left, right)

    def moveaxis(self, value, source, destination):
        return torch.movedim(value, source, destination)

    @staticmethod
    def _promote(tensors):
        """numpy 的 stack/cat 会做 dtype 提升，torch 不会——这里补上同一语义。"""
        dtype = tensors[0].dtype
        for tensor in tensors[1:]:
            if tensor.dtype != dtype:
                dtype = torch.promote_types(dtype, tensor.dtype)
        if any(tensor.dtype != dtype for tensor in tensors):
            tensors = [tensor.to(dtype) for tensor in tensors]
        return tensors

    def _tensors(self, values):
        tensors = [value if isinstance(value, torch.Tensor)
                   else torch.as_tensor(_host_array(value)) for value in values]
        return self._promote(tensors) if len(tensors) > 1 else tensors

    def concatenate(self, values, axis=0):
        return torch.cat(self._tensors(values), dim=axis)

    def stack(self, values, axis=0):
        return torch.stack(self._tensors(values), dim=axis)

    def einsum(self, specification, *operands):
        return torch.einsum(specification, *operands)

    def bincount(self, values, weights=None, minlength=0):
        if not isinstance(values, torch.Tensor):
            values = torch.as_tensor(np.asarray(values), device=self.device)
        if values.dtype not in (torch.int64, torch.int32):
            values = values.long()
        if weights is not None and not isinstance(weights, torch.Tensor):
            weights = self.asarray(weights)
        return torch.bincount(values, weights=weights, minlength=int(minlength))

    def fill(self, value, scalar):
        value.fill_(scalar)
        return value

    # ---- 资源钩子（与 cupy 同形；torch 下是 empty_cache / 空操作） --------
    def get_default_memory_pool(self):
        return _MemoryPool(self)

    def get_default_pinned_memory_pool(self):
        return _MemoryPool(self, pinned=True)

    # ---- eigh 分派 -------------------------------------------------------
    def _decide_eigh(self, batch, n):
        policy = self.eigh_policy
        mode = policy['mode']
        if mode == 'scipy':
            return 'scipy'
        if mode == 'torch_cpu':
            return 'torch_cpu'
        if mode == 'torch_gpu':
            return 'torch_gpu' if self.is_gpu else 'torch_cpu'
        if batch == 1 and n <= policy['single_max']:
            # 单个小矩阵 CPU 最快：LAPACK 的 syevd 比一次 kernel launch + 同步便宜得多。
            # 本机实测（RTX 4050，complex128）交叉点在 n≈96：n<=64 时 scipy 0.7–2.0ms、
            # torch/GPU 1.2–3.9ms；n>=96 时 torch/GPU 5.8ms、scipy 17.5ms。所以单矩阵
            # 很大时把 torch_eigh_single_max 压到 ~96（或开 single_autotune）即可。
            if policy['single_autotune']:
                return self._autotune(batch, n)
            return 'scipy'
        if self.is_gpu and batch >= policy['batch_gpu_min']:
            return 'torch_gpu'
        if policy['autotune'] and batch * n * n >= 64:
            return self._autotune(batch, n)
        return 'torch_gpu' if self.is_gpu else 'torch_cpu'

    def _autotune(self, batch, n):
        """其余规模实测择优：每个 (batch, n) 只测一次，结果缓存。"""
        key = (batch, n)
        if key in self._autotuned:
            return self._autotuned[key]
        candidates = ['torch_cpu'] + (['torch_gpu'] if self.is_gpu else [])
        if batch * n * n >= 4096:
            candidates.append('scipy')
        rng = np.random.default_rng(20261124)
        base = rng.normal(size=(batch, n, n)) + 1j * rng.normal(size=(batch, n, n))
        matrix = self.asarray(base, dtype=np.complex128)
        matrix = matrix + matrix.conj().swapaxes(-1, -2)
        best, best_time = None, float('inf')
        for candidate in candidates:
            try:
                self._run_eigh(matrix, candidate)          # 预热
                elapsed = _time_call(lambda: self._run_eigh(matrix, candidate), self._sync)
            except Exception:
                continue
            if elapsed < best_time:
                best, best_time = candidate, elapsed
        choice = best or ('torch_gpu' if self.is_gpu else 'torch_cpu')
        self._autotuned[key] = choice
        return choice

    def _sync(self):
        if self.is_gpu:
            torch.cuda.synchronize(self.device)

    @staticmethod
    def _scipy_eigh(batched):
        """scipy.linalg.eigh 只吃二维矩阵（本机 scipy 1.15 不接受批量入参）→ 逐矩阵循环。"""
        host = batched.detach().to('cpu').numpy()
        if host.shape[0] == 1:
            energies, vectors = scipy.linalg.eigh(host[0])
            return np.asarray(energies)[None], np.asarray(vectors)[None]
        count, size = host.shape[0], host.shape[1]
        energies = np.empty((count, size))
        vectors = np.empty((count, size, size), dtype=host.dtype)
        for index in range(count):
            energies[index], vectors[index] = scipy.linalg.eigh(host[index])
        return energies, vectors

    def _run_eigh(self, matrix, candidate):
        if candidate == 'scipy':
            return self._scipy_eigh(matrix)
        if candidate == 'torch_cpu':
            return torch.linalg.eigh(matrix.detach().to('cpu'))
        return torch.linalg.eigh(matrix)

    def eigh(self, matrix):
        """complex Hermitian 批量对角化，返回 ``(w, v)`` 普通元组。

        与 numpy/cupy 的 ``linalg.eigh`` 同形：二维入参返回 ``(n,)``/``(n, n)``，
        批量入参返回 ``(batch, n)``/``(batch, n, n)``。torch 的 ``eigh`` 返回
        namedtuple，这里统一拆成元组，调用点不依赖它的具体形状。
        """
        if not isinstance(matrix, torch.Tensor):
            matrix = self.asarray(matrix)
        was_2d = matrix.dim() == 2
        batched = matrix.unsqueeze(0) if was_2d else matrix
        batch, n = int(batched.shape[0]), int(batched.shape[1])
        self.eigh_calls += 1
        choice = self._eigh_choice.get((batch, n))
        if choice is None:
            choice = self._decide_eigh(batch, n)
            self._eigh_choice[(batch, n)] = choice
        real_dtype = to_torch_dtype(real_of(batched.dtype))
        with torch.no_grad():
            if choice == 'scipy':
                energies, vectors = self._scipy_eigh(batched)
                energies = torch.as_tensor(np.ascontiguousarray(energies),
                                           dtype=real_dtype, device=self.device)
                vectors = torch.as_tensor(np.ascontiguousarray(vectors),
                                          dtype=batched.dtype, device=self.device)
            elif choice == 'torch_cpu':
                result = torch.linalg.eigh(batched.detach().to('cpu'))
                energies = result.eigenvalues.to(self.device)
                vectors = result.eigenvectors.to(self.device)
            else:
                try:
                    result = torch.linalg.eigh(batched)
                except RuntimeError:
                    # 显存不足等：退到 CPU 的 torch，再搬回来（分派命中记为降级）。
                    result = torch.linalg.eigh(batched.detach().to('cpu'))
                    choice = 'torch_gpu->cpu'
                energies = result.eigenvalues.to(self.device)
                vectors = result.eigenvectors.to(self.device)
        self.eigh_hits[choice] = self.eigh_hits.get(choice, 0) + 1
        if was_2d:
            return energies[0], vectors[0]
        return energies, vectors

    def report(self):
        return dict(device=str(self.device), is_gpu=bool(self.is_gpu),
                    eigh_policy=dict(self.eigh_policy), eigh_calls=int(self.eigh_calls),
                    eigh_hits=dict(self.eigh_hits),
                    autotuned={str(key): value for key, value in self._autotuned.items()},
                    fft_calls=int(self.fft_calls))


def _time_call(function, sync, repeats=3):
    """秒；GPU 上先同步再计时，否则量到的只是 kernel launch 时间。"""
    sync()
    start = time.perf_counter()
    for _ in range(repeats):
        function()
    sync()
    return (time.perf_counter() - start) / repeats


# =====================================================================
# 4. 束缚谱路径：torch 侧算子包装
# =====================================================================
class HostOperator:
    """把 scipy 风格的 ``matvec`` 包装成 torch 可 ``@`` 的可调用对象。

    torch 没有 ``LinearOperator``：ARPACK / BiCGSTAB 仍留在 scipy（numpy 入出），
    这里只是“持有宿主 matvec 的可调用壳”，把 torch 张量在边界处转成宿主数组。
    """

    def __init__(self, backend, operator, torch_matvec=None):
        self.backend = backend
        self.operator = operator
        self.torch_matvec = torch_matvec
        self.dtype = np.dtype(operator.dtype)
        self.shape = tuple(operator.shape)

    def matvec(self, value):
        """宿主（numpy）入/出，供 scipy 求解器直接使用。"""
        if self.torch_matvec is not None:
            return self.backend.asnumpy(self.torch_matvec(self.backend.asarray(value)))
        return self.operator.matvec(np.asarray(value))

    def __matmul__(self, value):
        """torch 入/出，供 `_lanczos` 的 torch 递推使用。"""
        if self.torch_matvec is not None:
            return self.torch_matvec(value)
        host = np.asarray(self.backend.asnumpy(value))
        result = self.operator.matvec(host)
        return self.backend.asarray(result, dtype=None if np.iscomplexobj(result) else self.dtype)


def host_operator(backend, operator, torch_matvec=None):
    """``LinearOperator``/稀疏矩阵 → `HostOperator`；给不出 matvec 就明确报错。"""
    if isinstance(operator, HostOperator):
        return operator
    if getattr(operator, 'matvec', None) is None:
        raise TypeError('torch 后端需要带 matvec 的算符（torch 没有 LinearOperator 对应物）')
    return HostOperator(backend, operator, torch_matvec=torch_matvec)
