"""Lanczos estimates of spectral projector weights for Hermitian operators."""
import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.sparse import csr_matrix as scipy_csr_matrix, issparse


_CUDA_MIN_WORK = 50_000_000


def _cuda_operator(operator, probes, dtype, backend):
    if not issparse(operator):
        if backend == 'cuda':
            raise ValueError('CUDA 谱投影需要显式 SciPy 稀疏矩阵')
        return None
    try:
        import cupy as cp
        from cupyx.scipy.sparse import csr_matrix
    except (ImportError, OSError):
        if backend == 'cuda':
            raise RuntimeError('CUDA 谱投影需要可用的 CuPy') from None
        return None
    try:
        if cp.cuda.runtime.getDeviceCount() == 0:
            raise RuntimeError('CUDA 谱投影需要可用的 CUDA 设备')
        free, _ = cp.cuda.runtime.memGetInfo()
    except (cp.cuda.runtime.CUDARuntimeError, RuntimeError):
        if backend == 'cuda':
            raise
        return None

    matrix_dtype = np.complex128 if operator.dtype.kind == 'c' else np.float64
    matrix_bytes = (operator.nnz * (np.dtype(matrix_dtype).itemsize + 8)
                    + (operator.shape[0] + 1) * 8)
    workspace_bytes = probes.size * np.dtype(dtype).itemsize * 8
    if matrix_bytes + workspace_bytes > free * 0.7:
        if backend == 'cuda':
            raise MemoryError('CUDA 谱投影的稀疏矩阵和工作区超出显存预算')
        return None
    return cp, csr_matrix(scipy_csr_matrix(operator, dtype=matrix_dtype))


def _lanczos(operator, probes, steps, xp, check_cancel):
    norms = xp.linalg.norm(probes, axis=0)
    q = probes / xp.where(norms == 0, 1.0, norms)
    previous = xp.zeros_like(q)
    diagonal = xp.empty((steps, q.shape[1]), dtype=xp.float64)
    off_diagonal = xp.empty((steps - 1, q.shape[1]), dtype=xp.float64)
    beta = xp.zeros(q.shape[1], dtype=xp.float64)
    # For a real sparse H, apply H to the real and imaginary parts in one
    # sparse matrix product. No complex copy of the sparse matrix is needed.
    # `paired` 只对 cupy 稀疏矩阵有意义（一次实数稀疏乘法同时吃实/虚部）。
    # torch 后端没有这条捷径，且 torch 的 `.view` 语义不同，显式排除。
    paired = xp is not np and not getattr(xp, 'is_torch', False) and operator.dtype.kind != 'c' \
        and q.dtype.kind == 'c'
    for i in range(steps):
        if i % 16 == 0:
            check_cancel()
        if paired:
            real_q = xp.ascontiguousarray(q).view(xp.float64)
            w = xp.ascontiguousarray(operator @ real_q).view(xp.complex128)
        else:
            w = operator @ q
        w = w - previous * beta
        alpha = xp.sum(q.conj() * w, axis=0).real
        if xp is not np:
            # cupy 的 `.real` 是跨步视图，就地 scatter 会报 Out shape mismatched。
            alpha = xp.ascontiguousarray(alpha)
        w -= q * alpha
        diagonal[i] = alpha
        if i + 1 < steps:
            beta = xp.linalg.norm(w, axis=0)
            off_diagonal[i] = beta
            w /= xp.maximum(beta, 1e-100)
            previous, q = q, w
    if xp is not np:
        diagonal, off_diagonal, norms = (xp.asnumpy(a) for a in (diagonal, off_diagonal, norms))
    return diagonal, off_diagonal, norms**2


def _fixed_node_bounds(diagonal, off, threshold):
    """Pin a quadrature node at the cutoff to tighten a CDF bracket."""
    if len(diagonal) < 2:
        return 0., 1.
    pivot = threshold - diagonal[0]
    tiny = np.finfo(float).eps * max(1., abs(threshold), np.max(np.abs(diagonal)))
    for link, value in zip(off[:-1], diagonal[1:-1]):
        if abs(pivot) <= tiny:
            return 0., 1.
        pivot = threshold - value - link**2 / pivot
    if abs(pivot) <= tiny:
        return 0., 1.
    adjusted = diagonal.copy()
    adjusted[-1] = threshold - off[-1]**2 / pivot
    if not np.isfinite(adjusted[-1]):
        return 0., 1.
    energies, modes = eigh_tridiagonal(adjusted, off)
    index = np.argmin(np.abs(energies - threshold))
    if abs(energies[index] - threshold) > 32. * tiny:
        return 0., 1.
    weights = modes[0]**2
    return weights[:index].sum(), weights[:index + 1].sum()


def _cdf_bracket(diagonal, off, energies, masses, thresholds, *, next_link=None):
    indices = np.searchsorted(energies, thresholds)
    cumulative = np.r_[0., np.cumsum(masses)]
    lower = cumulative[np.maximum(indices - 1, 0)]
    upper = cumulative[np.minimum(indices + 1, len(diagonal))]
    if next_link is not None:
        # The last residual norm supplies another moment. The last
        # diagonal entry is fixed by the prescribed cutoff node.
        diagonal, off = np.r_[diagonal, 0.], np.r_[off, next_link]
    for i, threshold in enumerate(thresholds):
        lo, hi = _fixed_node_bounds(diagonal, off, threshold)
        lower[i] = max(lo, lower[i])
        upper[i] = min(hi, upper[i])
    return lower, upper


def estimate_projector(operator, vectors, orders, thresholds, check_cancel=lambda: None,
                       *, backend='cpu', return_bounds=False, debug=False):
    """Return normalized weights below each threshold, and squared probe norms.

    `vectors` has shape (dimension, n_probes). All requested quadrature orders
    reuse a single double-precision recurrence. CUDA is available for sparse
    matrices; other Hermitian matrix operators use the CPU. With return_bounds,
    also return the cumulative quadrature brackets in exact arithmetic.
    """
    if backend not in ('auto', 'cpu', 'cuda', 'torch', 'cupy'):
        raise ValueError('谱投影 backend 须为 auto、cpu、cuda、torch 或 cupy')
    vectors = np.asarray(vectors)
    orders = tuple(sorted(set(orders)))
    thresholds = np.asarray(thresholds, dtype=float)
    if (vectors.ndim != 2 or vectors.shape[1] == 0
            or operator.shape != (vectors.shape[0], vectors.shape[0])
            or not orders or any(not isinstance(i, (int, np.integer)) or i < 1 for i in orders)
            or thresholds.ndim != 1):
        raise ValueError('谱投影需要方形算符、列向量、正整数 Lanczos 阶数和一维阈值')
    steps = orders[-1]
    dtype = np.complex128 if (np.iscomplexobj(vectors)
                               or np.dtype(operator.dtype).kind == 'c') else np.float64
    use_cuda = (backend == 'cuda' or (backend == 'auto' and issparse(operator)
                and operator.nnz * vectors.shape[1] * steps >= _CUDA_MIN_WORK))
    check_cancel()
    if backend == 'cupy':
        # 算子已经是 cupy 原生的（`grid_bound_reduced.CupyInverse`）：整条 Lanczos
        # 递推留在显存里，向量只在入口搬一次。稀疏矩阵那条 CUDA 分支要求显式稀疏
        # 矩阵，本项目的光镊算符是基于 FFT 的，走不到它。
        from .grid_cupy import cupy as device_cupy

        xp = device_cupy()
        diagonal, off, norms_sq = _lanczos(
            operator, xp.asarray(vectors, dtype=dtype), steps, xp, check_cancel)
        device_operator = 'cupy'
    elif backend == 'torch':
        # Lanczos 递推在 torch 上跑；算符来自 scipy 的 LinearOperator，torch 没有
        # 对应物，用 grid_torch.HostOperator 这个可调用壳接上（内存只做一次转制）。
        from .grid_torch import HostOperator, TorchBackend, host_operator
        torch_xp = TorchBackend(dict(gpu=False))
        if getattr(operator, 'matvec', None) is not None:
            torch_operator = host_operator(torch_xp, operator)
        else:
            # 稀疏矩阵没有 `matvec`：乘一次就够，稀疏乘法留在 scipy 侧，只在
            # 边界把 torch 张量转成宿主数组（torch 没有 LinearOperator 对应物）。
            def torch_matvec(value, matrix=operator):
                return torch_xp.asarray(matrix @ torch_xp.asnumpy(value))
            torch_operator = HostOperator(torch_xp, operator, torch_matvec=torch_matvec)
        diagonal, off, norms_sq = _lanczos(
            torch_operator, torch_xp.asarray(vectors, dtype=dtype), steps,
            torch_xp, check_cancel)
        device_operator = 'torch'
    elif use_cuda:
        try:
            device_operator = _cuda_operator(operator, vectors, dtype, backend)
            if device_operator is not None:
                xp, matrix = device_operator
                diagonal, off, norms_sq = _lanczos(
                    matrix, xp.asarray(vectors, dtype=dtype), steps, xp, check_cancel)
        except MemoryError:
            if backend == 'cuda':
                raise
            device_operator = None
    else:
        device_operator = None
    if device_operator is None:
        diagonal, off, norms_sq = _lanczos(
            operator, vectors, steps, np, check_cancel)

    result = {}
    bounds = {}
    for order in orders:
        check_cancel()
        weights = np.zeros((len(thresholds), vectors.shape[1]))
        if return_bounds:
            lower = np.zeros_like(weights)
            upper = np.zeros_like(weights)
        for j in np.flatnonzero(norms_sq):
            d, b = diagonal[:order, j], off[:order-1, j]
            energies, modes = eigh_tridiagonal(d, b)
            if debug:
                print('[lanczos] order=%d threshold=%.12g energies=[%.6g, %.6g] '
                      'below=%d/%d mass_below=%.6g'
                      % (order, float(thresholds[0]), float(energies.min()),
                         float(energies.max()),
                         int((energies < thresholds[0]).sum()), len(energies),
                         float((modes[0] ** 2 * (energies < thresholds[0])).sum())),
                      flush=True)
            masses = modes[0] ** 2
            weights[:, j] = (masses * (energies < thresholds[:, None])).sum(axis=1)
            if return_bounds:
                # Markov–Stieltjes inequalities at the nodes that flank the threshold.
                lower[:, j], upper[:, j] = _cdf_bracket(d, b, energies, masses, thresholds)
        result[order] = weights
        if return_bounds:
            bounds[order] = lower, upper
    if return_bounds:
        return result, norms_sq, bounds
    return result, norms_sq
