# -*- coding: utf-8 -*-
"""cupy 上的 DST-I 与 Hermitian CG（束缚谱读出的 GPU 后端）。

cupyx.scipy.fft **没有** DST-I（只有 DST-II/III），cupyx.scipy.sparse.linalg
也没有 BiCGSTAB，所以这两件都得自己写：

* ``dstn``：长度 n 的 DST-I（``norm='ortho'``）= 奇延拓到 2(n+1) 后做 FFT，
  ``DST[k] = i·F[k]/sqrt(2(n+1))``；逐轴做（一次只延拓一条轴，显存 2× 而不是 8×）。
* ``cg``：规约算子 ``H-sigma`` 是 Hermitian 正定（sigma 在最低束缚能之下），
  用共轭梯度比 BiCGSTAB 少一组向量、也不需要复数内积的非对称处理。

与 numpy/scipy 路径逐位对拍见 ``selfcheck`` 段（脚本外调用）。
"""
import numpy as np

_CUPY = None


def cupy():
    """惰性导入 cupy；不可用时抛 RuntimeError（缺省路径永不触碰）。"""
    global _CUPY
    if _CUPY is None:
        import cupy

        _CUPY = cupy
    return _CUPY


def dstn(value, axes=(0, 1, 2)):
    """DST-I（``norm='ortho'``）沿 ``axes``，cupy 张量进/出。"""
    cp = cupy()
    axes = tuple(axes)
    sizes = [int(value.shape[axis]) for axis in axes]
    out = value
    for axis in axes:
        zero = cp.zeros_like(cp.take(out, [0], axis=axis))
        tail = -cp.flip(out, axis=axis)
        extended = cp.concatenate([zero, out, zero, tail], axis=axis)
        spectrum = cp.fft.fft(extended, axis=axis)
        index = [slice(None)] * spectrum.ndim
        size = int(out.shape[axis])
        index[axis] = slice(1, size + 1)
        out = spectrum[tuple(index)]
        out = out * (1j / np.sqrt(2.0 * (size + 1)))
    return out


def idstn(value, axes=(0, 1, 2)):
    """DST-I 自逆（矩阵对称正交），所以逆变换就是它自己。"""
    return dstn(value, axes)


def cg(apply, rhs, precondition, rtol, maxiter, check_cancel=lambda: None, watch=None):
    """共轭梯度：解 ``apply(x) = rhs``，``precondition`` 是 M⁻¹ 的作用。"""
    cp = cupy()
    x = cp.zeros_like(rhs)
    r = rhs.copy()
    z = precondition(r)
    rho = cp.real(cp.vdot(r, z))
    norm = float(cp.linalg.norm(rhs))
    if norm == 0.0:
        return x, 0, 0
    p = z
    for iteration in range(1, maxiter + 1):
        if watch is not None:
            watch(iteration)
        check_cancel()
        product = apply(p)
        curvature = cp.real(cp.vdot(p, product))
        if curvature <= 0.0:
            raise RuntimeError('grid 束缚态远通道 CG 失去正定性（%r）；远/近通道判据过松？'
                               % (float(curvature),))
        step = rho / curvature
        x = x + step * p
        r = r - step * product
        if float(cp.linalg.norm(r)) <= rtol * norm:
            return x, iteration, 0
        z = precondition(r)
        rho_new = cp.real(cp.vdot(r, z))
        p = z + (rho_new / rho) * p
        rho = rho_new
    return x, maxiter, maxiter
