# -*- coding: utf-8 -*-
"""远失谐通道的逐格点 Schur 消去（opt-in）。

背景
----
束缚谱投影读出把 ``(H - sigma)`` 的移位逆交给 Lanczos。原始实现把**全部**连通
通道都留在 Krylov 系统里，于是每次求解都要搬运 ``dim`` 个通道的三维正弦变换。
但在真实光镊里绝大多数通道是**远失谐**的（840 nm 阱下 5P 内态离目标 20–27 THz，
光子 −1 阶再远 357 THz），而耦合只有 GHz 量级。

消去依据
--------
把通道按 ``|diagonal - sigma|`` 分成 *near*（留在系统里）与 *far*（消去）两组。
far 块的哈密顿量是 ``D_f + T_f + V_ff``，其中

* ``D_f`` 与位置**无关**（只是内态能量 + 光子阶），
* ``T_f``（动能，正弦基对角）与 ``V_ff = profile(r)·A_f + conj(profile)·A_f†``
  相对 ``D_f`` 都是 ``O(耦合/失谐)`` 的极小量。

丢掉 ``T_f`` 与 ``V_ff`` 后 far 块的格林函数是**常量对角** ``1/D_f``，于是
Schur 补

    H_eff = D_n + V_nn - V_nf D_f^-1 V_nf†

里 ``V_nf[i,f] = profile(r)·A[i,f] + conj(profile(r))·conj(A[f,i])`` 的两次位置
因子相乘只剩 ``|profile(r)|²``、``profile(r)²``、``conj(profile(r))²`` 三种标量
系数，可以**逐格点解析**地作用（三个预先算好的 ``near×near`` 复矩阵 + 标量乘）。

于是 Krylov 系统从 ``dim`` 个通道缩到 ``near`` 个通道，且不再有嵌套 GMRES：
``basis="sine"`` 时迭代放在正弦基里，动能/对角是纯乘法、预条件子是精确的块对角
逆，每次 matvec 只花一对 3D 正弦变换。

注意 ``A`` 在本引擎里只存“上行”半边（``A[high,low] ≠ 0``、``A[low,high] == 0``），
两个方向的矩阵元都必须进 ``V_nf``，否则光移会整段丢掉。

所有入口只在 ``inverse_mode="schur_far"`` 时启用；缺省路径一个字节都不变。
"""
import numpy as np
from scipy import fft
from scipy.sparse.linalg import LinearOperator, bicgstab

#: far 通道的判据：``|diagonal - sigma| >= FAR_SPLIT * max(耦合尺度, 动能上限)``。
FAR_SPLIT = 32.0
#: 单层 Krylov 的最大迭代数。
FAR_MAXITER = 400


def split_channels(diagonal, scale, sigma, primary_dim, ratio=FAR_SPLIT, kinetic_max=0.0):
    """把主块之后的通道分成 near / far；返回 ``(near, far, 阈值, 最大忽略比)``。

    ``near`` 保持 ``[0, primary_dim)`` 在前（``BoundSpectrum.columns[:p]`` 必须还是
    主块）。

    判据是 ``|D_f| >= ratio * max(耦合尺度, 动能上限)``：远端被忽略的是
    ``T_f``（动能，正弦基对角）与 ``V_ff``（远块内部耦合）。**动能上限必须进
    判据**——只看耦合尺度会把「失谐只有几十倍耦合、但动能与失谐同量级」的通道
    误判成远通道（10×10×12 玩具上就是这样）。
    """
    diagonal = np.asarray(diagonal, dtype=float)
    reference = max(float(scale), float(kinetic_max), 0.0)
    threshold = float(ratio) * max(reference, 1e-12)
    distance = np.abs(diagonal - float(sigma))
    far = np.flatnonzero((distance >= threshold) & (np.arange(len(distance)) >= primary_dim))
    rest = np.setdiff1d(np.arange(len(distance)), far)
    near = np.r_[np.arange(primary_dim), rest[rest >= primary_dim]]
    neglected = float(reference / distance[far].min()) if len(far) else 0.0
    return near, far, threshold, neglected


def far_potential(raising, near, far, diagonal, sigma):
    """``-V_nf D_f^-1 V_nf†`` 的三个系数矩阵（near×near）。

    返回 ``(ma, mb, mc)``，分别乘 ``|profile|²``、``profile²``、``conj(profile)²``：

        V_eff = ma·|p|² + mb·p² + mc·conj(p)²
    """
    if not len(far):
        zeros = np.zeros((len(near), len(near)), complex)
        return zeros, zeros, zeros
    inv = 1.0 / (np.asarray(diagonal, float)[far] - float(sigma))
    a = np.asarray(raising)
    up = a[np.ix_(near, far)]              # u[i,f] = A[i,f]
    down = a[np.ix_(far, near)].conj().T   # c[i,f] = conj(A[f,i])
    u2 = (up * inv[None, :]) @ up.conj().T          # Σ u·inv·conj(u)
    c2 = (down * inv[None, :]) @ down.conj().T      # Σ c·inv·conj(c)
    u1 = (up * inv[None, :]) @ down.conj().T        # Σ u·inv·conj(c)
    return -(u2 + c2), -u1, -u1.conj().T


class CupyInverse:
    """cupy 上的移位逆：cupy 张量进/出，供 ``_lanczos`` 的 cupy 递推直接用。"""

    def __init__(self, matvec, shape, dtype=complex):
        self._matvec = matvec
        self.shape = tuple(shape)
        self.dtype = np.dtype(dtype)
        self.is_cupy = True

    def matvec(self, value):
        # Lanczos 用列向量（N,1）调用，而内部 solve 返回展平的 (N,)；
        # 形状必须还原，否则 `(N,1)` 与 `(N,)` 会广播出 (N,N)。
        out = self._matvec(value)
        return out.reshape(value.shape) if getattr(out, 'shape', None) != value.shape else out

    __call__ = matvec

    def __matmul__(self, value):
        return self.matvec(value)


def negated(inverse):
    """``v ↦ -inverse(v)``：负数把``sigma < E < 0``映到 1/sigma 以下的特征值。"""
    return CupyInverse(lambda value: -inverse(value), inverse.shape, inverse.dtype)


def reduced_inverse(shape, kinetic, diagonal, raising, profile, phase, near, far,
                    sigma, rtol, check_cancel=lambda: None, fft_workers=None,
                    maxiter=FAR_MAXITER, basis='sine', backend='numpy'):
    """在 near 通道上装配 ``(H-sigma)`` 的移位逆。

    ``basis="sine"``（缺省）：内部把迭代放在**正弦基**里，动能/对角项是纯乘法
    （不花变换）、预条件子 ``1/free`` 是精确的块对角逆；每次 matvec 只剩一对 3D
    正弦变换。``basis="lab"`` 保留实验室系的旧写法，便于 A/B 对比。

    ``backend="cupy"`` 把整条迭代搬到 GPU（DST-I 与 CG 都在 cupy 上，
    见 `grid_cupy`），返回的对象只吃 cupy 张量。

    返回 ``(inverse, counters, info)``。
    """
    near = np.asarray(near, dtype=int)
    n_dim = len(near)
    size = int(np.prod(shape))
    diag_n = np.asarray(diagonal, float)[near]
    if len(far):
        ma, mb, mc = far_potential(raising, near, far, diagonal, sigma)
    else:
        ma = mb = mc = np.zeros((n_dim, n_dim), complex)
    a_nn = np.asarray(raising)[np.ix_(near, near)]
    shape_in = (*shape, n_dim)

    use_cupy = str(backend or 'numpy').strip().lower() == 'cupy'
    if use_cupy:
        from .grid_cupy import cg, cupy as get_cupy, dstn as cupy_dstn, \
            idstn as cupy_idstn

        cp = get_cupy()
        to_b, from_b = cupy_dstn, cupy_idstn
        xp = cp
        free_x = cp.asarray(kinetic[..., None] + diag_n - float(sigma))
        inv_free = 1.0 / free_x
        ma, mb, mc = (cp.asarray(matrix) for matrix in (ma, mb, mc))
        a_nn = cp.asarray(a_nn)
        minus_nn = a_nn.conj().T
        phase = None if phase is None else cp.asarray(phase)
        profile = cp.asarray(profile)
        square = profile * profile.conj()
        square_c = profile * profile
        square_a = profile.conj() * profile.conj()
        zero = cp.zeros_like(square)
        secular = bool(cp.abs(ma).any() or cp.abs(mb).any() or cp.abs(mc).any())
        sa, sb, sc = (square, square_c, square_a) if secular else (zero, zero, zero)
        solver = 'cg'
    else:
        to_b = lambda value: fft.dstn(value, type=1, norm='ortho', axes=(0, 1, 2),
                                      workers=fft_workers)
        from_b = lambda value: fft.idstn(value, type=1, norm='ortho', axes=(0, 1, 2),
                                         workers=fft_workers)
        xp = np
        free_x = kinetic[..., None] + diag_n - float(sigma)
        inv_free = 1.0 / free_x
        minus_nn = a_nn.conj().T
        profile = np.asarray(profile)
        square = profile * profile.conj()
        square_c = profile * profile
        square_a = profile.conj() * profile.conj()
        zero = np.zeros_like(square)
        secular = bool(np.abs(ma).any() or np.abs(mb).any() or np.abs(mc).any())
        sa, sb, sc = (square, square_c, square_a) if secular else (zero, zero, zero)
        solver = 'bicgstab'

    counters = {'iterations': 0, 'applications': 0}

    def potential(value):
        local = profile * (value @ a_nn.T) + profile.conj() * (value @ minus_nn.T)
        if secular:
            local = local + (sa * (value @ ma.T) + sb * (value @ mb.T)
                             + sc * (value @ mc.T))
        return local

    if basis == 'sine':
        # u = to_sine(phase · v)：动能/对角在正弦基是纯乘法，势场逐格点靠一对变换。
        def apply(flat):
            u = flat.reshape(shape_in)
            value = from_b(u)
            lab = value if phase is None else phase.conj() * value
            pot = potential(lab)
            out = to_b(pot if phase is None else phase * pot)
            return (free_x * u + out).ravel()
    else:
        def apply(flat):
            value = flat.reshape(shape_in)
            free_part = from_b(free_x * to_b(value if phase is None else phase * value))
            if phase is not None:
                free_part = phase.conj() * free_part
            return (free_part + potential(value)).ravel()

    def boundary_in(flat):
        """实验室系 → 迭代内部基。"""
        if basis != 'sine':
            return flat
        value = flat.reshape(shape_in)
        return to_b(value if phase is None else phase * value).ravel()

    def boundary_out(flat):
        if basis != 'sine':
            return flat
        value = from_b(flat.reshape(shape_in))
        return (value if phase is None else phase.conj() * value).ravel()

    def solve(flat):
        counter = {'n': 0}
        rhs = boundary_in(flat)
        if solver == 'cg':
            solution, iterations, _ = cg(apply, rhs, lambda value: inv_free.ravel() * value,
                                         rtol, maxiter, check_cancel,
                                         watch=lambda _: counter.__setitem__('n',
                                                                            counter['n'] + 1))
        else:
            def watch(_):
                counter['n'] += 1

            operator = LinearOperator((size * n_dim, size * n_dim), matvec=apply,
                                      dtype=complex)
            pre = LinearOperator((size * n_dim, size * n_dim), dtype=complex,
                                 matvec=lambda value: inv_free.ravel() * value)
            solution, status = bicgstab(operator, rhs, M=pre, rtol=rtol, atol=0.0,
                                        maxiter=maxiter, callback=watch)
            if status != 0:
                raise RuntimeError(
                    'grid 束缚态远通道 Schur 逆未收敛（bicgstab 状态 %s，已迭代 %d；'
                    '远/近通道判据可能过松，请提高 dynamic.external.far_split）'
                    % (status, counter['n']))
            iterations = counter['n']
        counters['applications'] += 1
        counters['iterations'] += iterations
        return boundary_out(solution)

    info = dict(near_channels=int(n_dim), far_channels=int(len(far)),
                free_positive=bool((free_x > 0.0).all()), basis=basis,
                solver=solver, backend=str(backend or 'numpy'), counters=counters)
    if use_cupy:
        return CupyInverse(solve, (size * n_dim, size * n_dim)), counters, info
    return (LinearOperator((size * n_dim, size * n_dim), matvec=solve, dtype=complex),
            counters, info)
