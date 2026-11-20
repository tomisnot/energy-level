"""Translation symmetry for finite occupation-basis models (generic core).

A single cyclic translation generator is used; non-cyclic quotient groups are
rejected with a clear error instead of being approximated.  The cell/site map
is explicit: no physical model constants live in this module.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from math import lcm

import numpy as np

try:  # scipy is optional for the light (rows/cols/data) projection path
    import scipy.sparse as sp
except Exception:  # pragma: no cover
    sp = None

from .matrix_free import number_sector_basis

__all__ = ['TranslationSymmetry', 'SpectrumOptions', 'translation_generator',
           'cell_translation_perm', 'translation_permutation',
           'supercell_representatives', 'validate_partition']

def _as_int_matrix(C, name='C'):
    a = np.asarray(C)
    if a.shape != (2, 2):
        raise ValueError('%s 必须是 2x2 超胞周期矩阵' % name)
    if not np.all(np.isfinite(a)) or not np.all(np.rint(a) == a):
        raise ValueError('%s 必须只含整数' % name)
    return a.astype(np.int64)


def supercell_representatives(C):
    """返回商群 Z^2 / C Z^2 的整数代表元。

    参数 ``C`` 为 2x2 整数周期矩阵；返回的每个代表元 ``r`` 满足
    ``r @ inv(C) ∈ [0,1)^2``，个数等于 ``round(|det C|)``。
    """
    C = _as_int_matrix(C)
    nc = int(round(abs(np.linalg.det(C))))
    if nc < 1:
        raise ValueError('超胞周期矩阵退化：det C = 0')
    inv = np.linalg.inv(C.astype(float))
    limit = int(np.max(np.abs(C)) * 3 + 3)
    pts = []
    for x, y in itertools.product(range(-limit, limit + 1), repeat=2):
        frac = np.array([x, y], float) @ inv
        if np.all(frac >= -1e-9) and np.all(frac < 1 - 1e-9):
            pts.append((x, y))
    if len(pts) != nc:
        raise ValueError('超胞代表元数目 %d ≠ |det C|=%d' % (len(pts), nc))
    return np.asarray(pts, dtype=np.int64)


def _cell_keys(C):
    C = _as_int_matrix(C)
    inv = np.linalg.inv(C.astype(float))
    reps = supercell_representatives(C)
    keys = {tuple(np.round((r @ inv) % 1.0, 9) % 1.0): i for i, r in enumerate(reps)}
    return reps, inv, keys


def translation_generator(C, candidates=None):
    """找一个能生成整个有限平移群的单生成元 ``g``。

    返回整数向量 ``g``，其阶（在 Z^2/CZ^2 中）为 ``|det C|``。若该商群不是
    循环群（例如 C = 3I 时 Z3×Z3），则抛出 ``ValueError``；本模块的投影器
    仅适用于循环商群；非循环商群会明确拒绝，而不是近似。
    """
    C = _as_int_matrix(C)
    nc = int(round(abs(np.linalg.det(C))))
    inv = np.linalg.inv(C.astype(float))
    if candidates is None:
        candidates = [(1, 0), (0, 1), (1, 1), (1, -1), (2, 1),
                      (-1, 1), (1, 2), (2, -1), (-1, 2), (1, -2)]
    for raw in candidates:
        g = np.asarray(raw, dtype=np.int64).reshape(-1)
        if g.size != 2:
            continue
        ok = True
        for k in range(1, nc):
            f = (g * k) @ inv
            if np.max(np.abs(f - np.rint(f))) < 1e-9:
                ok = False
                break
        if ok:
            return g
    raise ValueError('该超胞的平移商群不是循环群，不支持单生成元动量投影')


def cell_translation_perm(C, generator=None):
    """返回 ``(cp, reps, invC, keys)``：``cp[c]`` 是晶胞 ``c`` 平移后的晶胞号。"""
    C = _as_int_matrix(C)
    reps, invC, keys = _cell_keys(C)
    g = (translation_generator(C) if generator is None
         else np.asarray(generator, dtype=np.int64).reshape(-1))
    if g.size != 2:
        raise ValueError('generator 必须是长度 2 的整数向量')
    cp = np.array([keys[tuple(np.round(((r + g) @ invC) % 1.0, 9) % 1.0)]
                   for r in reps], dtype=np.int64)
    if sorted(cp.tolist()) != list(range(len(reps))):
        raise ValueError('给出的 generator 不是合法平移生成元')
    return cp, reps, invC, keys


def translation_permutation(basis, n, C, *, generator=None, site_map=None):
    """构造全空间基上的平移置换 perm。

    site_map 是形状 (n, 2) 的显式 (cell, sub) 映射。省略时按
    nc = |det C| 推断每胞等量的连续站点；非均匀映射必须显式给出。

    约定 translated[a] 是 basis[a] 平移后的 int64 码，
    perm[a] = searchsorted(basis, translated[a])，因此
    (T psi)[perm[a]] = psi[a]。
    """
    basis = np.asarray(basis, dtype=np.int64)
    n = int(n)
    if basis.ndim != 1 or not 1 <= n <= 63:
        raise ValueError('basis / n 不合法')
    cp, _, _, _ = cell_translation_perm(C, generator)
    nc = len(cp)
    if site_map is None:
        if n % nc:
            raise ValueError('站点数 n 必须能被晶胞数 nc 整除；否则请给 site_map')
        n_sub = n // nc
        site_map = np.column_stack((np.arange(n, dtype=np.int64) // n_sub,
                                    np.arange(n, dtype=np.int64) % n_sub))
    else:
        site_map = np.asarray(site_map, dtype=np.int64)
        if site_map.shape != (n, 2):
            raise ValueError('site_map 必须是 (n, 2) 的 (cell, sub) 映射')
    cells, subs = site_map[:, 0], site_map[:, 1]
    if np.any(cells < 0) or np.any(cells >= nc) or np.any(subs < 0):
        raise ValueError('site_map 的 cell/sub 越界')
    index = {(int(cell), int(sub)): i for i, (cell, sub) in enumerate(site_map)}
    try:
        site = np.array([index[int(cp[cell]), int(sub)]
                         for cell, sub in site_map], dtype=np.int64)
    except KeyError as exc:
        raise ValueError('平移后的晶胞/子站点不在给定映射中') from exc
    return _occupation_permutation(basis, site)


def _occupation_permutation(basis, site):
    n = len(site)
    if len(basis) == 0 or np.any(basis < 0) or (n < 63 and np.any(basis >= (1 << n))):
        raise ValueError('basis 必须为非空有效位编码')
    if np.any(basis[1:] <= basis[:-1]):
        raise ValueError('basis 必须无重复并按 MSB 位编码升序排列')
    if not np.array_equal(np.sort(site), np.arange(n)):
        raise ValueError('平移后的站点映射不是 0..n-1 的置换')
    translated = np.zeros(len(basis), dtype=np.int64)
    for i, j in enumerate(site):
        translated |= ((basis >> (n - 1 - i)) & 1) << (n - 1 - j)
    perm = np.searchsorted(basis, translated)
    if np.any(perm >= len(basis)) or not np.array_equal(basis[perm], translated):
        raise ValueError('平移后的码不在给定基中：基与超胞/粒子数不相容')
    return perm.astype(np.int64)


def validate_partition(dims, total_dim):
    """校验各动量块维数之和等于总维数，并返回机器可读判据。"""
    d = np.asarray(dims, dtype=np.int64).reshape(-1)
    total = int(total_dim)
    if np.any(d <= 0):
        raise ValueError('动量块维数必须为正')
    return dict(dims=d.tolist(), total_dim=total, block_sum=int(d.sum()),
                sum_matches=bool(d.sum() == total),
                error=int(d.sum()) - total)


@dataclass(frozen=True)
class SpectrumOptions:
    """One option object for a momentum-block spectral solve."""

    k: int | None = None
    ncv: int | None = None
    memory_budget_mb: float | None = None
    symmetry_tol: float = 1e-10


class TranslationSymmetry:
    """循环平移群的动量扇区、投影器与分块工具。

    参数
    ----
    basis : 固定粒子数扇区的有序 int64 码（``number_sector_basis`` 的返回）。
    n     : 站点数。
    cell_matrix : 2x2 整数超胞周期矩阵；``det`` 的绝对值即晶胞数 nc。
    site_map : 可选 (n,2) 的 (cell, sub) 映射；省略时按 nc 等分推断。
    generator : 可选单生成元；默认自动寻找。
    """

    def __init__(self, basis, *, n, cell_matrix, site_map=None, generator=None):
        self.basis = np.asarray(basis, dtype=np.int64)
        self.n = int(n)
        self.C = _as_int_matrix(cell_matrix)
        self.nc = int(round(abs(np.linalg.det(self.C))))
        self.site_map = site_map
        self.n_sub = int(n // self.nc) if n % self.nc == 0 else None
        self.generator = (np.asarray(generator, dtype=np.int64).reshape(-1).copy()
                          if generator is not None
                          else translation_generator(self.C))
        if self.generator.size != 2:
            raise ValueError('generator 必须长度 2')
        self.cell_perm, _, self.invC, self.keys = cell_translation_perm(
            self.C, self.generator)
        self.perm = translation_permutation(self.basis, self.n, self.C,
                                            generator=self.generator,
                                            site_map=site_map)
        self.gauge = 'periodic'
        self._build_orbits()

    @classmethod
    def from_site_permutation(cls, basis, permutation, *, period=None, gauge='periodic'):
        """Use an explicit cyclic generator (old site i maps to permutation[i]).

        Supply H in a gauge where this permutation represents translation.
        For twisted boundaries this is normally the uniform vector potential
        gauge. Restore the original gauge before making Berry links.
        """
        raw = np.asarray(permutation)
        if raw.ndim != 1 or not 1 <= len(raw) <= 63 or raw.dtype.kind not in 'iu':
            raise ValueError('permutation 必须为整数站点置换')
        site = raw.astype(np.int64)
        if not np.array_equal(np.sort(site), np.arange(len(site))):
            raise ValueError('permutation 必须为整数站点置换')
        if period is not None and (isinstance(period, (bool, np.bool_))
                                    or int(period) != period or int(period) < 1):
            raise ValueError('period 必须是正整数')
        remaining = set(range(len(site)))
        actual_period = 1
        while remaining:
            j = min(remaining)
            length = 0
            while j in remaining:
                remaining.remove(j)
                j = int(site[j])
                length += 1
            actual_period = lcm(actual_period, length)
        if period is not None and int(period) != actual_period:
            raise ValueError(f'声明的 period {period} 与置换阶 {actual_period} 不一致')
        self = cls.__new__(cls)
        self.basis = np.asarray(basis, np.int64)
        if self.basis.ndim != 1:
            raise ValueError('basis 必须是一维')
        self.n, self.nc, self.gauge = len(site), actual_period, str(gauge)
        self.C, self.site_map, self.n_sub = None, None, None
        self.generator = site.copy()
        self.perm = _occupation_permutation(self.basis, site)
        self._build_orbits()
        return self

    def _build_orbits(self):
        self.inverse_perm = np.argsort(self.perm)

        visited = np.zeros(len(self.basis), dtype=bool)
        orbits = []
        for a in range(len(self.basis)):
            if visited[a]:
                continue
            orbit = []
            j = a
            while not visited[j]:
                visited[j] = True
                orbit.append(j)
                j = int(self.perm[j])
            if j != a:
                raise AssertionError('平移轨道不闭合')
            L = len(orbit)
            if self.nc % L:
                raise AssertionError('轨道长度 %d 不整除 nc=%d' % (L, self.nc))
            orbits.append(np.asarray(orbit, dtype=np.int64))
        self.orbits = orbits
        self.orbit_lengths = {int(k): sum(len(o) == k for o in orbits)
                              for k in sorted({len(o) for o in orbits})}

        self.dims = []
        self.representatives = []
        self.row_weights = []
        self._arrays = [None] * self.nc
        self._sparse = [None] * self.nc
        for m in range(self.nc):
            selected = [o for o in orbits if (m * len(o)) % self.nc == 0]
            self.dims.append(len(selected))
            self.representatives.append(np.array([int(o[0]) for o in selected],
                                                 dtype=np.int64))
            self.row_weights.append(np.array([np.sqrt(float(len(o))) for o in selected]))
        self.partition = validate_partition(self.dims, len(self.basis))
        if not self.partition['sum_matches']:
            raise AssertionError('动量块维数之和与总维数不符')

    @property
    def sector_rows(self):
        return [self.sector_arrays(m)[0] for m in range(self.nc)]

    @classmethod
    def from_sector(cls, n, ne, C, **kwargs):
        """从 ``(站点数, 粒子数)`` 直接构造（内部调用 ``number_sector_basis``）。"""
        return cls(number_sector_basis(n, ne), n=n, cell_matrix=C, **kwargs)

    # -- 轻量投影数组（不物化 scipy 稀疏矩阵） -----------------------------
    def sector_arrays(self, m, *, cache=True):
        """返回扇区 ``m`` 的 ``(rows, cols, data)``，满足 P[rows, cols] = data。"""
        m = int(m)
        if not 0 <= m < self.nc:
            raise IndexError('动量扇区越界')
        cached = self._arrays[m]
        if cached is not None:
            return cached
        selected = [o for o in self.orbits if (m * len(o)) % self.nc == 0]
        if selected:
            lengths = np.array([len(o) for o in selected], dtype=np.int64)
            rows = np.concatenate(selected)
            cols = np.repeat(np.arange(len(selected), dtype=np.int64), lengths)
            data = np.concatenate([
                np.exp(2j * np.pi * m * np.arange(int(L)) / self.nc) / np.sqrt(L)
                for L in lengths])
        else:
            rows = np.zeros(0, np.int64)
            cols = np.zeros(0, np.int64)
            data = np.zeros(0, complex)
        out = (rows, cols, data)
        if cache:
            self._arrays[m] = out
        return out

    def projector(self, m, *, cache=True):
        """物化扇区 ``m`` 的稀疏投影矩阵 ``P_m``（列正交，``P_m† P_m = I``）。"""
        if sp is None:
            raise RuntimeError('需要 scipy 才能物化稀疏投影矩阵')
        m = int(m)
        if not 0 <= m < self.nc:
            raise IndexError('动量扇区越界')
        if self._sparse[m] is not None:
            return self._sparse[m]
        rows, cols, data = self.sector_arrays(m, cache=cache)
        p = sp.csr_matrix((data, (rows, cols)), shape=(len(self.basis), self.dims[m]))
        if cache:
            self._sparse[m] = p
        return p

    # -- 分解 / 重建 ------------------------------------------------------
    def project_to_block(self, psi, m):
        """``c = P_m† psi``：把全空间态矢投影到扇区 ``m`` 的系数向量。

        ``psi`` 可为单列或多列；单列输入返回一维系数，多列返回 ``(dim_m, n_col)``。
        """
        psi = np.asarray(psi, complex)
        single = psi.ndim == 1
        if single:
            psi = psi[:, None]
        if psi.ndim != 2 or psi.shape[0] != len(self.basis):
            raise ValueError('psi 维度与基不一致')
        rows, cols, data = self.sector_arrays(m)
        c = np.zeros((self.dims[m], psi.shape[1]), complex)
        np.add.at(c, cols, data.conj()[:, None] * psi[rows])
        return c[:, 0] if single else c

    def reconstruct_block(self, coeff, m):
        """``psi_m = P_m c``：把扇区系数还原成全空间态矢（支持多列）。"""
        coeff = np.asarray(coeff, complex)
        single = coeff.ndim == 1
        if single:
            coeff = coeff[:, None]
        if coeff.ndim != 2 or coeff.shape[0] != self.dims[m]:
            raise ValueError('coeff 维度与扇区维数不一致')
        rows, cols, data = self.sector_arrays(m)
        out = np.zeros((len(self.basis), coeff.shape[1]), complex)
        np.add.at(out, rows, data[:, None] * coeff[cols])
        return out[:, 0] if single else out

    def decompose(self, psi, n_states=None):
        """把一列或多列全空间本征矢按动量分解，返回每个扇区的权重与主导动量。

        ``weights[m, j] = ||P_m† psi_j||²``；由于投影器完备正交，
        每一列权重之和等于该列的模方（归一化态则约等于 1）。
        """
        psi = np.asarray(psi, complex)
        single = psi.ndim == 1
        if single:
            psi = psi[:, None]
        if psi.shape[0] != len(self.basis):
            raise ValueError('psi 维度与基不一致')
        if n_states is not None:
            psi = psi[:, :int(n_states)]
        weights = np.empty((self.nc, psi.shape[1]), float)
        coeffs = []
        for m in range(self.nc):
            c = self.project_to_block(psi, m)  # (dim_m, n_states)
            coeffs.append(c[:, 0] if single else c)
            weights[m] = np.sum(np.abs(c) ** 2, axis=0)
        dominant = np.argmax(weights, axis=0)
        return dict(weights=weights, dominant=dominant,
                    weights_sum=weights.sum(axis=0), coeffs=coeffs,
                    dims=list(self.dims), convention='T eigenvalue = exp(-2j*pi*m/nc)')

    def check_translation_eigenstate(self, coeff, m, tol=1e-9):
        """检验 ``P_m c`` 是平移算符本征态，返回本征值与残差。

        约定 ``T |s_a> = |s_{perm[a]}>``，于是 ``(T psi)[a] = psi[perm⁻¹(a)]``；
        该实现的动量 m 对应本征值 ``exp(-2j*pi*m/nc)``。
        """
        psi = self.reconstruct_block(coeff, m)
        shifted = psi[self.inverse_perm]           # = T psi
        lam = np.exp(-2j * np.pi * m / self.nc)
        residual = float(np.linalg.norm(shifted - lam * psi))
        return dict(momentum=int(m), eigenvalue=complex(lam),
                    residual=residual, ok=bool(residual < tol))

    def commutator_max(self, H, *, rows_per_block=4096):
        """Exact entrywise max of T† H T - H, without copying the full H."""
        dim = len(self.basis)
        if rows_per_block < 1:
            raise ValueError('rows_per_block 必须为正整数')
        if H.shape != (dim, dim):
            raise ValueError('H 维度与平移基不一致')
        sparse = sp.issparse(H)
        if sparse:
            H = H.tocsr()
        elif not isinstance(H, np.ndarray):
            raise TypeError('精确平移对称检查需要 CSR 或稠密 Hamiltonian')
        residual = 0.
        for lo in range(0, dim, rows_per_block):
            hi = min(dim, lo + rows_per_block)
            if sparse:
                moved = H[self.perm[lo:hi]].tocsr()
                moved = sp.csr_matrix((moved.data, self.inverse_perm[moved.indices],
                                       moved.indptr), shape=moved.shape)
                diff = (moved - H[lo:hi]).data
            else:
                diff = H[np.ix_(self.perm[lo:hi], self.perm)] - H[lo:hi]
            block_max = float(np.max(np.abs(diff), initial=0.))
            if not np.isfinite(block_max):
                return float('inf')
            residual = max(residual, block_max)
        return residual

    def block_spectrum(self, H, m, options=None):
        """求 H 的动量块谱；指定少量 k 时保留稀疏，且先验证平移对称。

        All algorithm knobs are grouped in SpectrumOptions, so new solver
        controls do not add another keyword to this method.
        """
        from .resources import require_workspace
        options = SpectrumOptions() if options is None else options
        if not isinstance(options, SpectrumOptions):
            raise TypeError('options 必须是 SpectrumOptions')
        k = options.k
        symmetry_tol = options.symmetry_tol
        memory_budget_mb = options.memory_budget_mb
        ncv = options.ncv
        if not 0 <= m < self.nc:
            raise IndexError('动量扇区越界')
        if symmetry_tol < 0 or not np.isfinite(symmetry_tol):
            raise ValueError('symmetry_tol 必须是有限非负数')
        comm = self.commutator_max(H)
        if not np.isfinite(comm) or comm > symmetry_tol:
            raise ValueError(f'H 在 {self.gauge} 规范中不具备声明的平移对称'
                             f'（{comm:.3g}）；请改用完整固定荷扇区')
        rep = self.representatives[m]
        dim = len(rep)
        if not dim:
            return np.empty(0)
        if k is not None and (isinstance(k, (bool, np.bool_)) or int(k) != k or int(k) < 1):
            raise ValueError('k 必须为正整数')
        sparse = sp.issparse(H) and k is not None and int(k) < dim - 1
        if sparse:
            H = H.tocsr()
            nc = min(dim, max(2 * int(k) + 1, 20)) if ncv is None else int(ncv)
            if (ncv is not None and nc != ncv) or not int(k) + 1 < nc <= dim:
                raise ValueError('动量块求解要求 k + 1 < ncv <= dim')
            projection = 64 * len(self.basis)
            max_entries = int(np.sum(H.indptr[rep + 1] - H.indptr[rep]))
            solve = 16 * dim * (2 * nc + int(k) + 8)
            require_workspace(projection + 56 * max_entries + solve,
                              memory_budget_mb, '动量块投影与 Krylov 求解')
        else:
            require_workspace(4 * 16 * dim**2, memory_budget_mb, '动量块稠密谱')
        Pm = self.projector(m, cache=memory_budget_mb is None)
        B = H[rep, :] @ Pm
        if sp.issparse(B):
            B = B.tocsr()
            B.data *= np.repeat(self.row_weights[m], np.diff(B.indptr))
            if sparse:
                from scipy.sparse.linalg import eigsh

                return np.sort(eigsh(B, k=int(k), which='SA', ncv=nc,
                                     return_eigenvectors=False))
            B = B.toarray()
        else:
            B = np.asarray(B, complex) * self.row_weights[m][None, :]
        w = np.linalg.eigvalsh(B)
        if k is not None:
            w = w[:int(k)]
        return w

    def validate(self, H=None, full_eigenvalues=None, tol=1e-8):
        """汇总结构校验：置换、轨道闭合、投影正交、维数和、（可选）谱一致性。"""
        D = len(self.basis)
        perm_ok = bool(np.array_equal(np.sort(self.perm), np.arange(D)))
        orth_err = 0.0
        for m in range(self.nc):
            P = self.projector(m)
            G = P.conj().T @ P - sp.eye(self.dims[m])
            orth_err = max(orth_err, float(np.max(np.abs(G.data), initial=0.)))
        out = dict(total_dim=D, dims=list(self.dims),
                   block_sum=int(np.sum(self.dims)),
                   sum_matches=bool(np.sum(self.dims) == D),
                   perm_is_permutation=perm_ok,
                   orbit_lengths=dict(self.orbit_lengths),
                   generator=self.generator.tolist(),
                   max_projector_orthogonality_error=orth_err)
        if H is not None:
            z = np.arange(D, dtype=complex)  # 确定性伪随机探针
            z = np.exp(1j * (z * 0.6180339887498949))
            comm = np.linalg.norm(H @ z[self.inverse_perm] - (H @ z)[self.inverse_perm])
            out['translation_commutator_error'] = float(comm)
            out['commutes'] = bool(comm < tol)
        if full_eigenvalues is not None:
            blocks = np.concatenate([self.block_spectrum(H, m) for m in range(self.nc)])
            blocks.sort()
            err = float(np.max(np.abs(blocks - np.sort(np.asarray(full_eigenvalues)))))
            out['block_vs_full_spectrum_error'] = err
            out['spectrum_matches'] = bool(err < tol)
        return out


