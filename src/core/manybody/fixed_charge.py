"""Reusable exact Hamiltonian structure for fixed-occupation ED scans.

The basis is EL's sorted MSB occupation encoding. The site order, charge and
undirected edge set are fixed by compilation; complex hopping, density and
detuning values can change independently at each point (including through zero).
"""
from __future__ import annotations

from hashlib import sha256
from math import comb
import json

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator

from .channels import channel_spec, channel_indices
from .matrix_free import number_sector_basis
from .resources import budget_bytes

__all__ = ['compile_fixed_charge', 'FixedChargeED']


def _integer(name, value, low, high=None):
    if (isinstance(value, (bool, np.bool_)) or int(value) != value
            or value < low or (high is not None and value > high)):
        raise ValueError(f'{name} 越界或不是整数：{value}')
    return int(value)


def _number(value):
    z = complex(0 if value is None else value)
    if not np.isfinite(z):
        raise ValueError('Hamiltonian 系数必须有限')
    return z


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                             separators=(',', ':')).encode()).hexdigest()


def _normalize(calib, delta):
    atoms = calib['atoms']
    n = len(atoms)
    ids = tuple(a.get('id', i) for i, a in enumerate(atoms))
    ids = tuple(value.item() if isinstance(value, np.generic) else value for value in ids)
    if any(not isinstance(value, (str, int)) or isinstance(value, bool) for value in ids):
        raise ValueError('站点 id 必须是整数或字符串')
    if len(set(ids)) != n:
        raise ValueError('固定荷编译需要唯一的站点 id')
    if any(_number(a.get(k, 0)) != 0 for a in atoms for k in ('Omega_mhz', 'gamma_mhz')):
        raise ValueError('固定荷厄米 ED 要求 Omega=gamma=0')
    delta = np.array([a.get('delta_mhz', 0.) for a in atoms] if delta is None else delta,
                     dtype=float, copy=True)
    if delta.shape != (n,) or not np.isfinite(delta).all():
        raise ValueError('delta 须为有限、长度为 N 的数组')
    edges = {}
    for p in (calib.get('pairs') or ()):
        i = _integer('pair i', p['i'], 0, n - 1)
        j = _integer('pair j', p['j'], 0, n - 1)
        if i == j:
            raise ValueError('固定荷编译不接受未聚合的自镜像项')
        hop, density = _number(p.get('J', 0)), _number(p.get('V', 0))
        if density.imag or _number(p.get('A', 0)):
            raise ValueError('固定荷厄米 ED 要求 V 为实数且 A=0')
        edge = min(i, j), max(i, j)
        if edge in edges:
            raise ValueError(f'固定荷编译需要先合并平行键 {edge}')
        edges[edge] = (hop if i < j else hop.conjugate(), density.real)
    terms = calib.get('terms')
    if terms is not None:
        active = set()
        if any(j != 0 for j, _ in edges.values()):
            active.add('I2')
        if any(v != 0 for _, v in edges.values()):
            active.add('I1')
        if set(terms) != active:
            raise ValueError('calib 的 terms 与当前数值不一致；请更新或省略该字段')
    return ids, edges, delta


def compile_fixed_charge(calib, number, *, storage='auto', memory_budget_mb=None,
                         krylov_vectors=32, n_eigenpairs=2, copies=1, shared_structure=False):
    """Compile once for a fixed site order, particle number and set of pairs.

    Choose `csr` to reuse its sparsity pattern, `indexed` to cache only
    directed transition indices, or `matrix_free` to compute indices as
    needed. `auto` tries those in order within the supplied budget (MiB).
    The conservative estimate counts complex Krylov vectors and all
    simultaneous copies. Set `krylov_vectors` to at least the solver's ncv.
    When an edge's coefficient turns zero, keep the record in the pair list.
    """
    n = _integer('n_sites', len(calib['atoms']), 1, 63)
    number = _integer('number', number, 0, n)
    copies = _integer('copies', copies, 1)
    krylov_vectors = _integer('krylov_vectors', krylov_vectors, 1)
    n_eigenpairs = _integer('n_eigenpairs', n_eigenpairs, 1)
    ids, edges, _ = _normalize(calib, None)
    dim = comb(n, number)
    per_edge = comb(n - 2, number - 1) if 0 < number < n else 0
    nnz = dim + 2 * len(edges) * per_edge
    index_bytes = 4 if max(dim, nnz) <= np.iinfo(np.int32).max else 8

    # Keep the basis builder's transient combinations, bit table and per-edge
    # work arrays in the estimate, not just the final sparse matrices.
    basis_peak = 48 * sum(comb(n, k) for k in range(min(number, n - number) + 1))
    structure = (8 + n) * dim
    matvec_peak = 48 * dim
    solve = 16 * dim * (2 * min(dim, krylov_vectors) + min(dim, n_eigenpairs) + 8)
    indexed = index_bytes * (nnz - dim)
    csr = index_bytes * (2 * nnz + dim + 1)
    estimates = {
        'matrix_free': copies * max(basis_peak, structure + matvec_peak + solve),
        'indexed': copies * max(basis_peak, structure + indexed + matvec_peak + solve),
        'csr': copies * max(basis_peak, structure + csr + 6 * index_bytes * dim,
                            structure + csr + (16 + (0 if shared_structure else index_bytes)) * nnz + solve),
    }
    if storage not in ('auto', *estimates):
        raise ValueError('storage 必须为 auto/csr/indexed/matrix_free')
    cap = budget_bytes(memory_budget_mb)
    if storage == 'auto':
        storage = next((name for name in ('csr', 'indexed', 'matrix_free')
                        if cap is None or estimates[name] <= cap), 'matrix_free')
    if cap is not None and estimates[storage] > cap:
        raise MemoryError(f'{storage} 固定荷 ED 预计需要 {estimates[storage]/2**20:.2f} MiB'
                          f'（维度 {dim}，含求解空间与 {copies} 份并发副本），超过预算')
    return FixedChargeED(n, number, ids, tuple(sorted(edges)), storage,
                         estimates, per_edge, nnz, index_bytes, shared_structure)


class FixedChargeED:
    def __init__(self, n, number, ids, edges, storage, estimates, per_edge, nnz, index_bytes, shared_structure):
        self.basis = number_sector_basis(n, number)
        self.basis.flags.writeable = False
        self.dim, self.n, self.number, self.nnz = len(self.basis), n, number, nnz
        self.site_ids, self.edges, self.storage = ids, edges, storage
        self.estimated_peak_bytes = estimates[storage]
        self.storage_estimates = estimates.copy()
        self.structure_fingerprint = _digest(('el.fixed_charge.msb.v1', n, number, ids, edges))
        self._index_dtype = np.int32 if index_bytes == 4 else np.int64
        self._shared_structure = shared_structure
        self._per_edge = per_edge
        self._bits = np.empty((n, self.dim), np.int8)
        for i, bit in enumerate(self._bits):
            bit[:] = (self.basis >> (n - 1 - i)) & 1
        # Obtain positive J channels from the canonical numerical declaration.
        template = dict(atoms=[{}] * n,
                        pairs=[dict(i=i, j=j, J=1.0) for i, j in edges])
        self._channels = channel_spec(template).channels[1::2] if per_edge else ()
        self._transitions = None
        if storage == 'indexed':
            self._transitions = tuple(self._indices(ch) for ch in self._channels)
        if storage == 'csr':
            self._compile_csr()

    def _indices(self, channel):
        return channel_indices(channel, self.basis, self._bits, dtype=self._index_dtype)

    def _compile_csr(self):
        dim = self.dim
        counts = np.ones(dim, dtype=self._index_dtype)
        for channel in self._channels:
            rows, cols = self._indices(channel)
            counts[rows] += 1
            counts[cols] += 1
        self._rowptr = np.empty(dim + 1, self._index_dtype)
        self._rowptr[0] = 0
        np.cumsum(counts, out=self._rowptr[1:])
        cursor = self._rowptr[:-1].copy()
        self._col = np.empty(self.nnz, self._index_dtype)
        self._slot = np.empty(self.nnz, self._index_dtype)
        self._col[cursor] = np.arange(dim, dtype=self._index_dtype)
        self._slot[:dim] = cursor
        cursor += 1
        offset = dim
        for channel in self._channels:
            rows, cols = self._indices(channel)
            size = len(rows)
            for dest, source in ((rows, cols), (cols, rows)):
                slots = cursor[dest]
                self._slot[offset:offset+size] = slots
                self._col[slots] = source
                cursor[dest] += 1
                offset += size
        self._col.flags.writeable = self._rowptr.flags.writeable = False

    def _coefficients(self, calib, delta):
        ids, edges, delta = _normalize(calib, delta)
        if ids != self.site_ids or edges.keys() != set(self.edges):
            raise ValueError('站点身份、顺序或键集合改变；请重新编译固定荷结构')
        values = [edges[edge] for edge in self.edges]
        return delta, values

    def fingerprints(self, calib, delta=None):
        """Keep geometry provenance separate from structure and coefficients."""
        detuning, values = self._coefficients(calib, delta)
        geometry = [None if a.get('pos') is None else np.asarray(a['pos'], float).tolist()
                    for a in calib['atoms']]
        geometry = [geometry, calib.get('geometry_fingerprint')]
        return dict(structure=self.structure_fingerprint, geometry=_digest(geometry),
                    coefficients=_digest([detuning.tolist(),
                                          [(j.real, j.imag, v) for j, v in values]]))

    def hamiltonian(self, calib, delta=None):
        """Bind a new immutable numerical snapshot, as CSR or LinearOperator."""
        detuning, values = self._coefficients(calib, delta)
        hops = np.array([j for j, _ in values], complex)
        dtype = np.dtype(np.complex128 if np.any(hops.imag) else np.float64)
        if dtype == np.float64:
            hops = hops.real
        density = [dict(i=i, j=j, V=v) for (i, j), (_, v) in zip(self.edges, values)]
        spec = channel_spec(dict(atoms=calib['atoms'], pairs=density), delta=detuning)
        diagonal = spec.diagonal(self._bits, dtype)
        dim = self.dim
        if self.storage == 'csr':
            data = np.empty(self.nnz, dtype)
            data[self._slot[:dim]] = diagonal
            size = self._per_edge
            if size:
                for k, hop in enumerate(hops):
                    start = dim + 2 * k * size
                    data[self._slot[start:start + size]] = hop
                    data[self._slot[start + size:start + 2 * size]] = np.conjugate(hop)
            # Shared buffers are consumed by numerical kernels as read-only.
            indices, indptr = self._col, self._rowptr
            if not self._shared_structure:
                indices, indptr = indices.copy(), indptr.copy()
            return csr_matrix((data, indices, indptr), shape=(dim, dim))

        def matvec(v):
            v = np.asarray(v).reshape(-1)
            out = diagonal * v
            indices = (self._transitions if self._transitions is not None
                       else map(self._indices, self._channels))
            for hop, (rows, cols) in zip(hops, indices):
                if hop:
                    out[rows] += hop * v[cols]
                    out[cols] += np.conjugate(hop) * v[rows]
            return out

        return LinearOperator((dim, dim), matvec=matvec, rmatvec=matvec, dtype=dtype)
