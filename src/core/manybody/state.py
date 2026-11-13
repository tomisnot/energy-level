# -*- coding: utf-8 -*-
"""Generic local two-level state specifications shared by ED and MPS.

The representation is deliberately model-independent: a product state is a
list of normalized local vectors in the local basis ``(|g>, |r>)``.  A vortex
is just one possible choice of their phases; the solver does not know about
that interpretation.

``mps_tensors_from_spec`` is the **single** bridge from the compact psi0 grammar
to finite-MPS tensors (product states, ``['sup', …]`` sums of product states, and
explicit ``2**N`` vectors).  Every MPS-like backend consumes it, so "what psi0
means" has one implementation; the canonical-form/storage convention is shared
by the TeNPy path and the dense CPU path.
"""
import os
from pathlib import Path

import numpy as np

#: Explicit full-space vectors are materialized at most up to this N (2**16
#: amplitudes).  Both directions (MPS -> vector and vector -> MPS) use it, so
#: the limit cannot drift between the two.
MAX_VECTOR_N = 16


def make_mps_state(psi, order, charge_sector=None):
    """An independent finite TeNPy MPS plus its atom/basis metadata.

    This is a Python RunSpec payload, not a JSON object.  Use the HDF5
    checkpoint helpers when transporting it between processes or sessions.
    """
    snapshot = psi.copy()
    if snapshot.L > 1:
        snapshot.canonical_form(renormalize=False, cutoff=0.)
    # 收敛/正交化后的优化器态可能带 1e-1 量级的范数偏差（v5 D8）。返回的原生态
    # 必须是可当态矢用的归一态：偏差超出数值容差就在**副本**上重新归一，
    # 不动调用方的优化器状态。
    norm2 = float(np.real(snapshot.overlap(snapshot)))
    if not np.isfinite(norm2) or norm2 <= 0.0:
        raise ValueError('make_mps_state：态零范数或非有限（不会静默丢弃）')
    if abs(norm2 - 1.0) > 1e-8:
        # TeNPy 的 renormalize=True 只把范数变化记进 .norm，**不重置**为 1；
        # 必须显式 .norm=1.0，重叠才会是 1。
        snapshot.canonical_form(renormalize=True, cutoff=0.)
        snapshot.norm = 1.0
    state = dict(kind='mps', backend='tenpy', version=1, psi=snapshot,
                 order=list(map(int, order)), local_basis=['g', 'r'],
                 charge_sector=charge_sector)
    validate_mps_state(state, len(order))
    return state


def _reorder_atom_to_mps(vec, order):
    n = len(order)
    order = [int(a) for a in order]
    out = np.empty(1 << n, complex)
    for atom_idx in range(1 << n):
        mps_idx = 0
        for atom in order:                       # order = atom -> MPS position
            mps_idx = (mps_idx << 1) | ((atom_idx >> (n - 1 - atom)) & 1)
        out[atom_idx] = vec[mps_idx]
    return out


def mps_state_to_vector(state, n, *, max_n=None):
    """Materialize a finite native MPS state in the atom-order full basis.

    Only for spectrum/ED handoff at small N; this is an explicit 2^N
    materialization, never a silent fallback for large systems.

    Sites with charge conservation permute the local basis internally
    (Site.perm).  The materialized array is put back into the (g, r) order used
    by every other engine; otherwise a charged MPS would hand ED a bit-flipped
    vector with no error (measured: |rgg> materialized as |grr>).
    """
    n = int(n)
    max_n = MAX_VECTOR_N if max_n is None else int(max_n)
    if n > int(max_n):
        raise ValueError('原生 MPS 转全空间向量上限为 N=%d（当前 %d）；'
                         '改用模式串/sup 初态语法、或换成原生 MPS 接续、'
                         '或缩小体系' % (max_n, n))
    if not isinstance(state, dict) or state.get('kind') != 'mps':
        raise ValueError('state 必须是 kind=mps 的原生态')
    order = list(map(int, state.get('order') or []))
    if sorted(order) != list(range(n)):
        raise ValueError('MPS state.order 必须是原子下标的完整排列')
    backend = state.get('backend')
    if backend == 'tenpy':
        validate_mps_state(state, n)
        theta = state['psi'].get_theta(0, n)
        arr = np.asarray(theta.to_ndarray(), complex)
        # TeNPy 的 theta 还把两端的平凡虚拟腿带在前面/后面（形状 (1,2,…,2,1)）；
        # 按腿标签把物理腿挪到最前，后面的 reshape 才是 site0-MSB。
        labels = [str(x) for x in theta.get_leg_labels()]
        physical = ['p%d' % i for i in range(n)]
        if all(label in labels for label in physical):
            axes = [labels.index(label) for label in physical]
            arr = np.transpose(arr, axes + [k for k in range(arr.ndim)
                                            if k not in axes])
        for i, site in enumerate(state['psi'].sites):
            perm = np.asarray(getattr(site, 'perm', np.arange(site.dim)), int)
            inverse = np.argsort(perm)
            if not np.array_equal(inverse, np.arange(perm.size)):
                arr = np.take(arr, inverse, axis=i)
        vec = arr.reshape(-1)
    elif backend == 'tdvp-dense':
        from .tdvp_dense import _load_dense_state
        mps = _load_dense_state(state, n, order)
        vec = np.asarray(mps.to_dense(), complex) * float(mps.norm)
    else:
        raise ValueError('不支持把 backend=%r 的原生态转为全空间向量' % (backend,))
    if vec.size != (1 << n):
        raise ValueError('原生态物化维度 %d ≠ 2^N=%d' % (vec.size, 1 << n))
    vec = _reorder_atom_to_mps(vec, order)
    norm = float(np.linalg.norm(vec))
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError('原生态物化后零范数/非有限')
    return vec / norm


def validate_mps_state(state, n):
    if state.get('backend') != 'tenpy' or state.get('version') != 1:
        raise ValueError('CPU MPS state 需要 backend=tenpy, version=1')
    from tenpy.networks.mps import MPS
    psi = state.get('psi')
    if not isinstance(psi, MPS) or psi.bc != 'finite' or psi.L != n:
        raise ValueError('state.psi 必须是相同站点数的有限 TeNPy MPS')
    if sorted(state.get('order', [])) != list(range(n)):
        raise ValueError('MPS state.order 必须是原子下标的完整排列')
    if state.get('local_basis') != ['g', 'r'] or any(s.dim != 2 for s in psi.sites):
        raise ValueError('MPS state 的局部基必须是 g/r 二能级')
    norm = float(np.real(psi.overlap(psi)))
    if not np.isfinite(norm) or abs(norm-1.) > 1e-8:
        raise ValueError('MPS state 必须归一；不会静默丢弃算符作用态的范数')


def save_mps_checkpoint(state, path):
    """Persist a trusted local finite MPS with charge and ordering metadata."""
    from tenpy.tools import hdf5_io
    validate_mps_state(state, len(state.get('order', [])))
    hdf5_io.save(state, str(path))


def load_mps_checkpoint(path):
    """Read a locally produced TeNPy HDF5 checkpoint; no basis conversion."""
    from tenpy.tools import hdf5_io
    state = hdf5_io.load(str(path))
    validate_mps_state(state, len(state.get('order', [])))
    return state


def _scalar(x):
    if isinstance(x, (list, tuple)) and len(x) == 2:
        return complex(float(x[0]), float(x[1]))
    return complex(x)


def state_vector(spec, n, basis_indices=None):
    """Materialize a normalized state directly in the declared MSB basis.

    Patterns and product states never allocate a full 2**N intermediate when
    a projected basis is supplied. Initial weight outside the basis is an
    error, rather than an implicit physical projection/renormalization.
    """
    from .basis import basis_bits
    n = int(n)
    basis = (np.arange(1 << n, dtype=np.int64) if basis_indices is None
             else np.asarray(basis_indices, np.int64))
    projected = basis_indices is not None
    if isinstance(spec, np.ndarray):
        full = np.asarray(spec, complex)
        if full.shape != (1 << n,):
            raise ValueError('初态向量形状必须是 (2**N,)；受限态需携带完整基身份')
        norm = np.linalg.norm(full)
        vec = full[basis] / norm if norm > 0 else full[basis]
    elif isinstance(spec, (list, tuple)) and spec and isinstance(spec[0], str) and spec[0] == 'sup':
        vec = np.zeros(len(basis), complex)
        for component in spec[1]:
            if (isinstance(component, (list, tuple)) and len(component) == 2
                    and not isinstance(component[0], (list, tuple, dict))):
                pattern, amplitude = component
                vec += _scalar(amplitude) * state_vector(pattern, n, basis_indices)
            else:
                vec += state_vector(component, n, basis_indices)
        norm = np.linalg.norm(vec)
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError('多体初态零范数或包含非有限数值')
        return vec / norm
    elif isinstance(spec, (int, np.integer)) and not isinstance(spec, bool):
        if not 0 <= int(spec) < (1 << n):
            raise ValueError('多体初态索引越界')
        vec = (basis == int(spec)).astype(complex)
    elif (isinstance(spec, (list, tuple)) and len(spec) == (1 << n)
          and not (len(spec) == n and all(isinstance(x, (str, int, np.integer)) for x in spec))):
        return state_vector(np.asarray(spec, complex), n, basis_indices)
    else:
        vectors = product_vectors(spec, n)
        if vectors is None:
            raise ValueError('ground 初态必须由求解器从当前 Hamiltonian 准备')
        bits = basis_bits(n, basis)
        vec = np.ones(len(basis), complex)
        for i, local in enumerate(vectors):
            vec *= np.asarray(local)[bits[i]]
    norm = float(np.linalg.norm(vec))
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError('多体初态零范数或不在受限子空间')
    if projected and abs(norm - 1.) > 1e-10:
        raise ValueError('初态含受限子空间之外的幅度；不会静默投影')
    return vec / norm


def _local_vector(x):
    if isinstance(x, str):
        if x == 'g': return np.array([1., 0.], complex)
        if x == 'r': return np.array([0., 1.], complex)
        raise ValueError('局部二能级态字符串只接受 g 或 r')
    if isinstance(x, (int, np.integer)) and not isinstance(x, bool):
        if int(x) not in (0, 1): raise ValueError('局部二能级态索引只接受 0 或 1')
        return np.eye(2, dtype=complex)[:, int(x)]
    a = np.asarray([_scalar(v) for v in x], complex) if hasattr(x, '__len__') else None
    if a is None or a.shape != (2,):
        raise ValueError('局部态必须是 [a_g, a_r]，形状为 (2,)')
    norm = float(np.linalg.norm(a))
    if not np.isfinite(norm) or norm <= 0.0: raise ValueError('局部态不能是零向量或含非有限数值')
    return a / norm


def product_vectors(spec, n):
    """Return local vectors or ``None`` for the special ``ground`` spec."""
    if spec is None:
        return [np.array([1., 0.], complex) for _ in range(int(n))]
    if isinstance(spec, (int, np.integer)) and not isinstance(spec, bool):
        if not 0 <= int(spec) < (1 << int(n)):
            raise ValueError('多体初态索引越界')
        return [_local_vector((int(spec) >> (int(n)-1-i)) & 1) for i in range(int(n))]
    if isinstance(spec, str):
        if spec == 'ground': return None
        s = spec.replace('|', '').replace('>', '').replace(' ', '')
        if len(s) != int(n) or any(c not in 'gr' for c in s):
            raise ValueError('模式串须由长度为 N 的 g/r 组成')
        return [_local_vector(c) for c in s]
    if isinstance(spec, dict):
        kind = spec.get('kind', 'product')
        if kind != 'product':
            raise ValueError('未知乘积态 kind=%r；请使用 kind=product + amplitudes' % kind)
        raw = spec.get('amplitudes', spec.get('local_states'))
        if raw is None:
            raise ValueError('product 初态需要 amplitudes 或 local_states')
        spec = raw
    if isinstance(spec, (list, tuple)) and len(spec) == int(n):
        # Strings/integers are the legacy pattern form; arrays are general
        # local superpositions.
        return [_local_vector(x) for x in spec]
    raise ValueError('无法解析多体乘积初态')


def product_vector(spec, n):
    vecs = product_vectors(spec, n)
    if vecs is None: return None
    out = np.array([1. + 0j])
    for a in vecs:
        out = np.kron(out, a)
    return out


def validate_product_spec(spec, n):
    """Validate without materializing the (2^N) vector."""
    if isinstance(spec, str) and spec == 'ground': return
    product_vectors(spec, n)


def validate_psi_spec(spec, n):
    """Validate a general RunSpec initial-state description without 2**N allocation.

    This mirrors the public ED grammar (patterns, indices, product states and
    ``['sup', ...]``) but deliberately does not construct a Hilbert-space
    vector.  The execution backend still performs the final dimension check
    when it actually needs the state.
    """
    n = int(n)
    dim = 1 << n
    if spec is None or (isinstance(spec, str) and spec == 'ground'):
        return
    if isinstance(spec, np.ndarray):
        # 任意态矢（Python API 用；如脉冲后 exp(-iεO)|0⟩）。与 state_vector 同一
        # 口径：必须是**全空间** (2^N,)，投影基由执行层按 basis_indices 处理。
        if spec.shape != (dim,):
            raise ValueError('多体初态向量形状须是 (2**N,) = (%d,)，收到 %r'
                             % (dim, spec.shape))
        if not np.isfinite(spec).all() or np.linalg.norm(spec) <= 0:
            raise ValueError('多体初态向量零范数或含非有限数值')
        return
    if isinstance(spec, (int, np.integer)) and not isinstance(spec, bool):
        if not 0 <= int(spec) < dim:
            raise ValueError('多体初态索引 %d 越界（dim=%d）' % (int(spec), dim))
        return
    if isinstance(spec, str):
        s = spec.replace('|', '').replace('>', '').replace(' ', '')
        if len(s) != n or any(c not in 'gr' for c in s):
            raise ValueError('模式串须由长度为 N 的 g/r 组成')
        return
    if isinstance(spec, dict):
        if spec.get('kind') == 'mps':
            if spec.get('backend') == 'tenpy':
                validate_mps_state(spec, n)
            else:
                tensors = [np.asarray(t) for t in spec.get('tensors', [])]
                order = spec.get('order', list(range(n)))
                if (len(tensors) != n or sorted(order) != list(range(n))
                        or any(t.ndim != 3 or t.shape[1] != 2 for t in tensors)
                        or tensors[0].shape[0] != 1 or tensors[-1].shape[2] != 1
                        or any(a.shape[2] != b.shape[0] for a,b in zip(tensors,tensors[1:]))
                        or any(not np.isfinite(t).all() for t in tensors)):
                    raise ValueError('MPS tensors/order 不合法')
            return
        if spec.get('kind') in ('peps', 'tensor_network'):
            ts = spec.get('tensors')
            if not isinstance(ts, (list, tuple)) or len(ts) != n:
                raise ValueError('PEPS 初态 tensors 数量必须等于原子数')
            return
        validate_product_spec(spec, n)
        return
    if isinstance(spec, np.ndarray):
        if spec.ndim != 1 or spec.shape != (dim,):
            raise ValueError('多体初态向量形状应 (%d,)，得 %s' % (dim, spec.shape))
        if not np.isfinite(np.asarray(spec, complex)).all() or np.linalg.norm(np.asarray(spec, complex)) <= 0:
            raise ValueError('多体初态零范数')
        return
    if isinstance(spec, (list, tuple)):
        if spec and isinstance(spec[0], str) and spec[0] == 'sup':
            comps = spec[1] if len(spec) > 1 else []
            if not isinstance(comps, (list, tuple)):
                raise ValueError("多体叠加初态的第二项须是分量列表")
            for comp in comps:
                if (isinstance(comp, (list, tuple)) and len(comp) == 2
                        and not isinstance(comp[0], (list, tuple, dict))):
                    validate_psi_spec(comp[0], n)
                    _scalar(comp[1])
                else:
                    validate_psi_spec(comp, n)
            return
        if len(spec) == n:
            # A list of local vectors is the generic product-state form.
            if all(isinstance(x, (str, int, np.integer)) and not isinstance(x, bool)
                   for x in spec):
                for x in spec:
                    _local_vector(x)
                return
            if any(hasattr(x, '__len__') for x in spec):
                validate_product_spec(spec, n)
                return
        if len(spec) == dim:
            v = np.asarray(spec, complex)
            if not np.isfinite(v).all() or np.linalg.norm(v) <= 0:
                raise ValueError('多体初态零范数')
            return
    raise ValueError('无法解析多体初态 psi0=%r' % (spec,))


def initial_sigma_z(spec, n, *, max_mps_n=16, max_vector_n=18):
    """初态的逐格点 ⟨σᶻᵢ⟩（g=+1，r=−1），不要求直积态。

    乘积态/索引/模式串按局部态直接算，不分配 2^N；叠加态、任意全空间态矢先物
    化成向量再算局域期望；有限 MPS 仅在 ``n <= max_mps_n`` 时物化，任意态矢
    仅在 ``n <= max_vector_n`` 时物化，否则返回 ``None``（调用方应显示"不可用"，
    不要编造）。``ground`` 需要求解器先算基态，这里同样返回 ``None``。
    """
    n = int(n)
    if n <= 0:
        return None
    if spec is None:
        return np.ones(n, dtype=float)
    if isinstance(spec, str) and spec == 'ground':
        return None
    # 乘积态/模式串/索引/局部直积：局部期望即可，避免 2^N。
    try:
        vectors = product_vectors(spec, n)
    except (ValueError, TypeError):
        vectors = None
    if vectors is not None:
        return np.array([abs(v[0]) ** 2 - abs(v[1]) ** 2 for v in vectors], float)
    # 非直积态要物化才能取局域期望；展示层有明确 N 上限，避免把一次运行
    # 的 2^N 向量再复制成 N×2^N 的位矩阵。
    if n > max_vector_n:
        return None
    # 原生 MPS 只在明确的小 N 上限内物化；大 MPS 的局域期望留给执行层。
    if isinstance(spec, dict) and spec.get('kind') == 'mps':
        try:
            vec = mps_state_to_vector(spec, n, max_n=max_mps_n)
        except (ValueError, TypeError):
            return None
        basis = np.arange(1 << n, dtype=np.int64)
    else:
        try:
            vec = state_vector(spec, n)
        except (ValueError, TypeError):
            return None
        basis = np.arange(1 << n, dtype=np.int64)
    from .basis import basis_bits
    bits = np.asarray(basis_bits(n, basis), dtype=np.int8)
    probs = np.abs(vec) ** 2
    return (1.0 - 2.0 * bits) @ probs


# =====================================================================
# 初态编译：紧凑语法 -> 有限 MPS 张量（唯一实现，三种后端共用）
# =====================================================================
# 存储约定与 TeNPy 一致：stored B_i = S_i**fL * A_i * S_{i+1}**fR。
# 本模块只产出 A-form（fL=1, fR=0，即左正则张量 = S_i Γ_i——注意不是 S_i 乘左正则 A）
# 与 S（长度 n+1，S[0]=S[n]=[1]），
# 因此 get_B('B') 得到 A_i S_{i+1}、get_theta(1,1) 得到 S_i A_i S_{i+1}。

def _svd_step(mat, chi_max, truncerr):
    """一次 SVD + 截断 -> (U, s, Vh, keep, kept_fraction)。

    截断判据与 tdvp-dense 的 truncerr 同口径（相对最大奇异值的幅度阈值），
    这样初态截断与演化截断不会用两套语义。
    """
    U, s, Vh = np.linalg.svd(mat, full_matrices=False)
    if s.size == 0:
        raise ValueError('初态张量在 SVD 处没有奇异值（零矩阵）')
    threshold = max(float(truncerr or 0.0) * float(s[0]), 1e-15)
    keep = int(np.sum(s > threshold))
    keep = max(1, min(int(chi_max) if chi_max else int(s.size), keep, int(s.size)))
    total = float(np.sum(s ** 2))
    kept = 1.0 if total <= 0.0 else float(np.sum(s[:keep] ** 2)) / total
    return U[:, :keep], s[:keep], Vh[:keep, :], int(keep), float(kept)


def product_terms(spec, n):
    """psi0 语法 -> [(系数, 原子序的局部 2-向量列表), …]（sup 递归展开）。

    接受：None / 模式串 / 产物态索引 / {kind:'product'} / 逐点局部态列表 /
    ['sup', [[分量, 振幅], …]]（分量可以是上述任意乘积态形式，嵌套 sup 也允许）。
    **不接受**全空间态矢作 sup 分量——那不是乘积态，给不出正确的直和。
    """
    n = int(n)
    if isinstance(spec, np.ndarray):
        raise ValueError('全空间态矢不能作 sup 的分量（不是乘积态）；'
                         '请直接作 psi0，或改写成乘积态/模式串分量')
    if (isinstance(spec, (list, tuple)) and spec
            and isinstance(spec[0], str) and spec[0] == 'sup'):
        comps = spec[1] if len(spec) > 1 else []
        if not isinstance(comps, (list, tuple)) or not comps:
            raise ValueError("sup 初态需要非空分量列表 ['sup', [[分量, 振幅], …]]")
        out = []
        for item in comps:
            if (isinstance(item, (list, tuple)) and len(item) == 2
                    and not isinstance(item[0], (list, tuple, dict, np.ndarray))):
                comp, amp = item[0], item[1]
            else:
                comp, amp = item, 1.0
            coeff = _scalar(amp)
            if coeff == 0:
                continue
            for sub_coeff, vectors in product_terms(comp, n):
                out.append((coeff * sub_coeff, vectors))
        if not out:
            raise ValueError('sup 初态的系数全为零（零范数初态）')
        return out
    vectors = product_vectors(spec, n)
    if vectors is None:
        raise ValueError("ground 初态必须由求解器从当前 Hamiltonian 准备，"
                         '不能当乘积态编译')
    return [(1.0, vectors)]


def sum_product_tensors(terms, order=None):
    """乘积态直和 -> (张量列表, 范数)；直和 bond 维 = 分量数 K，精确。

    第 β 个分量走自己的轨道（中间张量对 bond 轨道取对角），于是收缩结果
    正是 Σ_β c_β |v_β⟩。范数用 Gram 矩阵算（O_kl = Π_i ⟨v_k,i|v_l,i⟩，
    ‖ψ‖² = c† O c），不物化 2**N。返回的张量**未**规范化（范数已单独给出）。
    """
    terms = list(terms)
    if not terms:
        raise ValueError('sup 初态没有分量')
    n = len(terms[0][1])
    order = list(range(n)) if order is None else [int(a) for a in order]
    if len(order) != n or sorted(order) != list(range(n)):
        raise ValueError('order 必须是原子下标的完整排列')
    K = len(terms)
    amps = np.array([complex(c) for c, _ in terms])
    gram = np.ones((K, K), complex)
    for i in range(n):
        V = np.array([np.asarray(vecs[i], complex) for _c, vecs in terms])
        gram *= (V.conj() @ V.T)
    norm2 = float(np.real(np.einsum('i,ij,j->', amps.conj(), gram, amps)))
    if not np.isfinite(norm2) or norm2 <= 0.0:
        raise ValueError('sup 初态零范数（分量相互抵消或振幅全零）')
    norm = float(np.sqrt(norm2))
    if n == 1:
        local = np.zeros(2, complex)
        for c, vectors in terms:
            local += complex(c) * np.asarray(vectors[0], complex)
        return [local.reshape(1, 2, 1)], norm
    head = np.zeros((1, 2, K), complex)
    for beta, (c, vectors) in enumerate(terms):
        head[0, :, beta] = complex(c) * np.asarray(vectors[order[0]], complex)
    B = [head]
    for i in range(1, n - 1):
        middle = np.zeros((K, 2, K), complex)
        for alpha in range(K):
            middle[alpha, :, alpha] = np.asarray(terms[alpha][1][order[i]], complex)
        B.append(middle)
    tail = np.zeros((K, 2, 1), complex)
    for alpha in range(K):
        tail[alpha, :, 0] = np.asarray(terms[alpha][1][order[n - 1]], complex)
    B.append(tail)
    return B, norm


def canonicalize_tensors(B, chi_max=None, truncerr=0.0):
    """任意开链张量 -> A-form + Schmidt 值（左->右 SVD）-> (B, S, 截断误差)。

    S 长度 n+1（S[0]=S[n]=[1]）；输出的态**已归一**，截断误差 = 1 - Π 保留权重。
    """
    B = [np.asarray(b, complex) for b in B]
    n = len(B)
    if n == 0:
        raise ValueError('canonicalize_tensors：没有张量')
    for i, b in enumerate(B):
        if b.ndim != 3 or b.shape[1] != 2:
            raise ValueError('B[%d] 形状必须是 (chi,2,chi)' % i)
        if i == 0 and b.shape[0] != 1 or i == n - 1 and b.shape[2] != 1:
            raise ValueError('初态必须是开链（两端 bond=1）')
        if i + 1 < n and b.shape[2] != B[i + 1].shape[0]:
            raise ValueError('B[%d] 与 B[%d] 的 bond 不连续' % (i, i + 1))
    S = [np.ones(1, float)]
    cur = [b.copy() for b in B]
    kept = 1.0
    for i in range(n - 1):
        chi_l, dim, chi_r = cur[i].shape
        mat = cur[i].reshape(chi_l * dim, chi_r)
        U, s, Vh, keep, frac = _svd_step(mat, chi_max, truncerr)
        kept *= frac
        sn = float(np.linalg.norm(s))
        if not np.isfinite(sn) or sn <= 0.0:
            raise ValueError('初态在第 %d 个切割处零奇异值' % i)
        S.append(s / sn)
        # 存储 = 左正则张量 A_left（= S_i Γ_i，正是 TeNPy 的 A-form）：
        # 不要再乘 S_i——那会把左键多放一次 Schmidt 值。
        cur[i] = U.reshape(chi_l, dim, keep)
        folded = (s[:, None] * Vh) @ cur[i + 1].reshape(chi_r, -1)
        cur[i + 1] = folded.reshape(keep, 2, -1)
    tail = cur[n - 1]
    norm = float(np.linalg.norm(tail))
    if not np.isfinite(norm) or norm <= 0.0:
        raise ValueError('初态零范数')
    S.append(np.ones(1, float))
    cur[n - 1] = tail / norm
    return cur, S, float(max(0.0, 1.0 - kept))


def vector_to_mps_tensors(vec, n, *, chi_max=None, truncerr=0.0):
    """全空间态矢（site0=MSB）-> (A-form 张量, S, 截断误差, 实际最大 bond)。

    返回的 S 与 canonicalize_tensors 同约定（长度 n+1，S[0]=S[n]=[1]）；缺了它
    调用方无法把 A-form 张量还原成态（S 因子是存储约定的一部分）。
    """
    n = int(n)
    vec = np.asarray(vec, complex).reshape(-1)
    if vec.size != (1 << n):
        raise ValueError('态矢长度 %d ≠ 2^N=%d' % (vec.size, 1 << n))
    # 先判上限再碰数据：超限的态矢连范数都不该算（它本来就不该被物化）。
    if n > MAX_VECTOR_N:
        raise ValueError('全空间态矢初态上限为 N=%d（当前 %d）；三条出路：'
                         '① 用 sup 乘积分量（任意 N）'
                         '② 用原生 MPS / HDF5 checkpoint 接续'
                         '③ 缩小体系或改用 ED' % (MAX_VECTOR_N, n))
    if not np.isfinite(vec).all() or float(np.linalg.norm(vec)) <= 0.0:
        raise ValueError('态矢零范数或含非有限数值')
    theta = vec.reshape(1, 2, -1)
    B = []
    S = [np.ones(1, float)]
    kept = 1.0
    for i in range(n - 1):
        chi_l, dim, rest = theta.shape
        mat = theta.reshape(chi_l * dim, rest)
        U, s, Vh, keep, frac = _svd_step(mat, chi_max, truncerr)
        kept *= frac
        sn = float(np.linalg.norm(s))
        if not np.isfinite(sn) or sn <= 0.0:
            raise ValueError('态矢在第 %d 个切割处零奇异值' % i)
        S.append(s / sn)
        B.append(U.reshape(chi_l, dim, keep))
        theta = (s[:, None] * Vh).reshape(keep, 2, -1)
    norm = float(np.linalg.norm(theta))
    if not np.isfinite(norm) or norm <= 0.0:
        raise ValueError('态矢零范数')
    S.append(np.ones(1, float))
    B.append(theta / norm)
    return B, S, float(max(0.0, 1.0 - kept)), int(max(len(x) for x in S))


def mps_tensors_from_spec(spec, n, order, *, chi_max=None, truncerr=0.0,
                          charge_sector=None):
    """psi0 紧凑语法 -> (A-form 张量, S, info)，张量按 MPS order 排列。

    info 记录这次转换的语义（进 error_report，供存档/诊断）::

        {mode:'product'|'sup_sum'|'vector_svd', n_terms, max_bond,
         trunc_err, exact, order}

    给了 charge_sector 时**先校验**再构造：乘积分量的 r 数或态矢在扇区内的权重
    必须严格匹配，否则报错——固定电荷的格点会静默丢掉扇区外分量。
    """
    n = int(n)
    order = [int(a) for a in order]
    if len(order) != n or sorted(order) != list(range(n)):
        raise ValueError('order 必须是原子下标的完整排列')
    sector = None if charge_sector is None else int(charge_sector)
    if isinstance(spec, np.ndarray):
        vec = np.asarray(spec, complex).reshape(-1)
        if sector is not None:
            if not 0 <= sector <= n:
                raise ValueError('charge_sector 越界')
            codes = np.arange(1 << n, dtype=np.int64)
            occ = np.array([bin(int(c)).count('1') for c in codes])
            inside = float(np.sum(np.abs(vec[occ == sector]) ** 2))
            if inside < 1.0 - 1e-10:
                raise ValueError(
                    '该态矢只有 %.6g 的权重在 charge_sector=%d 内；固定电荷不会'
                    '静默投影，请改用扇区内的初态或去掉 charge_sector'
                    % (inside, sector))
        B, S, trunc, max_bond = vector_to_mps_tensors(
            vec, n, chi_max=chi_max, truncerr=truncerr)
        info = dict(mode='vector_svd', n_terms=1, max_bond=int(max_bond),
                    trunc_err=float(trunc), exact=bool(trunc == 0.0))
        return B, S, dict(info, order=list(order))
    terms = product_terms(spec, n)
    if sector is not None:
        for idx, (_c, vectors) in enumerate(terms):
            occ = float(sum(abs(v[1]) ** 2 for v in vectors))
            if abs(occ - sector) > 1e-9:
                raise ValueError(
                    'sup 的第 %d 个分量有 %.9g 个 r，落在 charge_sector=%d 之外；'
                    '固定电荷不能把不同激发数的态叠加起来（不会静默丢分量）'
                    % (idx + 1, occ, sector))
    if len(terms) == 1:
        B = [np.asarray(terms[0][1][a], complex).reshape(1, 2, 1) for a in order]
        info = dict(mode='product', n_terms=1, max_bond=1, trunc_err=0.0,
                    exact=True)
        return B, [np.ones(1, float)] * (n + 1), dict(info, order=list(order))
    raw, _norm = sum_product_tensors(terms, order)
    B, S, trunc = canonicalize_tensors(raw, chi_max, truncerr)
    info = dict(mode='sup_sum', n_terms=len(terms),
                max_bond=int(max(b.shape[2] for b in B)),
                trunc_err=float(trunc), exact=bool(trunc == 0.0))
    return B, S, dict(info, order=list(order))


# =====================================================================
# 原生态落盘（HDF5）：跨会话接续的唯一通道
# =====================================================================
def checkpoint_dir():
    """checkpoint 的有界目录：$EL_CHECKPOINT_DIR 或 <cwd>/.mecha-v2/checkpoints。

    与 calib 文件同一纪律（不开放任意路径）：配置面不该能读写宿主任意文件。
    """
    base = os.environ.get('EL_CHECKPOINT_DIR')
    return (Path(base) if base else Path.cwd() / '.mecha-v2' / 'checkpoints').resolve()


def checkpoint_path(name, *, for_write):
    """名字 -> 绝对路径（越界拒绝；写模式拒绝覆盖）。"""
    if not isinstance(name, str) or not name.strip():
        raise ValueError('checkpoint 名字须是非空字符串')
    base = checkpoint_dir()
    raw = Path(name.strip())
    path = (raw if raw.is_absolute() else base / raw).resolve()
    if path != base and base not in path.parents:
        raise ValueError('checkpoint 必须位于 %s 之内，收到 %s' % (base, path))
    if path.suffix.lower() not in ('.h5', '.hdf5'):
        raise ValueError('checkpoint 文件名必须以 .h5 或 .hdf5 结尾'
                         '（HDF5 识别需要），收到 %s' % path.name)
    if for_write and path.exists():
        raise ValueError('checkpoint 已存在，拒绝覆盖：%s' % path)
    return path


def _save_dense_checkpoint(state, path):
    import h5py
    n = len(state['order'])
    with h5py.File(str(path), 'w') as handle:
        handle.attrs['backend'] = 'tdvp-dense'
        handle.attrs['version'] = 1
        handle.attrs['local_basis'] = 'g,r'      # h5py 属性不支持 <U 字符串数组
        handle.attrs['order'] = np.asarray(state['order'], int)
        handle.attrs['n_atoms'] = int(n)
        handle.attrs['norm'] = float(state.get('norm') or 0.0)
        if state.get('charge_sector') is not None:
            handle.attrs['charge_sector'] = int(state['charge_sector'])
        for i, tensor in enumerate(state['tensors']):
            handle.create_dataset('B%d' % i, data=np.asarray(tensor, complex))
        for i, values in enumerate(state['S']):
            handle.create_dataset('S%d' % i, data=np.asarray(values, float))
        for i, form in enumerate(state['forms']):
            handle.create_dataset('form%d' % i, data=np.asarray(form, float))


def _load_dense_checkpoint(path):
    import h5py
    with h5py.File(str(path), 'r') as handle:
        order = [int(x) for x in np.asarray(handle.attrs['order']).reshape(-1)]
        n = len(order)
        state = dict(kind='mps', backend='tdvp-dense', version=1,
                     order=order, local_basis=['g', 'r'], n_atoms=int(n),
                     norm=float(handle.attrs['norm']),
                     tensors=[np.asarray(handle['B%d' % i], complex) for i in range(n)],
                     S=[np.asarray(handle['S%d' % i], float) for i in range(n + 1)],
                     forms=[tuple(float(x) for x in
                                  np.asarray(handle['form%d' % i], float).reshape(-1))
                            for i in range(n)])
        if 'charge_sector' in handle.attrs:
            state['charge_sector'] = int(handle.attrs['charge_sector'])
    from .tdvp_dense import _load_dense_state
    _load_dense_state(state, n, order)          # 结构校验只有这一份实现
    return state


def save_state_checkpoint(state, name):
    """原生态 -> HDF5（原子写；拒绝覆盖）；返回落盘元信息（进 error_report）。"""
    if not isinstance(state, dict) or state.get('kind') != 'mps':
        raise ValueError('checkpoint 只写 kind=mps 的原生态')
    backend = state.get('backend')
    order = list(map(int, state.get('order') or []))
    path = checkpoint_path(name, for_write=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    # 临时名必须保留 .h5 结尾：TeNPy 的 hdf5_io 按后缀识别格式。
    tmp = path.with_name(path.stem + '.tmp' + path.suffix)
    try:
        if backend == 'tenpy':
            save_mps_checkpoint(state, tmp)
        elif backend == 'tdvp-dense':
            from .tdvp_dense import _load_dense_state
            _load_dense_state(state, len(order), order)
            _save_dense_checkpoint(state, tmp)
        else:
            raise ValueError('backend=%r 的原生态不支持 checkpoint'
                             '（仅 tenpy 与 tdvp-dense）' % (backend,))
        tmp.replace(path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return dict(file=path.name, backend=backend, n_atoms=len(order),
                order=order, charge_sector=state.get('charge_sector'))


def periodic_checkpoint_name(base, t_ns):
    """周期性 checkpoint 的名字：<stem>__t<t>ns.h5（同一目录、可排序）。"""
    stem, suffix = os.path.splitext(str(base))
    return '%s__t%.6fns%s' % (stem, float(t_ns), suffix or '.h5')


def save_periodic_checkpoint(state, base, t_ns, keep=2):
    """写一份周期性 checkpoint，并只保留最近 ``keep`` 份（原子写由下层保证）。"""
    name = periodic_checkpoint_name(base, t_ns)
    meta = save_state_checkpoint(state, name)
    parent = checkpoint_path(base, for_write=False).parent
    stem, suffix = os.path.splitext(checkpoint_path(base, for_write=False).name)
    siblings = sorted(parent.glob('%s__t*%s' % (stem, suffix)),
                      key=lambda p: p.stat().st_mtime_ns)
    for old in siblings[:-int(keep)]:
        try:
            old.unlink()
        except OSError:
            pass
    return dict(meta, periodic=True, t_ns=float(t_ns))


def load_state_checkpoint(name):
    """HDF5 -> 原生态（按文件里记录的 backend 分派；结构校验沿用各后端）。"""
    path = checkpoint_path(name, for_write=False)
    if not path.is_file():
        raise ValueError('checkpoint 不存在：%s（目录 %s）' % (path, checkpoint_dir()))
    try:
        import h5py
        with h5py.File(str(path), 'r') as handle:
            backend = handle.attrs.get('backend')
    except OSError as exc:
        raise ValueError('checkpoint 不是可读的 HDF5 文件：%s（%s）'
                         % (path, exc)) from None
    if isinstance(backend, bytes):
        backend = backend.decode('utf-8', 'replace')
    if backend == 'tdvp-dense':
        return _load_dense_checkpoint(path)
    return load_mps_checkpoint(path)


__all__ = ['product_vectors', 'product_vector', 'validate_product_spec',
           'validate_psi_spec', 'make_mps_state', 'validate_mps_state',
           'save_mps_checkpoint', 'load_mps_checkpoint', 'mps_state_to_vector',
           'initial_sigma_z', 'MAX_VECTOR_N', 'product_terms',
           'sum_product_tensors', 'canonicalize_tensors',
           'vector_to_mps_tensors', 'mps_tensors_from_spec',
           'checkpoint_dir', 'checkpoint_path', 'save_state_checkpoint',
           'periodic_checkpoint_name', 'save_periodic_checkpoint',
           'load_state_checkpoint']
