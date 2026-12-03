# -*- coding: utf-8 -*-
"""4 维对空间 V_dd 全精确标定 + N 体装配（M0）。

物理路线：
- 每原子 2 能级 (g,r)；一对原子张成 4 维空间 [|gg⟩,|rg⟩,|gr⟩,|rr⟩]。
- **一阶**：V_dd = (1/R³)Σ_qq' T_qq'(θ,φ)·d1_q⊗d2_q' 直接投影到 4 维
  （复用 static_pair 的球基张量与 ARC 偶极矩阵元，C3/交换不硬编码）。
- **二阶**：Löwdin downfolding——模型外中间态 |m⟩（伙伴态，single_atom_basis
  自动补）以 Σ_m V_pm V_mq/(E−E_m) 折进 4 维有效块（vdW/C6 自动涌现）。
  分母 |E−E_m| < guard 的近简并中间态**剔除并计数上报**（不许静默）。

相位协变（本模块的灵魂，自检 A0b 精确验证）。H4 用**标准矩阵元序**
H4[p,q] = ⟨p|V|q⟩（注意 vdd_sparse 的存储是转置序 ⟨q|V|p⟩，这里已取共轭
换回），协变律：
    ⟨p|V|q⟩(θ,φ) = e^{i(M_p−M_q)φ} · ⟨p|V|q⟩(θ,0)，  M = m₁+m₂
即 ⟨rr|V|gg⟩ ∝ e^{+2i(m_r−m_g)φ} 型缠绕——偶极相互作用对方向角 φ 的
相位依赖**全程复数保留**，绝不取实部。θ=0 时 T 仅 q+q'=0 分量 ⇒ 总 m
守恒（⟨gg|V|rr⟩ 在 2(m_r−m_g)≠0 时严格为 0，A0e 锚）。

单位：能级/耦合 MHz，位置 µm，偶极 a.u.。本包只读复用 src.core，不改它。
"""
from dataclasses import dataclass

import numpy as np
from scipy import sparse as sp

from .. import static_pair as _sp
from .couplings import PAIR_TERMS, terms_from_pairs

_DD_CONV = _sp._DD_CONV          # MHz·µm³/(a.u.)²
_QS = (1, 0, -1)                 # T 指标 a ∈ {0,1,2} ↔ 球分量 q


# =====================================================================
# 几何与 V_dd 行抽取
# =====================================================================
def geometry(pos_i, pos_j, periods_um=None, return_winding=False):
    """两原子坐标 → (R_µm, θ_deg, φ_deg)。

    `periods_um=(Lx,Ly)` 时对 xy 平面取最小像，并可返回跨胞元整数 winding；
    默认开放点云语义保持不变。
    """
    d = np.asarray(pos_j, float) - np.asarray(pos_i, float)
    winding = np.zeros(2, dtype=int)
    if periods_um is not None:
        L = np.asarray(periods_um, float).reshape(-1)
        if L.size != 2 or np.any(~np.isfinite(L)) or np.any(L <= 0):
            raise ValueError('periods_um 须为两个正数 (Lx,Ly)')
        winding = np.rint(d[:2] / L).astype(int)
        d[:2] = d[:2] - winding * L
    R = float(np.linalg.norm(d))
    if R <= 0.0:
        raise ValueError('两原子重合（R=0）')
    theta = float(np.degrees(np.arccos(np.clip(d[2] / R, -1.0, 1.0))))
    phi = float(np.degrees(np.arctan2(d[1], d[0])))
    if return_winding:
        return R, theta, phi, winding.tolist()
    return R, theta, phi


def _vdd_row(D, T, i, j, N):
    """⟨i⊗j| V_dd |全体 (a⊗b)⟩ 的稀疏行（1×N²，单位 MHz，未除 R³）。

    V_dd = Σ_qq' T_qq' D_q⊗D_q'（D_q[x,y]=⟨x|d_q|y⟩，与 vdd_sparse 同序：
    k=i*N+j，行=bra）。逐 (q,q') 用两条稀疏行做 kron——避开 N⁴ 稠密。
    """
    row = None
    for a in range(3):
        Di = D[_QS[a]][i]                      # csr (1,N)
        if Di.nnz == 0:
            continue
        for b in range(3):
            t = T[a, b]
            if abs(t) < 1e-14:
                continue
            Dj = D[_QS[b]][j]
            if Dj.nnz == 0:
                continue
            r = sp.kron(Di, Dj, format='csr')   # (1, N²)
            row = t * r if row is None else row + t * r
    if row is None:
        row = sp.csr_matrix((1, N * N))
    return row


# =====================================================================
# 逐对标定
# =====================================================================
def calibrate_pair(cache, single, D, E, pair4, R, theta_deg, phi_deg,
                   second_order=True, guard_mhz=1.0):
    """一对原子的 4 维有效哈密顿（MHz，复）。

    pair4 = ((ig_i, ig_j), (ir_i, ig_j), (ig_i, ir_j), (ir_i, ir_j))
            ——单原子基下标 (原子1, 原子2)，顺序 [|gg⟩,|rg⟩,|gr⟩,|rr⟩]。
    返回 dict(H4, delta1(一阶 4×4), delta2(二阶修正), info)。
    """
    N = len(single)
    E_pair = (E[:, None] + E[None, :]).ravel()
    k_idx = np.array([a * N + b for a, b in pair4], dtype=int)
    T = _sp._vdd_tensor(theta_deg, phi_deg)
    scale = _DD_CONV / R ** 3
    # rmat[p, x] = ⟨x|V|p⟩（vdd_sparse 存储序：行=ket）；标准元 ⟨p|V|q⟩
    # = conj(rmat[p, k_q])。单位 MHz（scale 已含 1/R³）。
    rmat = np.stack([np.asarray(_vdd_row(D, T, a, b, N).todense()).ravel()
                     for a, b in pair4]) * scale          # (4, N²)

    # ---- 一阶：4×4 模型块（标准序 ⟨p|V|q⟩，复数原样保留 (θ,φ) 相位） ----
    d1 = np.conj(rmat[:, k_idx])                           # (4,4)

    # ---- 二阶：Löwdin downfolding Σ_m ⟨p|V|m⟩⟨m|V|q⟩·f(E_p,E_q,E_m) ----
    #      ⟨p|V|m⟩ = conj(rm[p,m])，⟨m|V|q⟩ = rm[q,m]
    d2 = np.zeros((4, 4), complex)
    info = dict(n_intermediate=0, n_guarded=0, min_gap_mhz=float('inf'))
    if second_order:
        mask = np.ones(N * N, dtype=bool)
        mask[k_idx] = False
        Em = E_pair[mask]
        rm = rmat[:, mask]                                 # (4, n_m)
        Ek = E_pair[k_idx]
        gap = np.abs(Ek[:, None] - Em[None, :])            # (4, n_m)
        keep = (gap > guard_mhz).all(axis=0)               # 4 端点都远离才用
        info['n_intermediate'] = int(keep.sum())
        info['n_guarded'] = int((~keep).sum())
        if keep.any():
            info['min_gap_mhz'] = float(gap[:, keep].min())
        denom = Ek[:, None] - Em[None, :]                  # E_p − E_m
        inv = np.zeros((4, len(Em)))
        np.divide(1.0, denom, out=inv,
                  where=(keep[None, :] & (denom != 0.0)))  # (4, n_m)
        # f_pq = ½(1/(E_p−E_m) + 1/(E_q−E_m))
        for p in range(4):
            for q in range(4):
                f = 0.5 * (inv[p] + inv[q])
                d2[p, q] = np.sum(np.conj(rm[p]) * rm[q] * f)
    H4 = d1 + d2
    return dict(H4=H4, delta1=d1, delta2=d2, info=info)


def decompose_pair_channels(single, D, pair4, R, theta_deg, phi_deg):
    """分解一阶 4 维块的球基通道贡献。

    返回值的 ``channels`` 是记录列表，每条记录含 ``q1``、``q2``、
    ``tensor`` 和标准矩阵元序的 ``matrix``，其中

    ``matrix = (_DD_CONV/R**3) T[q1,q2] d1[q1]⊗d2[q2]``

    投影到 ``pair4=[gg,rg,gr,rr]`` 后的 4×4 矩阵。``total`` 是所有通道
    的和，应该等于 ``calibrate_pair(..., second_order=False)['delta1']``。
    这里明确只分解一阶偶极-偶极项；二阶 Löwdin 修正包含两个通道的交叉项，
    不应被误标为单一的 ``q,q'`` 通道。该 API 不绑定具体晶格、原子种类或
    论文模型，适用于任何由 ARC 产生的单原子基。
    """
    N = len(single)
    k_idx = np.array([a * N + b for a, b in pair4], dtype=int)
    T = _sp._vdd_tensor(theta_deg, phi_deg)
    scale = _DD_CONV / float(R) ** 3
    channels = []
    total = np.zeros((4, 4), complex)
    for ia, q1 in enumerate(_QS):
        for ib, q2 in enumerate(_QS):
            coeff = T[ia, ib]
            if abs(coeff) < 1e-14:
                continue
            Tc = np.zeros((3, 3), complex)
            Tc[ia, ib] = coeff
            rows = np.stack([
                np.asarray(_vdd_row(D, Tc, a, b, N).todense()).ravel()
                for a, b in pair4]) * scale
            matrix = np.conj(rows[:, k_idx])
            channels.append(dict(q1=int(q1), q2=int(q2),
                                 tensor=complex(coeff), matrix=matrix))
            total += matrix
    return dict(R_um=float(R), theta_deg=float(theta_deg), phi_deg=float(phi_deg),
                channels=channels, total=total)


def _level_pair(atom):
    return tuple(atom['g']), tuple(atom['r'])


@dataclass(frozen=True)
class DipoleExchangeKernel:
    """First-order exchange from a numerical snapshot of local transitions."""
    _vectors: dict

    def tensor(self, atom_i, atom_j):
        """Return C such that J = sum(C * (I - 3*n*n.T))/R³, in MHz."""
        reverse, _ = self._vectors[_level_pair(atom_i)]
        _, forward = self._vectors[_level_pair(atom_j)]
        return _DD_CONV * np.outer(reverse, forward).conj()

    def __call__(self, atom_i, atom_j, displacement_um):
        reverse, _ = self._vectors[_level_pair(atom_i)]
        _, forward = self._vectors[_level_pair(atom_j)]
        return complex(self._contract(reverse, forward, displacement_um))

    def batch(self, atoms, images):
        if not images:
            return np.empty(0, complex)
        reverse, forward = map(np.asarray, zip(*(self._vectors[_level_pair(a)] for a in atoms)))
        first, second = ([getattr(b, key) for b in images] for key in ('i', 'j'))
        return self._contract(reverse[first], forward[second], [b.displacement_um for b in images])

    @staticmethod
    def _contract(reverse, forward, displacement):
        displacement = np.asarray(displacement, float)
        if displacement.shape[-1:] != (3,) or not np.isfinite(displacement).all():
            raise ValueError('dipole displacements must be finite 3D vectors')
        distance = np.linalg.norm(displacement, axis=-1)
        if np.any(distance == 0):
            raise ValueError('dipole displacement must have nonzero length')
        n = displacement / distance[..., None]
        # Contract the Cartesian tensor in factored form, not as one 3×3
        # temporary per image. Conjugation converts ARC's storage convention.
        value = np.sum(np.multiply(reverse, forward), axis=-1)
        value -= 3 * np.sum(reverse * n, axis=-1) * np.sum(forward * n, axis=-1)
        return _DD_CONV * np.conj(value) / distance ** 3


def dipole_exchange_kernel(cache, atoms, *, B_gauss=0.0):
    """Prepare the ARC first-order exchange snapshot on the cache-owning thread.

    Atoms use the same g/r level tuples as Rydberg calib. The returned kernel
    sends only numerical data to workers and supports the periodic image
    builder's batch interface. It does not calculate second-order shifts.
    """
    keys = list(dict.fromkeys(_level_pair(a) for a in atoms))
    groups = dict.fromkeys(level[:3] for key in keys for level in key)
    single = [row for n, l, j in groups
              for row in _sp.core._group_sublevel_rows(cache, n, l, j, B_gauss)]

    def row(level):
        index = _sp.find_sublevel(single, *level)
        if index is None:
            raise ValueError(f'level {level!r} not found in ARC basis')
        return single[index]

    def vector(a, b):
        if abs(a['l'] - b['l']) != 1 or abs(a['j'] - b['j']) > 1.0 + 1e-9:
            return (0j, 0j, 0j)
        spherical = [_sp.core.dipole_amplitude(cache, a, b, q) for q in _QS]
        spherical = np.where(np.abs(spherical) > 1e-12, spherical, 0.0)
        return tuple(spherical @ _sp._VDD_SPHERICAL_BASIS)

    vectors = {}
    for key in keys:
        g, r = (row(level) for level in key)
        vectors[key] = (vector(r, g), vector(g, r))
    return DipoleExchangeKernel(vectors)


# =====================================================================
# 模型级标定（逐对扫描 + 项开关 + 诊断）
# =====================================================================
def calibrate(cache, model, second_order=True, guard_mhz=1.0, log=None, *, boundary=None,
              azimuth_sign=1):
    """Compute the static numerical calibration of a ManyBodyModel.

    项开关 model.terms：I1=V·n_i n_j，I2=J 交换，I3=A 双激发翻转；
    未勾选的项在输出里置 0（raw_* 保留全值，供"被丢项最大幅值"报告）。
    """
    log = log or (lambda *a: None)
    # 1) 单原子基：所有 (n,l,j) 并集 + 伙伴态（自动补 vdW 中间态）
    groups, seen = [], set()
    for a in model.atoms:
        for q in (a['g'], a['r']):
            key = (int(q[0]), int(q[1]), float(q[2]))
            if key not in seen:
                seen.add(key)
                groups.append(dict(n=key[0], l=key[1], j=key[2]))
    single = _sp.single_atom_basis(cache, groups, model.B_gauss,
                                   model.n_window)
    E = np.array([s['E_mhz'] for s in single], float)
    D = {q: _sp._dipole_sparse(cache, single, q) for q in (-1, 0, 1)}

    # 2) 逐原子能级下标与 ε
    atoms = []
    for a in model.atoms:
        ig = _sp.find_sublevel(single, *a['g'])
        ir = _sp.find_sublevel(single, *a['r'])
        if ig is None or ir is None:
            raise ValueError(f'原子 {a["id"]} 的能级不在基组内：'
                             f'g={a["g"]}→{ig}, r={a["r"]}→{ir}')
        atoms.append(dict(id=a['id'], g=list(a['g']), r=list(a['r']),
                          pos=list(a['pos']), ig=ig, ir=ir,
                          eps_mhz=float(E[ir] - E[ig])))

    # 3) 逐对标定
    use = set(model.terms)
    n = len(model.atoms)
    pairs, dropped, measured = [], [], {}
    periods = model.periods_um
    vectors = (boundary or {}).get('vectors_um')

    def measure(i, j, R, th, ph):
        ig, ir, jg, jr = atoms[i]['ig'], atoms[i]['ir'], atoms[j]['ig'], atoms[j]['ir']
        pair4 = ((ig, jg), (ir, jg), (ig, jr), (ir, jr))
        key = pair4, round(R, 10), round(th, 10), round(ph % 360., 10)
        if key not in measured:
            result = calibrate_pair(cache, single, D, E, pair4, R, th, azimuth_sign*ph,
                                    second_order=second_order, guard_mhz=guard_mhz)
            H4 = result['H4']
            dg, drg, dgr, dr = map(float, H4.diagonal().real)
            raw = dict(raw_V=dr - dgr - drg + dg, raw_J=complex(H4[1, 2]),
                       raw_A=complex(H4[3, 0]), delta=dict(gg=dg, gr=dgr, rg=drg, rr=dr),
                       info=result['info'])
            measured[key] = {**raw, **{k: raw[f'raw_{k}'] if t in use else 0.0
                                        for t, k in PAIR_TERMS}}
        return dict(i=i, j=j, R_um=R, theta_deg=th, phi_deg=ph, **measured[key])

    if vectors:
        from .periodic_geometry import periodic_bonds
        from .periodic_models import project_torus

        if model.r_cut_um is None:
            raise ValueError('周期像装配需要 arc.r_cut_um')
        images = periodic_bonds([a['pos'] for a in atoms], vectors, cutoff_um=model.r_cut_um,
                                include_self_images=True)
        for image in images:
            R, th, ph = geometry((0., 0., 0.), image.displacement_um)
            rec = measure(image.i, image.j, R, th, ph)
            pairs.append(dict(rec, shift=list(image.shift), displacement_um=list(image.displacement_um)))
        present = {(p['i'], p['j']) for p in pairs}
        dropped = [dict(i=i, j=j, reason='no_image_within_cutoff')
                   for i in range(n) for j in range(i + 1, n) if (i, j) not in present]
    else:
        for i in range(n):
            for j in range(i + 1, n):
                R, th, ph, winding = geometry(atoms[i]['pos'], atoms[j]['pos'], periods,
                                               return_winding=True)
                if model.r_cut_um is not None and R > model.r_cut_um:
                    dropped.append(dict(i=i, j=j, R_um=R, reason='r_cut'))
                    continue
                rec = measure(i, j, R, th, ph)
                if periods is not None:
                    rec['twist_winding'] = winding
                pairs.append(rec)
    dropped_amp = {name: (0.0 if name in use else max(
        (abs(p[f'raw_{key}']) for p in pairs), default=0.0)) for name, key in PAIR_TERMS}
    log(f'[manybody] 标定 {len(pairs)} 对（截断 {len(dropped)}），'
        f'基组 N={len(single)}')
    output = dict(template=model.template, terms=terms_from_pairs(pairs), source='arc',
                  atoms=atoms, pairs=pairs, dropped=dropped, dropped_amp=dropped_amp,
                  azimuth_sign=azimuth_sign,
                  single_basis=[dict(n=s['n'], l=s['l'], j=s['j'],
                                     mj=s.get('mj'), E_mhz=s['E_mhz']) for s in single])
    if vectors:
        output.update(bond_images=pairs, boundary={**boundary, 'cutoff_um': model.r_cut_um})
        return project_torus(output)
    if periods is not None:
        output['boundary'] = {'periods_um': list(periods), 'image_rule': 'minimum_image'}
    return output


def to_json_dict(calib):
    """Compatibility export with [re, im] for every J/A coefficient."""
    from .calib import encode_calib
    return encode_calib(calib, all_complex_pairs=True)


# =====================================================================
# ED 装配（2^N 基，bit=1 ↔ r）——稀疏为主，稠密仅 tiny-N 交叉对照
# =====================================================================
def build_H_sparse(calib, Om=None, delta=None, terms=None, gamma=None,
                   basis_indices=None):
    """calib → 2^N **稀疏** H（CSR，MHz；dtype 由 ``ChannelSpec`` 派生）。

    H = Σ_i [δ_i n_i + (Ω_i/2)σˣ_i − (i/2)Γ_i n_i]
      + Σ_{i<j} [V·n_i n_j + (J σ⁺_iσ⁻_j + A σ⁺_iσ⁺_j + h.c.)]
    基序 bit i ↔ 原子 i（MSB：bit(s,i)=(s>>(n−1−i))&1），bit=1 ↔ |r⟩。
    矩阵元序 H[t,s]=⟨t|H|s⟩（与 calibrate_pair 的标准序一致）。

    组装走**两遍 CSR**：第一遍只 bincount 每行非零数，第二遍按 cursor 填
    ``data/indices/indptr``；不再先拼 COO 再 ``tocsr()``，峰值内存从
    ~2×最终矩阵降到 ~1×。列索引直接来自 selector 命中的位置（不再对 source
    做第二次 searchsorted）。

    实模型（gamma=0、J/A 复数部分为 0、Ω 实）返回 float64 CSR；只有真的
    需要虚部时才分配 complex128。

    非厄米接缝（默认关，gamma=None ⇒ 厄米）：gamma 是**布居衰减率 Γ(MHz)**，
    同 evolve_util 约定（物理率 = Γ×1e-3 /ns）；演化用 exp(-i·CONV·H·t)，故 H
    虚部对角取 -i·Γ×1e-3/(2·CONV) ⇒ 布居恰按 exp(-Γ×1e-3·t) 衰减
    （与 auto_decays/Lindblad 一致）。
    """
    n = len(calib['atoms'])
    full_dim = 1 << n
    Om = np.zeros(n, complex) if Om is None else np.asarray(Om, complex)
    delta = np.zeros(n) if delta is None else np.asarray(delta, float)
    gamma = np.zeros(n) if gamma is None else np.asarray(gamma, float)
    from .basis import basis_bits
    if any(x.shape != (n,) or not np.isfinite(x).all() for x in (Om, delta, gamma)):
        raise ValueError('Om/delta/gamma 须为有限、长度为 N 的数组')
    s = (np.arange(full_dim, dtype=np.int64) if basis_indices is None
         else np.asarray(basis_indices, dtype=np.int64))
    if s.ndim != 1 or not len(s) or np.any(s < 0) or np.any(s >= full_dim):
        raise ValueError('basis_indices 须为非空有效位编码')
    dim = len(s)
    # 索引数组用 int32：2^N 位编码在 N<=26 时放得下，而 nnz 可能上亿，
    # int64 会让 indices/indptr 及中间数组各多一倍。
    idx_dtype = (np.int32 if max(dim, full_dim) <= np.iinfo(np.int32).max
                 else np.int64)
    full = basis_indices is None
    if not full:
        permutation = np.argsort(s).astype(idx_dtype, copy=False)
        ordered = s[permutation]
        if np.any(np.diff(ordered) == 0):
            raise ValueError('basis_indices 不能重复')
    bit = basis_bits(n, s)

    from .channels import channel_spec, selector_mask
    spec = channel_spec(calib, Om, delta, gamma, terms)
    dtype = spec.dtype
    diag = spec.diagonal(bit, dtype)

    def row_map(codes):
        """full-space codes → 原 basis 行号；受限基只在这里做一次 searchsorted。"""
        if full:
            return codes.astype(idx_dtype, copy=False), np.ones(codes.size, bool)
        loc = np.searchsorted(ordered, codes)
        valid = loc < dim
        valid[valid] &= ordered[loc[valid]] == codes[valid]
        rows = np.zeros(codes.size, dtype=idx_dtype)
        rows[valid] = permutation[loc[valid]]
        return rows, valid

    def amp_value(amp):
        c = complex(amp)
        return c.real if np.issubdtype(dtype, np.floating) else c

    # ---- pass 1: row counts ----
    counts = np.zeros(dim, dtype=np.int64)
    counts += 1                                  # diagonal, one entry per row
    for selector, mask, amp in spec.channels:
        cols = np.flatnonzero(selector_mask(bit, selector))
        if cols.size == 0:
            continue
        targets = s[cols] ^ np.asarray(mask, dtype=np.int64)
        rows, valid = row_map(targets)
        if valid.any():
            rows = rows[valid]
            counts += np.bincount(rows, minlength=dim)

    # indptr/indices 的元素是 **nnz 下标**，不是 2^N 位编码；N=27 以上
    # 即使 full_dim 还在 int32 内，nnz 也可能溢出，必须按 nnz 再抬一次。
    nnz = int(counts.sum())
    if nnz > np.iinfo(np.int32).max:
        idx_dtype = np.int64
    indptr = np.empty(dim + 1, dtype=idx_dtype)
    indptr[0] = 0
    np.cumsum(counts, out=indptr[1:])
    indices = np.empty(nnz, dtype=idx_dtype)
    data = np.zeros(nnz, dtype=dtype)
    cursor = indptr[:-1].astype(np.int64, copy=True)

    # ---- pass 2: fill with cursor ----
    diag_rows = np.arange(dim, dtype=idx_dtype)
    pos = cursor[diag_rows]
    data[pos] = diag
    indices[pos] = diag_rows
    cursor[diag_rows] += 1

    for selector, mask, amp in spec.channels:
        cols = np.flatnonzero(selector_mask(bit, selector))
        if cols.size == 0:
            continue
        targets = s[cols] ^ np.asarray(mask, dtype=np.int64)
        rows, valid = row_map(targets)
        if not valid.any():
            continue
        rows = rows[valid]
        cols = cols[valid].astype(idx_dtype, copy=False)
        pos = cursor[rows]
        data[pos] += amp_value(amp)
        indices[pos] = cols
        cursor[rows] += 1

    H = sp.csr_matrix((data, indices, indptr), shape=(dim, dim))
    H.sort_indices()
    return H


def build_H_ed(calib, Om=None, delta=None, terms=None, gamma=None):
    """calib → 2^N **稠密** H（MHz；dtype 与稀疏版同源）——tiny-N 交叉对照用。

    内部委托 `build_H_sparse(...).toarray()`（同一矩阵，M0 约定不变）。
    大 N 请直接用 build_H_sparse（稠密 2^N×2^N 内存不可行）。
    """
    return build_H_sparse(calib, Om, delta, terms, gamma).toarray()
