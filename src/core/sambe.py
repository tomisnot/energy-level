# -*- coding: utf-8 -*-
"""Sambe 引擎总模块（t74：核心层 + 单体引擎 + 两体引擎合一）。

一个算法一个家。本模块自上而下分三段：
  1. 核心层（原 sambe.py）：光子块几何 photon_geometry、扩展空间结构
     SambeSetup（单/两体同一实现）、纯冻结段传播、嵌入/物理投影、
     φ-帧相干扇和重构、稠密分解等——与物理维 N 无关；
  2. 单体引擎（原 evolve_sambe.py）：M 判定/探针 + 包络自适应分段
     （中点冻结精确指数 + Duhamel 缺陷修正）；
  3. 两体引擎（原 evolve_sambe_pair.py）：两体 Sambe 完整 V_dd 无 secular
     （稠密缺陷 / 稀疏 IP Volterra-GMRES / frozen）。
物理模型（唯一定义）：实验室系 H(t)=H0+Σ env·cos(ω t)·A，无 RWA、
无旋转系、无近/远分流；AC 位移 / Bloch–Siegert / 远失谐效应全部由
精确传播自然涌现。
调用方一律 `from .sambe import …`。
"""
import numpy as np
import scipy.sparse as sp
import time as _time
from scipy.sparse.linalg import expm_multiply, LinearOperator, gmres

from .evolve_util import (CONV, _POL_Q, as_vector,
                          pair_psi0_vector, env_at)  # t74 工具/常量单源
from .field_build import (group_by_freq, _validate_fields,
                          env_span, env_is_const, env_feature_ns)
from .tensor import (_pair_loss_vectors, _as_product_psi,
                     _reduce_A, _reduce_B)
from .tensor_fields import _pair_groups
from .param import Param   # 就地参数声明（值+元数据同处；protocol.engine_params() 扫出全表）


def _group_mats(g):
    """组的耦合矩阵列表（兼容三引擎原生键：mats / As（单体）/ K2_w（两体））。"""
    for k in ('mats', 'As', 'K2_w'):
        if k in g:
            return g[k]
    return []


def _group_envs(g):
    """组的包络列表（兼容 envs / envs_w）。"""
    return g.get('envs', g.get('envs_w', []))


def photon_geometry(E, groups, Ms):
    """Sambe 光子块几何（任意 n_phys，与态空间维度无关）。"""
    E = np.asarray(E, float)
    n_phys = E.size
    G = len(groups)
    if isinstance(Ms, (int, np.integer)):
        Ms = [int(Ms)] * G
    else:
        Ms = [int(m) for m in Ms]
        if len(Ms) != G:
            raise ValueError(f'M 长度 {len(Ms)} != 载频组数 {G}')
    Ds = [2 * m + 1 for m in Ms]                    # 每组块数
    P = 1
    for d in Ds:
        P *= d
    idx = np.arange(P)
    strides = []
    nvecs = []
    base = np.zeros(P)
    stride = 1
    for gi, g in enumerate(groups):
        Dg = Ds[gi]
        Mg = Ms[gi]
        nvec = (idx // stride) % Dg
        strides.append(stride)
        nvecs.append(nvec)
        # Sambe 块对角 = E_i − (n_g−M_g)·ω_g（与耦合方向 n→n+1 配套）
        base = base - (nvec - Mg) * g['omega_mhz']
        stride *= Dg
    diag = np.tile(E, P) + np.repeat(base, n_phys)
    # 重构相位系数：θ_p(t) = nphase[p]·t（rad，t 单位 ns）
    nphase = np.zeros(P)
    for nvec, g in zip(nvecs, groups):
        nphase = nphase + nvec * (CONV * g['omega_mhz'])
    # 中央光子块（各组量子数 n=0，即中心化索引 M_g）：物理态嵌入位置
    p_center = sum(Mg * st for Mg, st in zip(Ms, strides))
    return dict(P=P, dim=n_phys * P, strides=strides, nvecs=nvecs,
                diag=diag, nphase=nphase, p_center=p_center, Ms=Ms,
                Ds=Ds, _idx=np.arange(P))


class SambeSetup:
    """N 无关 Sambe 扩展空间结构（t73 合并单体/两体两份逐行复制的实现）。

    参数：
      E          : 物理能量（单体 (N,) / 两体 (N²,)，MHz）
      groups     : 载频组（键兼容 mats/As/K2_w + envs/envs_w；矩阵
                   dense/sparse 均可，尺寸 = 物理维）
      M          : int 或逐载频 list
      dense_max  : 扩展维 ≤ 此值走稠密（单体 2200 / 两体 700 / 两场 3000）
      static     : 常数耦合矩阵（两体 V_dd；kron(I_P, ·) 块对角），可 None
      gamma      : NonHermitian 对角（寿命 −iΓ/2，长度 = len(E)），可 None
      opt_terms  : 非光子常数项 [(矩阵, env[, label])]（两场变体光场）

    段算符：K(mid) = diag(E − n·ω − iΓ/2) + kron(I_P, static)
            + Σ_g Σ_w env_w(mid)·kron(T_g, ·5·K_gw + 转置厄米)
            + Σ_o env_o(mid)·kron(I_P, Ko_o)
    """

    def __init__(self, E, groups, M, dense_max=None, static=None,
                 gamma=None, opt_terms=None):
        dense_max = _DENSE_MAX if dense_max is None else int(dense_max)
        E = np.asarray(E, float)
        self.E = E
        self.n_phys = E.size
        self.N = self.n_phys          # 单体引擎消费名
        self.N2 = self.n_phys         # 两体引擎消费名
        self.groups = groups
        geo = photon_geometry(E, groups, M)
        self.Ms = geo['Ms']
        self.Ds = list(geo['Ds'])
        self.D = 2 * self.Ds[0] + 1 if len(set(self.Ds)) == 1 else None
        self.M = Ms = geo['Ms']
        self.P = geo['P']
        self.dim = geo['dim']
        self.strides = geo['strides']
        self.nvecs = geo['nvecs']
        self.diag = geo['diag']
        self.nphase = geo['nphase']
        self.p_center = geo['p_center']
        # gamma → NonHermitian 对角（寿命通道，落点=丢失）
        if gamma is not None and np.any(gamma):
            self.diag = (self.diag.astype(complex)
                         - 0.5j * np.tile(np.asarray(gamma, float),
                                          self.P))
        # static（V_dd）块对角嵌入：kron(I_P, ·)
        if static is None:
            static_sp = None
        elif sp.issparse(static):
            static_sp = (sp.kron(sp.eye(self.P, format='csr'),
                                 static.tocsr().astype(complex)).tocsr()
                         if static.nnz else None)
        else:
            arr = np.asarray(static, complex)
            static_sp = (sp.kron(sp.eye(self.P, format='csr'),
                                 sp.csr_matrix(arr)).tocsr()
                         if np.any(arr != 0) else None)
        self.has_static = static_sp is not None
        K_static = sp.diags(self.diag, format='csr')
        if static_sp is not None:
            K_static = (K_static + static_sp).tocsr()
        self.K_static = realify(K_static)
        # 逐组逐波形光子邻接耦合：kron(T_g, ·5·K) + kron(T_gᵀ, ·5·Kᵀ)
        # （T_g = n→n+1 光子位移 0/1 矩阵；每矩阵元恰一个贡献源）
        idx = geo['_idx']
        self.Kc_ext = []
        self._group_active = []
        for gi, g in enumerate(groups):
            mats = _group_mats(g)
            stride = self.strides[gi]
            Dg = self.Ds[gi]
            rs, cs = [], []
            for s in range(Dg - 1):
                p_src = idx[(idx // stride) % Dg == s]
                rs.append(p_src + stride)
                cs.append(p_src)
            T = sp.coo_matrix(
                (np.ones(np.concatenate(rs).size),
                 (np.concatenate(rs), np.concatenate(cs))),
                shape=(self.P, self.P)).tocsr()
            wl = []
            any_nz = False
            for K in mats:
                Ksp = (K if sp.issparse(K)
                       else sp.csr_matrix(np.asarray(K, float)))
                Kh = 0.5 * Ksp.astype(complex)
                Kcw = realify(
                    (sp.kron(T, Kh) + sp.kron(T.T, Kh.T)).tocsr())
                wl.append(Kcw)
                any_nz = any_nz or (Kcw.nnz > 0)
            self.Kc_ext.append(wl)
            self._group_active.append(any_nz)
        # 非光子常数项（两场变体光场：不进光子块，kron(I_P, ·)）
        self.opt_Ko = []
        self.opt_envs_w = []
        self.opt_labels = []
        for ot in (opt_terms or []):
            if isinstance(ot, dict):        # 两场变体原生格式
                Ko, wf = ot['Ko'], ot['wf']
                lab = ot.get('label', 'opt')
            else:
                Ko, wf = ot[0], ot[1]
                lab = ot[2] if len(ot) > 2 else 'opt'
            Ko2 = (Ko.tocsr().astype(complex) if sp.issparse(Ko)
                   else sp.csr_matrix(np.asarray(Ko, complex)))
            self.opt_Ko.append(
                sp.kron(sp.eye(self.P, format='csr'), Ko2).tocsr())
            self.opt_envs_w.append(wf)
            self.opt_labels.append(lab)
        self.dense_max = dense_max
        self.dense = self.dim <= dense_max
        if self.dense:
            # 段算符装配用稠密副本；Kc_ext/opt_Ko 本体保持稀疏——缺陷修正
            # 走稀疏 matvec（nnz 极小），比稠密 (dim²×n_nodes) 快 2 个量级
            self.K_static = K_static.toarray()
            self.Kc_dense = [([Kc.toarray() for Kc in wl]
                              if act else None)
                             for wl, act in zip(self.Kc_ext,
                                                self._group_active)]
            self.opt_Ko_d = [Ko.toarray() for Ko in self.opt_Ko]
        else:
            self.Kc_dense = None
            self.opt_Ko_d = None

    # ---- 光场耦合算符的**唯一取用入口**（2026-09-15 架构统一）----
    def kc_lists(self, gi):
        """第 `gi` 组的**光场耦合算符列表**——所有消费者只准从这里取。

        背景（一次真实事故，值得记）：`Kc_dense` 只是**性能表示**（段算符装配要
        ndarray），`dim > dense_max` 时被置 None；调用方各自判空 ⇒ 有人写成
        `Kc_dense[gi] or []`（崩）或 `Kc_dense[0] if Kc_dense else []`
        （**超阈值时光场耦合整批消失**：配对数 1206→150、频移光完全失效，即 E1）。
        当时只修了**两体**那一处，**单体**留到 2026-09-15 仍是崩溃。
        把"稠密优先、缺失回退同源稀疏"收敛成这一个方法，新增调用方不会再各写一遍。
        """
        src = (self.Kc_dense if self.Kc_dense is not None
               else (getattr(self, 'Kc_ext', None) or []))
        # 边界（容易漏）：**纯微波场景没有光场组** ⇒ src 为空表，`src[0]` 会
        # IndexError。旧代码靠 `... or [[]]` 这个"看着多余"的写法兜住
        # （`[[]][0] == []`）——统一入口必须保留这一语义。
        return (src[gi] if 0 <= gi < len(src) else None) or []

    @staticmethod
    def densify(Kcw):
        """耦合算符 → 稠密复 ndarray（稀疏则 toarray）。

        单原子路径按下标连续取用、需要 ndarray；稀疏分支回退时若直接
        `np.asarray(sparse, complex)` 会得到 0 维 object 数组（后续 nonzero 崩），
        故稠密化只在这里做一次。
        """
        import scipy.sparse as _sp
        return np.asarray(Kcw.toarray() if _sp.issparse(Kcw) else Kcw, complex)

    def _c_mids_wf(self, groups, mid):
        """逐波形中点包络——flat list: [g0w0, g0w1, ...]。"""
        return [env_at(wf, mid) for g in groups for wf in _group_envs(g)]

    def _c_at_nodes_wf(self, groups, nodes):
        """逐波形节点包络——(total_wf, n_nodes)。"""
        nodes = np.asarray(nodes, float)
        rows = []
        for g in groups:
            for wf in _group_envs(g):
                rows.append(np.asarray(wf(nodes), float))
        return np.array(rows, float)

    def hamiltonian_seg(self, mid, groups=None):
        """段算符 K(mid)（稠密 ('dense', K) / 稀疏 ('sparse', K)）。

        统一逐波实现（env_w × Kcw_w 逐波形配对——同频合并 bug 的修复点）。
        """
        if groups is None:
            groups = self.groups
        if self.dense:
            K = np.array(self.K_static, copy=True)
            for gi, g in enumerate(groups):
                Kc_list = self.Kc_dense[gi]
                if Kc_list is None:
                    continue
                for wi, wf in enumerate(_group_envs(g)):
                    c_w = env_at(wf, mid)
                    if c_w != 0.0:
                        K = K + c_w * Kc_list[wi]
            for Ko, wf in zip(self.opt_Ko_d, self.opt_envs_w):
                c_o = env_at(wf, mid)
                if c_o != 0.0:
                    K = K + c_o * Ko
            return ('dense', K)
        K = self.K_static.copy()
        for gi, g in enumerate(groups):
            for wi, wf in enumerate(_group_envs(g)):
                c_w = env_at(wf, mid)
                if c_w != 0.0:
                    K = (K + c_w * self.Kc_ext[gi][wi]).tocsr()
        for Ko, wf in zip(self.opt_Ko, self.opt_envs_w):
            c_o = env_at(wf, mid)
            if c_o != 0.0:
                K = (K + c_o * Ko).tocsr()
        return ('sparse', K.tocsr())


def realify(M):
    """虚部全零的复数矩阵转实数（BLAS/eigh 提速 ~10×）。
    耗散（−iΓ/2 对角）存在时虚部非零，自动保留复数。"""
    if sp.issparse(M):
        if M.data.size and not np.any(np.imag(M.data)):
            return sp.csr_matrix((np.real(M.data), M.indices, M.indptr),
                                 shape=M.shape)
        return M
    arr = np.asarray(M)
    if np.iscomplexobj(arr) and not np.any(np.imag(arr)):
        return np.real(arr)
    return M


def embed(psi, setup, n_phys=None):
    """物理态 → 扩展空间中央光子块（n=0；嵌入时刻重构精确还原 ψ）。"""
    if n_phys is None:
        n_phys = setup.N2
    X = np.zeros(setup.dim, complex)
    off = n_phys * setup.p_center
    X[off:off + n_phys] = psi
    return X


def reconstruct_psi(setup, X, tq):
    """扩展态 → 物理振幅（(t,t') 投影 ψ_i = Σ_n X_{n,i}·e^{−inω t}）。"""
    Xm = np.asarray(X, complex).reshape(setup.P, setup.n_phys)
    return np.exp(-1j * setup.nphase * float(tq)) @ Xm


def physical_pops(setup, X, tq):
    """扩展态 → 物理布居（|ψ|²）。"""
    return np.abs(reconstruct_psi(setup, X, tq)) ** 2


def dense_decomp(K):
    """稠密段算符本征分解（Hermitian → eigh；否则一般 eig + 逆）。
    强制 ndarray 避免 numpy.matrix 广播问题。"""
    K_arr = np.asarray(K)
    if np.allclose(K_arr, K_arr.conj().T, rtol=0.0, atol=1e-10):
        evals, evecs = np.linalg.eigh(K_arr)
        return evals, evecs, evecs.conj().T
    evals, evecs = np.linalg.eig(K_arr)
    return evals, evecs, np.linalg.inv(evecs)


def prop_step(setup, hamiltonian_seg, ta, tb, X):
    """冻结段传播（稠密路径：本征分解精确指数）。"""
    dt = tb - ta
    evals, evecs, left = dense_decomp(hamiltonian_seg[1])
    a0 = np.asarray(left @ X).ravel()
    phase = np.asarray(np.exp(-1j * CONV * dt * evals)).ravel()
    return np.asarray(evecs) @ (a0 * phase)


# ============================================================
# Gauss–Legendre 节点缓存（缺陷修正求积；原 evolve_sambe._gl_nodes）
# ============================================================
_GL_CACHE = {}


def gl_nodes(n):
    """n 点 Gauss-Legendre 节点/权重（[−1,1]，缓存）。"""
    gl = _GL_CACHE.get(n)
    if gl is None:
        from numpy.polynomial.legendre import leggauss
        gl = leggauss(n)
        _GL_CACHE[n] = gl
    return gl


def frozen_seg_propagate(setup, ta, tb, X, h, groups, eigh_cache=None,
                         sparse_step=None):
    """纯冻结段传播（t73：单/两体同一实现）——固定 h 内部细分，每段中点
    K 对角化 + 精确指数（无缺陷修正；误差 = 段内包络变化，与 THz 解耦）。

    eigh_cache：[key, val] 可变容器——包络值键相同的相邻段共享分解
    （square 平台/全关区不再重复 eigh；仅 Hermitian 路径缓存）。键含
    **全部**波形（含两场变体光场 env——旧两体版只键控微波组，光场 env
    变化时会错用陈旧分解，此处一并修复）。
    sparse_step：稀疏 K 段传播策略 callable(K, dt, X) → X（单体注入
    expm_multiply；缺省稠密化 eigh——大 dim 调用方自慎）。
    """
    nsub = max(1, int(np.ceil((tb - ta) / float(h))))
    hh = (tb - ta) / nsub
    for _s in range(nsub):
        t1 = ta + _s * hh
        mid = t1 + 0.5 * hh
        kind, K = setup.hamiltonian_seg(mid, groups)
        if kind == 'diag':
            X = X * np.exp(-1j * CONV * hh * setup.diag)
            continue
        if kind == 'sparse' and sparse_step is not None:
            X = sparse_step(K, hh, X)
            continue
        if kind == 'sparse':
            K = K.toarray()
        if np.iscomplexobj(K) and np.any(np.imag(K) != 0):
            # 耗散（NonHermitian）→ 通用分解（不缓存）
            evals, evecs, left = dense_decomp(K)
            X = evecs @ ((left @ X) * np.exp(-1j * CONV * hh * evals))
            continue
        Kd = np.real(K)
        if eigh_cache is not None:
            key = tuple(
                round(env_at(wf, mid), 12)
                for g in groups for wf in _group_envs(g))
            if eigh_cache[0] == key and eigh_cache[1] is not None:
                evals, evecs = eigh_cache[1]
            else:
                evals, evecs = np.linalg.eigh(Kd)
                eigh_cache[0] = key
                eigh_cache[1] = (evals, evecs)
        else:
            evals, evecs = np.linalg.eigh(Kd)
        a0 = evecs.conj().T @ X
        X = evecs @ (a0 * np.exp(-1j * CONV * hh * evals))
    return X


def sector_sum_amp(phi, P, n_phys):
    """φ-帧物理振幅 = 相干扇区和 Σ_p φ[p·n_phys + i]（t73b 单/两体统一）。

    由 ψ_i = Σ_p e^{−iC·n_p·ω·t}·X[p,i]、X = e^{−iC·D·t}·φ、
    D[p,i] = E_i − n_p·ω 可得全部时间相位恰好对消：
    ψ_i = e^{−iC·E_i·t}·Σ_p φ[p,i]——全局相位不影响布居。
    注意：非相干版 Σ_p|φ[p,i]|² 丢掉 O(Ω/ω) 的扇区间交叉项
    （旧 mixed 单原子的系统误差）。
    """
    phi = np.asarray(phi, complex).reshape(P, n_phys)
    return phi.sum(axis=0)


def sector_sum_pops(phi, P, n_phys):
    """φ-帧物理布居 |Σ_p φ[p,i]|²（mixed 单/两体统一重构）。"""
    return np.abs(sector_sum_amp(phi, P, n_phys)) ** 2


# ============================================================
# 单体引擎
# ============================================================
# t80：删死导入 `_DENSE_MAX_PAIR`（从未接线，稠密上限一律由 `_DENSE_MAX` 决定）；
#      `MW_MAX_MHZ` 原有 6 处行内 `1e5` 副本，已改回引用本常量。
# M 判定的近共振带宽（MHz）：离共振 Rydberg-Rydberg 巨矩阵元（如光学频下
# 60S↔60P 的 Ω~19 GHz）不参与 r 判定——其物理贡献是二阶微扰（~1e-9 相对），
# 光子块阶数由与载频近共振的对决定（Mizuta 2025 / Kuwahara–Mori–Saito 2016
# 收敛界针对共振耦合算子范数；离共振对的 Sambe 收敛在 M=1 已足够）。
# 扩展维 ≤ 此值走稠密 eigh，否则稀疏 expm_multiply
# （2026-08-29 提到 2200：逐载频 M 后 22 态 3 载频 = 45 扇区×22 = 990 维，
#  M+1 探针 setup 75 扇区×22 = 1650 维——仍须稠密，否则掉进 expm_multiply
#  THz 对角爆炸。2200 维实对称 eigh ~0.5 s，可接受。）
# 包络采样（活性判断/恒常判断）
# Richardson 递归深度保护
# 临时调试日志（非 None 时记录 (ta, dt, rms)）
_DBG_LOG = None


# ============================================================
# 场构造（无 near_cutoff / 无 AC 注入 / 无 scatter——全部补丁机制切割）
# ============================================================
# ============================================================
# Sambe 扩展空间（t73：结构统一走 SambeSetup——单/两体同一实现）
# ============================================================
class _SambeSetup(SambeSetup):
    """单体兼容包装（几何/耦合/段算符全部继承统一实现）。

    基组 |i⟩⊗|n_1..n_G⟩，扁平索引 i + N·p（逐载频 M 混合进制张量积；
    理论依据 Ho–Chu 多模 Floquet + Mizuta 2025 截断误差上界——详见
    SambeSetup docstring）。
    """

    def __init__(self, E, groups, M):
        super().__init__(E, groups, M, dense_max=_DENSE_MAX)


def _seg_decomp(setup, groups, ta, tb):
    """段算符分解：中点全零包络 → 冻结对角（单体既有快路径）；
    否则装配 K(mid)（dense/sparse 由 SambeSetup 按扩展维自动分流）。

    ⚠ 2026-09-22 修（手册 §8.1 同族）：原实现只看**中点**是否恰为 0。若某段
    的中点落在包络的零区、而段内其实有场（窄脉冲整段包住、方波沿落在段内），
    旧实现返回 `('diag', None)` —— 该段**不带任何耦合、且不做缺陷修正**，
    场被静默丢掉。现在只有**整段**包络恒为 0 才走对角快路径；否则装配
    K(mid) 并由缺陷修正去积分段内真实的包络变化（K(mid) 在 env(mid)=0 时
    数值上仍等于 K_static，故不改变"中点确实无场"的那部分行为）。
    """
    mid = 0.5 * (ta + tb)
    for gi, g in enumerate(groups):
        if not setup._group_active[gi]:
            continue
        for wf in _group_envs(g):
            if env_at(wf, mid) != 0.0:
                return SambeSetup.hamiltonian_seg(setup, mid)
    # 中点全零：再确认**整段**是否真的没有场（廉价路径在前，故这里很少走到）
    for gi, g in enumerate(groups):
        if not setup._group_active[gi]:
            continue
        for wf in _group_envs(g):
            lo, hi = env_span(wf, ta, tb)
            if max(abs(lo), abs(hi)) > 0.0:
                return SambeSetup.hamiltonian_seg(setup, mid)
    return ('diag', None)


def _apply_prop(prop, setup, psi, ta, tq):
    """段传播 + (t,t') 重构：ψ(ta) → ψ(tq[])（(nq, N) 复矩阵）。

    重构 ψ_i(t) = Σ_p e^{i·nphase[p]·t}·φ_{p,i}(t)——Sambe 展开的物理投影。
    """
    tq = np.asarray(tq, float)
    if prop[0] == 'diag':
        ph = np.exp(-1j * CONV * np.outer(tq - ta, setup.E))   # (nq, N)
        return psi[None, :] * ph
    if prop[0] == 'dense':
        evals, evecs = prop[1]
        a0 = evecs.conj().T @ embed(psi, setup)
        dt = tq - ta
        A = np.exp(-1j * CONV * np.outer(evals, dt))           # (dim, nq)
        X = evecs @ (a0[:, None] * A)                           # (dim, nq)
        Xm = X.reshape(setup.P, setup.N, len(tq))
        # 重构 ψ_i(t) = Σ_n c_n(t)·e^{−inωt}（Sambe 展开，负相位）
        PH = np.exp(-1j * np.outer(setup.nphase, tq))           # (P, nq)
        return np.einsum('pq,piq->iq', PH, Xm).T
    # 稀疏路径：逐查询 expm_multiply（后备；大基组/多频场景）
    out = np.zeros((len(tq), setup.N), complex)
    X0 = embed(psi, setup)
    for k, t in enumerate(tq):
        X = expm_multiply(-1j * CONV * (t - ta) * prop[1], X0)
        Xm = X.reshape(setup.P, setup.N)
        out[k] = (np.exp(-1j * setup.nphase * t) @ Xm)
    return out


def _pops_of(ps):
    return np.abs(ps) ** 2


# ============================================================
# 光子块阶数：常数包络探针（单次对角化，截断差随时变包络的上界）
# ============================================================
def _const_env(c):
    """常数包络工厂（探针用；独立函数避免循环闭包陷阱）。"""
    return lambda t: np.full_like(np.asarray(t, float), c)


def _peak_const_groups(groups, T):
    """全部包络 → 峰值常数的镜像组（探针用）。"""
    tg = np.linspace(0.0, T, _ENV_PROBE_N)
    out = []
    for g in groups:
        peaks = [float(np.max(np.abs(np.asarray(wf(tg), float))))
                 for wf in g['envs']]
        out.append(dict(
            omega_mhz=g['omega_mhz'], As=list(g['As']),
            envs=[_const_env(pk) for pk in peaks],
            labels=g['labels']))
    return out


def _probe_pops(E, probe_groups, M, psi0, T):
    """探针场景单次对角化布居（五个采样时刻）。"""
    st = _SambeSetup(E, probe_groups, M)
    kind, K = st.hamiltonian_seg(0.5 * T, probe_groups)
    if kind == 'dense':
        prop = ('dense', np.linalg.eigh(K))
    else:
        prop = ('sparse', K)
    ps = _apply_prop(prop, st, np.asarray(psi0, complex), 0.0,
                     T * np.array([0.1, 0.3, 0.5, 0.7, 1.0]))
    return np.abs(ps) ** 2


def _group_res_peak(g, E_mhz, bw_mhz):
    """组内与载频**近共振**（|ΔE−ω|<bw）的对的最大 |Ω|；E_mhz None → 全局峰值。

    离共振 Rydberg-Rydberg 巨矩阵元（60S↔60P 在光学频 Ω~19 GHz，|ΔE−ω|~295 THz）
    被排除——其物理贡献为二阶微扰，光子块阶数只由共振对决定。"""
    if E_mhz is None:
        return max(float(np.abs(A).max()) for A in g['As'])
    E = np.asarray(E_mhz, float)
    peak = 0.0
    for A in g['As']:
        Anz = np.abs(A) > 1e-12
        rows, cols = np.nonzero(Anz)
        if rows.size == 0:
            continue
        det = np.abs((E[rows] - E[cols]) - g['omega_mhz'])
        m = det < bw_mhz
        if m.any():
            peak = max(peak, float(np.abs(A[rows[m], cols[m]]).max()))
    return peak


def _m_analytic(groups, tol, E_mhz=None):
    """逐载频解析下界：(r_g/4)^{2(M_g−1)} ≤ tol（r_g = 近共振对最大 Ω/ω）。

    返回与 groups 等长的 M 列表——**每组独立**：光学载频（近共振 Ω~104 MHz，
    r~3.5e-7）→ M=1（3 块，单光子阶即收敛）；微波 r~5e-4 → M=2（5 块）。
    离共振巨矩阵元（光学频 60S↔60P，Ω~19 GHz）不参与判定（_group_res_peak）。
    统一 M 会把光学拖到微波阶数（5³=125 扇区），逐载频 M=(1,1,2) → 45 扇区。
    """
    Ms = []
    for g in groups:
        vmax = _group_res_peak(g, E_mhz, M_EST_BW_MHZ)
        r = vmax / max(abs(g['omega_mhz']), 1e-9)
        M = _M_START - 1                      # 从 M=1（3 块）起步
        if r > 0.0:
            # M=1 的截断误差 ~ (r/4)²（单光子阶，|k|≥2 谐波）；
            # 若已 ≤ tol 停留 M=1；否则按 (r/4)^{2(M−1)} 升阶。
            if (r / 4.0) ** 2 > tol:
                M = 2
                while (r / 4.0) ** (2 * (M - 1)) > tol and M < _M_MAX:
                    M += 1
        Ms.append(max(1, M))
    return Ms


# ============================================================
# 连续共振判据（2026-11-25）：M 不足必须报错，不许静默截掉整条路径
# ============================================================
# 背景（两例同源，均已复现）：
#  ① 三能级等间隔梯子（Ω/ω=5e-6）：|0⟩→|1⟩→|2⟩ 用**同一载频**连续两步严格
#     共振，解析上最高态布居 = 1；M=1 只留 |n|≤1，第 2 块被截 ⇒ 最高态布居
#     = 0，而范数偏差 <1e-14（"看起来正常"）。旧 `_m_analytic` 只看**单条**
#     近共振对的 Ω/ω（r=5e-6 ⇒ (r/4)²=1.6e-12 ≤ tol ⇒ M=1），且 r<1e-5 时
#     连 M vs M+1 探针都跳过（见 `evolve_sambe` 的 `if r_g < 1e-5: continue`）
#     ⇒ 静默给出定性错误。
#  ② 里德堡红线 STIRAP（docs/EL红线段STIRAP异常-最小复现.md 的 22 态最小例）：
#     60S 被 6P→60S（δ=0.045 MHz、Ω=30 MHz）共振送达**块 +1**，而 60S 与 60P
#     近简并（Δ≈17.2 GHz ≪ ω=295.7 THz）且被同一载频强耦合（Ω≈5.5 THz）。
#     块 +1 上的 60S 只在 n=0 侧有 60P 的伙伴，n=+2 侧伙伴被 M=1 截掉 ⇒ 单边
#     二阶移 (Ω/2)²/|Δ−ω| ≈ 2.6e4 MHz 无对照项抵消，把两光子共振整体推走
#     ⇒ 60S 布居 3e-6（M=2：0.9995）。`_group_res_peak` 只按 |ΔE−ω|<20 GHz
#     采样，恰好把这对 ∝n² 的强耦合判成"离共振、M=1 够用"。
# 判据（都是**可算的量**，与 tol / 探针无关）：
#  A **连续共振链**：同载频存在 k≥2 步、每步 |δ|≤η·Ω 的跃迁，净光子块偏移 k。
#     M 必须 ≥k，否则第 k 块被截、整条路径消失（误差 O(1)，不是 (Ω/ω)^k）。
#  B **近简并装扮**：两态近简并（|ΔE| ≤ ω/2，同属块 0 带）又被同一载频强耦合
#     时，它们 ±1 块上的"反向伙伴"必须成对出现才互相抵消；M=1 只留 |n|≤1，
#     两态 ±1 分量各自需要的 ±2 伙伴被截 ⇒ 单边二阶移 S = (Ω/2)²/|δ| 没有对照
#     项。判定显著：S ≥ θ·Ω_res（相对相干驱动是 O(1) 失谐），或两光子相位
#     2·S·CONV·T ≥ 1 rad（STIRAP 对两光子失谐的敏感度是 1/T 级，远小于 Ω_res）
#     ⇒ 两光子共振被整体推走 ⇒ M 至少要 2。
#     前置条件：这对里至少一个态在"可达集"内（从初态出发、经各载频近共振步
#     能走到的态）——否则它根本不参与动力学，不许报（否则普通基组会被误拦）。
# 达到判据的 M 若已由探针/用户给出，就照常算（"算得对"）；否则**报错**
# （"算不了"），绝不自动升 M——升阶会静默变慢/爆维（扇区数 Π(2M_g+1)）。
_M_CHAIN_ETA = 2.0      # 单步"有效共振"判据：|δ| ≤ η·Ω（η=2 ⇒ 转移效率 ≥1/5）
_M_DRESS_RATIO = 1.0    # 近简并装扮判据①：单边二阶移 ≥ θ·Ω_res ⇒ O(1) 失谐
_M_DRESS_PHASE_RAD = 1.0  # 判据②：单边移累计的两光子相位 ≥1 rad ⇒ 共振被推走
# 两体连续共振判据的规模上限（**两体扩展态数 N²**）：判据本身 O(nnz(K2_w) +
# N²·(2M+1))，但 BFS 的 parent/store 是 Python 容器；超过这个规模先跳过并
# **大声记日志**（不静默），M 仍由 `_pair_m_probe` 负责。
_PAIR_BLOCK_CHECK_MAX = 4096


class PhotonBlockOrderError(ValueError):
    """光子块阶数不足：检测到需要更大 M 的谱结构，而当前 M 会静默截断它。"""


def _cap_violation_message(ks, kinfo):
    """所需阶数超过 `_M_MAX`：不是"慢/费内存"，是根本表示不了。"""
    kmax = max(ks)
    return (
        f'光子块阶数不足：检测到 {kmax} 阶连续共振/近简并装扮，'
        f'超过光子块上限 _M_MAX={int(_M_MAX)} ⇒ 本引擎无法表示该谱结构；'
        f'请减小基组或拆分载频（不自动升 M：升阶会静默变慢/爆维）。\n'
        f'逐载频所需 k={ks}：' + '；'.join(
            f'载频 {inf["omega"]:.6g}MHz（k_chain={inf["k_chain"]}，'
            f'k_dress={inf["k_dress"]}）' for inf in kinfo))


def _coupling_entries(g, n):
    """组内非零耦合（上三角）：(I, J, Ω)，Ω = max_w |A_w[i,j]|（MHz）。

    dense/sparse 通用：
      · 单体：A 是 N×N 稠密 → 向量化 `np.maximum`（对称化后取上三角）；
      · 两体：K2_w 是 N²×N² **稀疏** → 只遍历非零，**绝不 densify**
        （N=100 时 N²×N² 稠密矩阵要 800 MB）。这一条让同一判据能用在两体。
    """
    mats = _group_mats(g)
    if not mats:
        return (np.zeros(0, int), np.zeros(0, int), np.zeros(0.0))
    if all(not sp.issparse(A) for A in mats):
        acc = np.zeros((n, n))
        for A in mats:
            arr = np.abs(np.asarray(A, float))
            acc = np.maximum(acc, np.maximum(arr, arr.T))   # 对称化（厄米）
        I, J = np.nonzero(np.triu(acc, 1))
        return (I.astype(int), J.astype(int), acc[I, J])
    best = {}
    for A in mats:
        coo = (A if sp.issparse(A)
               else sp.csr_matrix(np.asarray(A, float))).tocoo()
        for i, j, v in zip(np.asarray(coo.row, int), np.asarray(coo.col, int),
                           np.abs(np.asarray(coo.data, float))):
            if i == j or v <= 0.0:
                continue
            key = (int(i), int(j)) if i < j else (int(j), int(i))
            if v > best.get(key, 0.0):
                best[key] = float(v)
    if not best:
        return (np.zeros(0, int), np.zeros(0, int), np.zeros(0.0))
    keys = list(best)
    return (np.array([k[0] for k in keys], int),
            np.array([k[1] for k in keys], int),
            np.array([best[k] for k in keys], float))


def _resonant_edges(E, g, eta=_M_CHAIN_ETA):
    """近共振单步 (i,j,s)：|E_j−E_i−s·ω| ≤ η·Ω_ij（s=±1 为块偏移）。

    返回 (edges, entries, ores)：edges=(i,j,s) 有向（光子块沿 s 走一格）；
    entries=(I,J,Ω) 上三角（供判据 B 用）；ores=参与近共振步的最大 Ω。
    判据用 Ω 的峰值（不看包络时刻），偏保守（此刻包络为 0 的边也算）。
    """
    E = np.asarray(E, float).ravel()
    w = float(g['omega_mhz'])
    I, J, Om = _coupling_entries(g, E.size)
    edges = []
    ores = 0.0
    for i, j, om in zip(I, J, Om):
        d = float(E[j] - E[i])
        hit = False
        if abs(d - w) <= eta * om:
            edges.append((int(i), int(j), 1))
            edges.append((int(j), int(i), -1))
            hit = True
        if abs(d + w) <= eta * om:
            edges.append((int(i), int(j), -1))
            edges.append((int(j), int(i), 1))
            hit = True
        if hit:
            ores = max(ores, float(om))
    return edges, (I, J, Om), ores


def _required_blocks(E, groups, psi0, labels=None, T=None):
    """逐载频所需最小光子块 k_g（判据见本节开头）。返回 (ks, info)。

    ks[gi] ≥ 2 ⇒ 该载频存在"单条近共振对判据"看不见的块结构；若最终
    M_{gi} < ks[gi]，必须报错（否则静默截断，范数仍守恒、结果定性错误）。
    info[gi] 带上证据（链路径 / 装扮对 / 单边二阶移），供错误消息引用。
    T : 运行时长（ns）。给了才启用"累计两光子相位 ≥1 rad"这条判据
        （相位 = 2·S·CONV·T，差模；STIRAP 对两光子失谐的敏感度是 1/T 级）。
    计算量 O(N² + N·Π(2M+1))，N=物理态数；在 M 判定阶段一次完成。
    """
    E = np.asarray(E, float).ravel()
    n = E.size
    if labels is None:
        labels = [f'#{i}' for i in range(n)]
    KMAX = int(_M_MAX) + 1
    psi = np.abs(np.asarray(psi0, complex).ravel())
    if psi.size != n:
        raise ValueError(f'psi0 长度 {psi.size} != 物理态数 {n}')
    # 起点 = 初态占用态；再按"任意组的近共振步"做可达闭包——链可以从别
    # 的载频送进来的态起步（如红线链从蓝线送达的 6P 起步）。
    reach = {int(i) for i in np.nonzero(psi > 1e-6)[0]}
    per_g = [_resonant_edges(E, g, _M_CHAIN_ETA) for g in groups]
    changed = True
    while changed:
        changed = False
        for edges, _en, _or in per_g:
            for (i, j, _s) in edges:
                if i in reach and j not in reach:
                    reach.add(j)
                    changed = True
    ks, info = [], []
    for gi, g in enumerate(groups):
        edges, (Ie, Je, Oe), ores = per_g[gi]
        w = float(g['omega_mhz'])
        outs = [[] for _ in range(n)]
        for (i, j, s) in edges:
            outs[i].append((j, s))
        # 每个组独立 BFS：状态 × 有符号块偏移（起点块 0）
        seen = np.zeros((n, 2 * KMAX + 1), bool)
        store = [(i, 0, -1, 0) for i in reach]        # (态, n, 父态, 父n)
        for i, nn, _pi, _pn in store:
            seen[i, nn + KMAX] = True
        parent = {}
        head = 0
        while head < len(store):
            i, nn, _pi, _pn = store[head]
            head += 1
            for (j, s) in outs[i]:
                n2 = nn + s
                if abs(n2) > KMAX:
                    continue
                if not seen[j, n2 + KMAX]:
                    seen[j, n2 + KMAX] = True
                    parent[(j, n2)] = (i, nn)
                    store.append((j, n2, i, nn))
        kchain = 0
        frontier = None
        # 每个态可达的**有符号**块偏移（未到达的态记 0）；只用于取最长链路径
        npos = np.zeros(n, int)
        nneg = np.zeros(n, int)
        for i in range(n):
            nz = np.nonzero(seen[i])[0]
            if nz.size == 0:
                continue
            npos[i] = int(nz.max() - KMAX)
            nneg[i] = int(nz.min() - KMAX)
            kk = max(int(npos[i]), int(-nneg[i]))
            if kk > kchain:
                kchain = kk
        kchain = int(min(kchain, KMAX))
        # 最长链的路径（供消息引用；优先"向上吸收"方向，回溯到起点）
        if kchain > 0:
            cand = [i for i in range(n) if npos[i] == kchain]
            if not cand:
                cand = [i for i in range(n) if -nneg[i] == kchain]
            for i in cand[:1]:
                nn = int(npos[i]) if npos[i] == kchain else int(nneg[i])
                path = [i]
                cur = (i, nn)
                while cur in parent and len(path) <= KMAX + 1:
                    cur = parent[cur]
                    path.append(cur[0])
                path.reverse()
                frontier = path
        # 判据 B：近简并强耦合对（同块带的伙伴）
        # 对任意对 (j,p)：|E_p−E_j| ≤ ω/2（两态同属块 0 带，±1 块上是彼此的
        # "反向伙伴"）。M=1 只留 |n|≤1：块 0 上的成对抵消还在，但两态的 ±1
        # 分量各自需要的 ±2 伙伴被截 ⇒ 单边二阶移 (Ω/2)²/|δ| 无对照项。
        # δ 取该对到载频的最小失谐（|Δ∓ω|）；本步若仍"有效共振"则归判据 A。
        # 驱动尺度 Ω_res = 本组**参与近共振步**的最大耦合（不是 20 GHz 窗里的
        # 峰值——那会把 ∝n² 的强耦合伙伴自己算成"驱动"，比值恒 <1 反而不报）。
        kdress, dress = 0, None
        for j0, p0, om0 in zip(Ie, Je, Oe):
            j, p, om = int(j0), int(p0), float(om0)
            if (j not in reach) and (p not in reach):
                continue            # 两态都没被任何载频送达 ⇒ 不参与动力学
            delta = abs(float(E[p] - E[j]))
            if delta > 0.5 * abs(w):
                continue            # 非同块带：±1 伙伴本就在窗内，成对抵消
            d = min(abs(float(E[p] - E[j]) - w),
                    abs(float(E[p] - E[j]) + w))
            if d <= _M_CHAIN_ETA * om:
                continue            # 仍是共振步 ⇒ 判据 A 管
            shift = (0.5 * om) ** 2 / max(d, 1e-12)     # MHz（单边二阶移）
            phase = (2.0 * shift * CONV * float(T)
                     if (T is not None and T > 0) else 0.0)
            sig = ((ores > 0.0 and shift >= _M_DRESS_RATIO * ores)
                   or phase >= _M_DRESS_PHASE_RAD)
            if sig:
                kdress = 2
                if dress is None or shift > dress[2]:
                    dress = (j, p, shift, int(delta), om, phase)
        kg = max(1, int(kchain), int(kdress))
        kg = int(min(kg, KMAX))
        ks.append(kg)
        info.append(dict(k=kg, k_chain=kchain, k_dress=kdress, omega=w,
                         res=ores, chain=frontier, dress=dress,
                         labels=labels))
    return ks, info


def _block_shortfall_message(ks, info, Ms, explicit):
    """构造"光子块阶数不足"的错误文案（点明 k、证据、怎么显式设）。"""
    parts = []
    kmax = 1
    for gi, inf in enumerate(info):
        k = ks[gi]
        if k <= Ms[gi]:
            continue
        kmax = max(kmax, k)
        if inf['k_chain'] >= inf['k_dress'] and inf['chain']:
            chain = '→'.join(inf['labels'][i] for i in inf['chain'])
            parts.append(
                f"载频 {inf['omega']:.6g} MHz：检测到 {inf['k_chain']} 阶连续共振"
                f"（{chain}，每步 |δ|≤{_M_CHAIN_ETA:g}·Ω），"
                f"M={Ms[gi]} 只保留 |n|≤{Ms[gi]} 的光子块 ⇒ 第 "
                f"{inf['k_chain']} 块被截断，整条路径静默消失")
        elif inf['dress'] is not None:
            j, p, shift, delta, om, phase = inf['dress']
            parts.append(
                f"载频 {inf['omega']:.6g} MHz：态 {inf['labels'][j]} 与 "
                f"{inf['labels'][p]} 近简并（Δ={delta:g} MHz ≪ ω）且被同一载频"
                f"强耦合（Ω={om:.3g} MHz）⇒ M={Ms[gi]} 只有 |n|≤{Ms[gi]} 块，"
                f"两态的 ±1 分量所需的 ±2 伙伴被截：单边二阶移 "
                f"(Ω/2)²/|δ|≈{shift:.3g} MHz（≥{_M_DRESS_RATIO:g}·Ω_res"
                f"={inf['res']:.3g} MHz，或累计两光子相位 "
                f"2S·T≈{phase:.3g} rad ≥{_M_DRESS_PHASE_RAD:g}），"
                f"两光子共振被整体推走")
        else:
            parts.append(
                f"载频 {inf['omega']:.6g} MHz：检测到 {k} 阶块结构，"
                f"M={Ms[gi]} 不足")
    head = ('显式 per_freq_M 小于检测到的块阶数'
            if explicit else '自动选阶 M 小于检测到的块阶数')
    body = '；\n  '.join(parts)
    cap = ''
    if kmax > int(_M_MAX):
        cap = (f"\n注意：所需 k={kmax} 超过光子块上限 _M_MAX={int(_M_MAX)}，"
               f"本引擎无法表示该谱结构——请减小基组或拆分载频。")
    if explicit:
        ask = (f'请把 per_freq_M 改到 ≥{kmax}'
               f'（逐载频 per_freq_M={[max(1, k) for k in ks]}；或运行级 '
               f'solve.PER_FREQ_M={kmax}）')
    else:
        ask = (f'请**显式设 M≥k**：单原子 sambe 传 per_freq_M={kmax}'
               f'（逐载频 {[max(1, k) for k in ks]}；或运行级 '
               f'solve.PER_FREQ_M={kmax}）')
    return (
        f"光子块阶数不足（{head}）：\n  {body}。\n"
        f"当前 M={Ms}，需要 M≥{[max(1, k) for k in ks]}（逐载频）。"
        f"{cap}\n"
        f"{ask}。不自动升 M：升阶会静默变慢/爆维"
        f"（扇区数 Π(2M_g+1)），且截断误差不是范数误差——范数守恒也看不出错。")


def setup_P(Ms):
    """逐载频 M 列表 → 扇区数 Π(2M_g+1)。"""
    p = 1
    for m in Ms:
        p *= (2 * int(m) + 1)
    return p


# ============================================================
# 包络自适应分段主驱动（冻结中点精确指数 + Richardson 外推 + 减半控制）
# ============================================================
# Gauss–Legendre 节点缓存收归 sambe（t73）；此处别名保持旧导出点
from .sambe import gl_nodes as _gl_nodes, _GL_CACHE  # noqa: E402

from .static_atom import MW_MAX_MHZ


# ==== 本模块的参数（就地定义；Param 声明“值+元数据”同处，protocol.engine_params() 扫出全表）====
# 透明子类：下列名字**本身就是那个值**（int/float/tuple），读点无需改（见 param.py）。
M_EST_BW_MHZ = Param(2e4, 'M 估计的 r 取样窗', unit='MHz', tier='run')
_DENSE_MAX = Param(2200, '稠密 eigh 上限；扩展维 ≤ 本值走稠密 eigh，否则稀疏 expm_multiply', tier='internal')
_DT_MIN_FRAC = Param(2e5, '自适应细分下限分数；绝对下限 = T/本值（防无限细分）', tier='internal')
_ENV_PROBE_N = Param(2001, 'sambe 包络探针点数；包络活性/恒常判断采样点数', tier='internal')
_M_MAX = Param(8, '光子块 M 上限；截断上限；达上限会记“截断误差可能 > tol”警告', tier='internal')
_M_START = Param(2, '光子块 M 起点；M 自适应起点（实际自 M=_M_START−1 起步）', tier='internal')
_NODE_LADDER = Param((16, 32, 64, 128), '求积节点阶梯；Volterra/GL 求积节点阶梯', tier='internal')
_SPARSE_MAX_DEPTH = Param(4, '稀疏二分深度上限；稀疏自适应二分递归深度上限（正常 ≤3）', tier='internal')
_SPARSE_SEG_MAX = Param(50000, '稀疏分段上限；稀疏自适应细分总段数上限（防爆炸卡死）', tier='internal')
_VOLT_MAX_ITER = Param(60, 'GMRES 迭代上限；GMRES 求解上限迭代数', tier='internal')
_VOLT_PICARD_FRAC = Param(0.05, 'GMRES 容差比；GMRES atol = tol × 本值（Picard 残差容差比）', tier='internal')
_VOLT_PRE_SWEEPS = Param(8, '预条件扫掠次数；预条件因果（cumsum）Picard 扫掠次数', tier='internal')


def _frozen_apply(evals, evecs, a0, ta, tq):
    """冻结传播子作用：e^{−iC K(c_mid)(tq−ta)}·X(ta)。"""
    return evecs @ (a0 * np.exp(-1j * CONV * evals * (tq - ta)))


def _defect_sweep(setup, groups, ta, tb, nodes, ws, evals, evecs,
                  psi_nodes):
    """单次缺陷扫描（本征基可分离形式，O(dim·n)）：

    δ(t) = −iC∫_{ta}^{t} U_f(t,s)·ΔK(s)·ψ(s) ds，
    本征基分量 δ_r(t) = −iC·e^{−iCε_r t}·S_r，
    S_r = Σ_q w_q·e^{+iCε_r t_q}·(evecs†·ΔK(t_q)·ψ(t_q))_r——对固定节点组
    一次求和即得任意目标时刻的 δ（无嵌套）；节点级 δ 满足 Volterra 上限
    （仅用 ≤ 该节点的求积点，累积和实现）。返回 (S, delta_nodes)：
    S = 全区间和（供目标时刻求值）。
    """
    nodes = np.asarray(nodes, float)
    ws = np.asarray(ws, float)
    Psi = np.asarray(psi_nodes, complex)                 # (n, dim)
    V = np.zeros_like(Psi)
    mid = 0.5 * (ta + tb)                                  # 段中点（用于逐波修正）
    for g, Kc_list in zip(groups, setup.Kc_dense):
        if Kc_list is None:
            continue
        # 逐波配对：dc_w(q) = env_w(nodes[q]) − env_w(mid)，乘对应 Kcw（修复合并bug）
        V_g = np.zeros_like(Psi)
        has_active = False
        for wf, Kcw in zip(_group_envs(g), Kc_list):
            dc_w = np.asarray(wf(nodes), float) - env_at(wf, mid)
            if Kcw is not None and np.max(np.abs(dc_w)) > 1e-14:
                V_g = V_g + dc_w[:, None] * (Psi @ Kcw.T)
                has_active = True
        if has_active:
            V = V + V_g
    G = V @ evecs.conj()                                 # (n, dim) evecs†·v_q
    Ph = np.exp(1j * CONV * np.outer(evals, nodes))     # (dim, n)
    Csum = np.cumsum(Ph * (G * ws[:, None]).T, axis=1)   # (dim, n) 累积和
    S = Csum[:, -1]                                      # 全区间和（本征基）
    Phn = np.exp(-1j * CONV * np.outer(evals, nodes))   # (dim, n)
    # 节点级 δ（物理基，满足 Volterra 上限）
    delta_nodes = (evecs @ (-1j * CONV * (Phn * Csum))).T   # (n, dim)
    return S, delta_nodes


def _defect_at(setup, S, evals, evecs, tq):
    """由缺陷扫描结果 S（本征基）求物理基 δ(tq)。"""
    return evecs @ (-1j * CONV * np.exp(-1j * CONV * evals * tq) * S)


def _propagate_adaptive(setup, groups, psi0, t_grid, tol, progress_arr, log,
                        frozen_h_ns=None):
    """自适应分段演化：全程在 Sambe 扩展空间连续传播（边界不重嵌入，
    无微运动泄漏；幺正守恒），仅在输出时刻投影物理态。

    段传播 = 冻结中点精确指数 + Duhamel 缺陷修正（真实包络差在段内 Gauss
    求积，块对角载波相位由冻结指数精确承载）；求积节点数自适应倍增（被积
    函数含本征拍频振荡，节点须解析），节点加密差即误差估计：≤ tol 接受，
    否则真中点细分（细分同时降低所需节点数）——可细分到输出网格以下，
    直到残差 ≤ tol 或触及绝对下限。

    **frozen_h_ns（t36 方案 1）**：>0 时切换"纯冻结"模式——固定 h 内部细分，
    每段只做中点对角化 + 精确指数（无缺陷修正/无 Gauss 节点/无 Richardson）。
    缺陷修正的 Gauss 核含 THz 光子块本征跨度 → 在 THz 场景段被细分到
    h_floor 仍不收敛；纯冻结误差 = 段内包络变化（σ 缓变场景 h=1ns 布居
    偏差 ~1e-7），与 THz 解耦。默认 None = 原缺陷路径（行为不变）。
    """
    T = float(t_grid[-1])
    t = np.asarray(t_grid, float)
    N = setup.N
    psi0 = np.asarray(psi0, complex)
    pops = np.zeros((len(t), N))
    pops[0] = _pops_of(psi0)
    report = dict(n_segments=0, max_richardson_diff=0.0, dt_min_hit=False,
                  sparse_uncontrolled=False, max_norm_dev=0.0)
    if frozen_h_ns is not None and frozen_h_ns > 0:
        report['frozen_h_ns'] = float(frozen_h_ns)
    h_floor = max(T / _DT_MIN_FRAC, 1e-9)

    def _propagate_seg(ta, tb, X):
        """自适应传播 X(ta) → X(tb)（无输出；返回修正后链状态）。"""
        if progress_arr[1] != 0.0:
            raise RuntimeError('用户取消')
        if frozen_h_ns is not None and frozen_h_ns > 0:
            # t36/t73：纯冻结——共享实现（t73 起带 eigh 缓存：包络键相同
            # 的相邻段共享分解；稀疏段仍走单体 expm_multiply 策略）
            nsub = max(1, int(np.ceil((tb - ta) / float(frozen_h_ns))))
            report['n_segments'] += nsub
            if not setup.dense:
                report['sparse_uncontrolled'] = True
            return frozen_seg_propagate(
                setup, ta, tb, X, frozen_h_ns, groups,
                sparse_step=lambda K, dt, Xk: expm_multiply(
                    -1j * CONV * dt * K, Xk))
        dec = _seg_decomp(setup, groups, ta, tb)
        if dec[0] == 'diag':
            report['n_segments'] += 1
            return X * np.exp(-1j * CONV * (tb - ta) * setup.diag)
        kind, K = dec
        if kind == 'sparse':
            # ⚠ 稀疏路径**没有误差控制**（2026-09-22，手册 §8.12）：`expm_multiply`
            # 不接受 tol，这里既不细分也不记 est ⇒ `error_report` 里的 tol /
            # max_richardson_diff 会**看起来收敛**而实际精度由 scipy 默认容差决定。
            # 两体侧有 EP6 保护（dt_min_hit + 明确报错），单体侧没有 ⇒ 至少**如实记账**。
            report['sparse_uncontrolled'] = True
            report['n_segments'] += 1
            return expm_multiply(-1j * CONV * (tb - ta) * K, X)
        evals, evecs = np.linalg.eigh(K)
        a0 = evecs.conj().T @ X

        def frozen_at(tq):
            return _frozen_apply(evals, evecs, a0, ta, tq)

        psi_prev = None
        psi_out = frozen_at(tb)
        est = 0.0
        # 核查报告 B3 的**保守处置**（第三方 N4 指出我上一版改法有问题）：
        # 该阶梯的语义是"相邻两档之差 ≤ tol 即接受**后一档**"——起点从 32 降到 16
        # 会让典型路径由"返回 64 点"变成"返回 32 点"（少一档、且多付一次 16 点
        # 求解）⇒ 那是**单体引擎的数值行为变化**，必须重跑单体锚才敢动。
        # 故单体**保持原状**；`_NODE_LADDER` 只作用于两体（B3 要修的本是"改参数
        # 只在一半生效"，此处以注释/文档说明为准，不擅自改数值行为）。
        for n_nodes in (32, 64, 128):
            glx, glw = _gl_nodes(n_nodes)
            nodes = ta + 0.5 * (tb - ta) * (glx + 1.0)
            ws = 0.5 * (tb - ta) * glw
            # 节点冻结态（批量）
            F = evecs @ (a0[:, None] * np.exp(
                -1j * CONV * np.outer(evals, nodes - ta)))   # (dim, n)
            psi_nodes = F.T
            # 两级缺陷扫描：一级用冻结被积态，二级用修正后节点态（Volterra）
            S1, d_nodes1 = _defect_sweep(
                setup, groups, ta, tb, nodes, ws, evals, evecs,
                psi_nodes)
            S2, _ = _defect_sweep(
                setup, groups, ta, tb, nodes, ws, evals, evecs,
                psi_nodes + d_nodes1)
            psi_out = frozen_at(tb) + _defect_at(setup, S2, evals, evecs, tb)
            if psi_prev is not None:
                est = float(np.linalg.norm(psi_out - psi_prev))
                if est <= tol:
                    break
            psi_prev = psi_out
        if est > tol and (tb - ta) > h_floor:
            tm = 0.5 * (ta + tb)
            Xm = _propagate_seg(ta, tm, X)
            return _propagate_seg(tm, tb, Xm)
        report['max_richardson_diff'] = max(
            report['max_richardson_diff'], est)
        report['n_segments'] += 1
        if est > tol:
            report['dt_min_hit'] = True
        if _DBG_LOG is not None:
            _DBG_LOG.append((ta, tb - ta, est))
        return psi_out

    X = embed(psi0, setup)
    tprev = 0.0
    for i in range(1, len(t)):
        progress_arr[0] = min(tprev / T, 0.999)
        X = _propagate_seg(tprev, float(t[i]), X)
        ps = reconstruct_psi(setup, X, t[i])
        p = _pops_of(ps)
        pops[i] = p
        report['max_norm_dev'] = max(report['max_norm_dev'],
                                    float(abs(p.sum() - 1.0)))
        tprev = float(t[i])
    psi_f = reconstruct_psi(setup, X, T)
    progress_arr[0] = 1.0
    return pops, psi_f, report


def _env_all_constant(groups, T):
    """所有包络在 [0,T] 上是否恒常（决定"一次对角化覆盖全时刻"的快路径）。

    ⚠ 2026-09-22 修（手册 §8.1）：原实现是
        `np.ptp(wf(np.linspace(0.0, T, 64))) > 1e-9`
    ——固定 64 点对**窄脉冲是盲的**（实测 T=620/σ=0.5：64 点 ptp=9.3e-22，
    真实 ptp=1.0）⇒ 误判恒常 ⇒ 整窗按中点包络（=脉冲峰）的 CW 算。
    现在走 `field_build.env_is_const`（Wave 包络解析精确，见 `env_span`）。
    """
    for g in groups:
        for wf in g['envs']:
            if not env_is_const(wf, 0.0, float(T)):
                return False
    return True


# ============================================================
# 单次全传播（给定光子块阶数；供主入口与 M 收敛对比）
# ============================================================
def _run_sambe(E, groups, M, psi0, t, tol, progress_arr, log,
               frozen_h_ns=None):
    """返回 (pops, psi_f, report, setup)。frozen_h_ns：t36 纯冻结模式段长。"""
    setup = _SambeSetup(E, groups, M)
    T = float(t[-1])
    if _env_all_constant(groups, T):
        # 全常数包络 → 单次扩展空间对角化（成本与时长无关）
        kind, K = setup.hamiltonian_seg(0.5 * T)
        if kind == 'dense':
            prop = ('dense', np.linalg.eigh(K))
        elif kind == 'sparse':
            prop = ('sparse', K)
        else:
            prop = ('diag', None)
        ps = _apply_prop(prop, setup, psi0, 0.0, t)
        pops = np.abs(ps) ** 2
        report = dict(n_segments=1, max_richardson_diff=0.0,
                      dt_min_hit=False,
                      sparse_uncontrolled=(prop[0] == 'sparse'),
                      max_norm_dev=float(np.max(
                          np.abs(pops.sum(axis=1) - 1.0))))
        return pops, ps[-1], report, setup
    pops, psi_f, report = _propagate_adaptive(
        setup, groups, psi0, t, tol, progress_arr, log, frozen_h_ns)
    return pops, psi_f, report, setup


# ============================================================
# 主入口：method='exact'（无耗散；含耗散转参考路径）
# ============================================================
def evolve_sambe(states, fields, psi0, t_grid, tol=1e-6, decays=None,
                 progress_arr=None, log=None, record_amp=False,
                 E_shift=None, frozen_h_ns=None, per_freq_M=None):
    """第一性原理单原子含时演化（无模型近似）。

    fields : kind='exact' 场列表（build_fields_exact 输出或手工同构）
    tol    : 布居容差（包络冻结 + 光子块截断两处共用）
    decays : 非空 → 转 evolve_reference（Lindblad，第一期执行路径）
    frozen_h_ns : t36 方案 1——>0 时启用"纯冻结分段"（砍缺陷修正，固定
        段长 h；适合 THz 光子块 × 时变包络场景如 STIRAP，缺陷修正的
        Gauss 核在 THz 本征跨度下死局）。None = 原缺陷路径（默认不变）。
    per_freq_M : 逐载频光子块阶数**显式给定**（int 全体 / [int,…] 逐组）。
        None = 自动（`_m_analytic` 解析下界 + M vs M+1 探针）。显式给定后
        不再探针；若小于 `_required_blocks` 的连续共振阶数 → 报错（不静默
        截断）。这是"检测到 k 阶连续共振、请显式设 M≥k"的入口。
    返回 dict(t, pops, states, om_mhz, method='exact', backend, loss,
              error_report, [psi_amp | rho])——与 evolve.evolve 同构。

    2026-11-25：M 判定后加**连续共振判据**（`_required_blocks`）——自动/
    显式 M 小于所需块阶数时抛 `PhotonBlockOrderError`，不再静默给出 0。
    """
    from .coupling import stage_progress
    log = log or (lambda *a: None)
    t = np.asarray(t_grid, float)
    if progress_arr is None:
        progress_arr = np.zeros(3)
    stage_progress(progress_arr, 0, 0.0)     # 阶段 0：M 判定/探针/装配
    _validate_fields(fields)
    psi0v = as_vector(states, psi0)

    if decays:
        log(f'[exact] 含 {len(decays)} 个衰变通道 → 转参考路径'
            '（H0 相互作用绘景 + 自适应主方程积分，同为第一性原理）')
        if frozen_h_ns is not None and frozen_h_ns > 0:
            log('[exact] frozen_h_ns 对参考路径无效（自适应步长），已忽略')
        from .evolve_reference import evolve_reference   # t74：独立模块
        return evolve_reference(states, fields, psi0v, t, decays=decays,
                                progress_arr=progress_arr,
                                record_amp=record_amp, E_shift=E_shift)

    E = np.array([s['E_mhz'] for s in states], float)
    if E_shift is not None:
        E = E + np.asarray(E_shift, float)
    E = E - float(E.min())                    # 公共偏移 = 全局相位（精确等价）

    if not fields:
        stage_progress(progress_arr, 2, 1.0)
        pops = np.zeros((len(t), len(states)))
        pops[:] = _pops_of(psi0v)
        out = dict(t=t, pops=pops, states=states, om_mhz=[],
                   method='exact', backend='none', loss=np.zeros(len(t)),
                   error_report={'n_segments': 0, 'photon_blocks': {},
                                 'max_richardson_diff': 0.0})
        if record_amp:
            out['psi_amp'] = psi0v.copy()
        return out

    groups = group_by_freq(fields)
    T = float(t[-1])
    tol = float(tol)
    G = len(groups)

    # ---- 连续共振判据：所需最小块阶数（与 tol/探针无关的谱结构量）----
    # k_g ≥2 ⇒ 单光子阶判据看不见的块结构；最终 M_g < k_g = 静默截断 ⇒ 报错。
    ks, kinfo = _required_blocks(E, groups, psi0v,
                                 [s.get('label', f'#{i}')
                                  for i, s in enumerate(states)], T=T)
    if any(k > int(_M_MAX) for k in ks):
        # 所需阶数超过引擎上限：不是"探针慢/费内存"，是根本表示不了
        stage_progress(progress_arr, 2, 1.0)
        raise PhotonBlockOrderError(_cap_violation_message(ks, kinfo))

    # ---- 光子块收敛：显式 per_freq_M 优先，否则逐载频常数包络探针 ----
    if per_freq_M is not None:
        if isinstance(per_freq_M, (list, tuple, np.ndarray)):
            Ms = [int(m) for m in per_freq_M]
            if len(Ms) != G:
                raise ValueError(
                    f'per_freq_M 长度 {len(Ms)} != 载频组数 {G}'
                    f'（{G} 个载频：{[g["omega_mhz"] for g in groups]}）')
        else:
            Ms = [int(per_freq_M)] * G
        if any(m < 1 for m in Ms):
            raise ValueError(f'per_freq_M 须 ≥1，得到 {Ms}')
        stage_progress(progress_arr, 0, 0.8)
        log(f'[exact] 光子块（逐载频）M={Ms}'
            f'（用户指定 per_freq_M；扇区数 Π(2M_g+1)={setup_P(Ms)}；'
            f'连续共振判据 k_req={ks}）')
        if any(k > m for k, m in zip(ks, Ms)):
            stage_progress(progress_arr, 2, 1.0)
            raise PhotonBlockOrderError(
                _block_shortfall_message(ks, kinfo, Ms, True))
    else:
        # 每载频独立递增（固定其他组）：光学 r~1e-7 → M=1 即收敛；
        # 微波 r~3e-4 → M=1..2。避免统一 M 把光学拖到微波阶数（125 扇区）。
        Ms = _m_analytic(groups, tol, E)
        probe_groups = _peak_const_groups(groups, T)
        for gi in range(G):
            stage_progress(progress_arr, 0, 0.2 + 0.6 * gi / max(G, 1))
            # 近共振峰 Ω（去离共振 Rydberg 巨矩阵元污染）；r 极小（光学量级
            # <1e-5）→ 解析界已证单光子阶收敛，探针验证纯属浪费——跳过。
            vmax = _group_res_peak(groups[gi], E, M_EST_BW_MHZ)
            r_g = vmax / max(abs(groups[gi]['omega_mhz']), 1e-9)
            if r_g < 1e-5:
                continue
            # 微波类组：本组做 M vs M+1 验证（其余组固定）
            while Ms[gi] < _M_MAX:
                M_cur = list(Ms)
                M_nxt = list(Ms)
                M_nxt[gi] = M_cur[gi] + 1
                stage_progress(progress_arr, 0,
                               0.2 + 0.6 * (gi + 0.5) / max(G, 1))
                cur = _probe_pops(E, probe_groups, M_cur, psi0v, T)
                nxt = _probe_pops(E, probe_groups, M_nxt, psi0v, T)
                d = float(np.max(np.abs(nxt - cur)))
                if d <= tol:
                    break                            # 本组 M_g 已收敛
                Ms[gi] = M_nxt[gi]
                log(f'[exact] 光子块 M[{gi}]={M_cur[gi]}→{M_nxt[gi]}：'
                    f'探针截断差 {d:.2e}，递增')
                if Ms[gi] >= _M_MAX:
                    log(f'[exact] 警告：载频 {groups[gi]["omega_mhz"]:.6g}MHz 光子块'
                        f'达上限 M={_M_MAX}，截断误差可能 > tol')
                    break
        log(f'[exact] 光子块（逐载频）M={Ms}'
            f'（扇区数 Π(2M_g+1)={setup_P(Ms)}；连续共振判据 k_req={ks}）')
        if any(k > m for k, m in zip(ks, Ms)):
            # 探针没抓到（r<1e-5 时整个探针被跳过）或达上限仍未到 k——
            # 绝不自动升 M：静默升阶 = 静默变慢/爆维，且结果错得看不出来。
            stage_progress(progress_arr, 2, 1.0)
            raise PhotonBlockOrderError(
                _block_shortfall_message(ks, kinfo, Ms, False))

    if frozen_h_ns is not None and frozen_h_ns > 0:
        # t37：frozen 段 eigh 是小矩阵——全程单线程（OpenBLAS 24 线程在此
        # 尺度是净损失 16ms→6ms @234 维；逐段开关上下文开销更大，故包全程）
        import threadpoolctl
        stage_progress(progress_arr, 1, 0.0)  # 阶段 1：传播（段循环写 t/T）
        with threadpoolctl.threadpool_limits(limits=1):
            pops, psi_f, report, setup = _run_sambe(
                E, groups, Ms, psi0v, t, tol, progress_arr, log, frozen_h_ns)
    else:
        stage_progress(progress_arr, 1, 0.0)
        pops, psi_f, report, setup = _run_sambe(
            E, groups, Ms, psi0v, t, tol, progress_arr, log, frozen_h_ns)
    stage_progress(progress_arr, 2, 1.0)      # 阶段 2：收尾
    if report.get('sparse_uncontrolled'):
        # 如实告知（2026-09-22，手册 §8.12）：稀疏路径没有误差控制，tol 不再是精度承诺。
        log('[exact] ⚠ 本次走了**稀疏 expm_multiply** 路径：该路径**没有误差控制**'
            '（expm_multiply 不接受 tol）⇒ tol / Richardson 差**不代表实际精度**，'
            '精度由 scipy 默认容差决定。要可控精度请用 frozen_h_ns，或减小基组'
            '（扩展维 ≤ _DENSE_MAX=2200 走稠密自适应路径）。')
    if frozen_h_ns is not None and frozen_h_ns > 0:
        log(f'[exact] 纯冻结模式完成：{report["n_segments"]} 段'
            f'（h={frozen_h_ns}ns），范数偏差 {report["max_norm_dev"]:.2e}')
    else:
        log(f'[exact] 完成：{report["n_segments"]} 段，'
            f'最大 Richardson 差 {report["max_richardson_diff"]:.2e}'
            f'（tol={tol:.1e}），范数偏差 '
            f'{report["max_norm_dev"]:.2e}')

    report['photon_blocks'] = {f'{g["omega_mhz"]:.6g}MHz': setup.Ds[gi]
                               for gi, g in enumerate(groups)}
    report['tol'] = float(tol)
    out = dict(t=t, pops=pops, states=states,
               om_mhz=[float(max(np.abs(A).max() for A in g['As']))
                       for g in groups],
               method='exact',
               backend='sambe-dense' if setup.dense else 'sambe-sparse',
               loss=np.zeros(len(t)), error_report=report)
    if record_amp:
        out['psi_amp'] = psi_f
    return out


# ---- t19 函数级改名兼容别名（旧名 = 新名，外部零改动）----
evolve_exact = evolve_sambe


# ============================================================
# 两体引擎
# ============================================================
# 缺陷求积节点阶梯
# 包络采样（活性判断/恒常判断）


# ============================================================
# 两体 Sambe 扩展空间（t73：继承 SambeSetup 统一实现——
# 几何/块对角/V_dd 嵌入/光子邻接耦合/段算符装配与单体同一份代码）
# ============================================================
class _PairSambeSetup(SambeSetup):
    """两体兼容包装（保留两体构造签名；K2_w/envs_w 键由统一层识别）。"""

    def __init__(self, E_pair, N, groups, M, vdd_sp, gamma_pair_mhz,
                 opt_terms=None, dense_max=None):
        super().__init__(E_pair, groups, M,
                         dense_max=(_DENSE_MAX if dense_max is None
                                    else int(dense_max)),
                         static=vdd_sp, gamma=gamma_pair_mhz,
                         opt_terms=opt_terms)


# t73：实数化/嵌入/物理投影/稠密分解/冻结步 收归 sambe 单源（别名保持旧名）
_physical_pops = physical_pops
_dense_decomp = dense_decomp
_prop_step = prop_step

def _defect_pass(setup, hamiltonian_seg, ta, tb, X, groups, nodes, ws, dense_eig):
    """本征基 Duhamel 缺陷扫描。

    ΔK = Σ_g Σ_w (env_w(nodes)−env_w(mid))·Kcw_{gw}
         + Σ_o (env_o(nodes)−env_o(mid))·Ko_o      ← 光场项（两场变体下
           光场包络变化必须一并修正，否则只剩冻结中点零阶精度）

    实现：逐节点循环改为矩阵乘批量化（原逐 q 循环等价，速度 ~n 倍）：
      W[:,q] = ΔK(nodes[q])·ψ_f(q)  →  W = Σ (M @ Psif)·dc[None,:]
      δ = −iC·evecs @ [ (left@W) · e^{−iC·evals·(tb−nodes)} ] @ ws
    Kcw/Ko 一律走稀疏 matvec（nnz 极小），与路径稠密/稀疏无关。
    """
    mid = 0.5 * (ta + tb)

    # 逐波形包络差（微波 Kcw + 光场 Ko），统一为 [(矩阵, dc数组)]
    terms = []
    max_dc = 0.0
    for gi, g in enumerate(groups):
        for wi, wf in enumerate(g['envs_w']):
            dc = (np.asarray(wf(nodes), float)
                  - env_at(wf, mid))
            dmax = float(np.abs(dc).max())
            max_dc = max(max_dc, dmax)
            if dmax > 1e-14:
                terms.append((setup.Kc_ext[gi][wi], dc))
    for Ko, wf in zip(setup.opt_Ko, setup.opt_envs_w):
        dc = (np.asarray(wf(nodes), float)
              - env_at(wf, mid))
        dmax = float(np.abs(dc).max())
        max_dc = max(max_dc, dmax)
        if dmax > 1e-14:
            terms.append((Ko, dc))
    if max_dc < 1e-12 or not terms:
        return np.zeros(setup.dim, complex), max_dc

    evals, evecs, left = dense_eig
    a0 = np.asarray(left @ X).ravel()
    Psif = np.asarray(evecs) @ (
        a0[:, None] * np.exp(-1j * CONV * np.outer(evals, nodes - ta)))
    W = np.zeros_like(Psif)
    for M, dc in terms:
        W = W + (M @ Psif) * dc[None, :]
    B = np.asarray(left @ W)
    delta = np.asarray(evecs) @ (
        (B * np.exp(-1j * CONV * np.outer(evals, tb - nodes))) @ ws)
    return -1j * CONV * delta, max_dc

def _volterra_rhs(setup, phi, c_nodes_wf, groups=None):
    """R(s_q)·φ_q = (K_static − D)φ + Σ_g Σ_w env_w(s_q)·Kcw_{gw}·φ。
    
    统一逐波实现。c_nodes_wf 形状为 (n_total_wfs, n_nodes)。
    """
    y = setup.K_static @ phi - setup.diag[:, None] * phi
    if c_nodes_wf is not None:
        if groups is None:
            groups = setup.groups
        idx_wf = 0
        for gi, g in enumerate(groups):
            Kcw_list = setup.Kc_ext[gi]
            if not Kcw_list:
                continue
            for wi, Kcw in enumerate(Kcw_list):
                nz = Kcw.nnz if sp.issparse(Kcw) else np.any(Kcw)
                if nz:
                    env_at_nodes = c_nodes_wf[idx_wf]
                    y = y + env_at_nodes[None, :] * (Kcw @ phi)
                idx_wf += 1
    return y


_VOLT_RULE_CACHE = {}


def _volterra_rule(n):
    """n 点 GL 节点/权重 + 部分积分矩阵 Wpart[q,s] = ∫_{-1}^{x_q} L_s(x)dx。
    注意：Volterra 节点方程必须用全部 q' 的部分积分权重（Lagrange 基尾部落在
    t_q 之后仍有贡献），截断为 q'≤q 的 cumsum 会引入一阶误差。"""
    hit = _VOLT_RULE_CACHE.get(n)
    if hit is not None:
        return hit
    x, w = _gl_nodes(n)
    V = np.vander(x, n, increasing=True).T     # V[p, s] = x_s^p
    B = np.linalg.inv(V)                       # B[s, p]
    pows = np.stack([x ** (p + 1) for p in range(n)], axis=1)   # (n, n) [q,p]
    Ip = pows - ((-1.0) ** np.arange(1, n + 1))[None, :]
    Ip = Ip / np.arange(1, n + 1)[None, :]
    Wpart = Ip @ B.T                           # (n, n)：[q, s]
    _VOLT_RULE_CACHE[n] = (x, w, Wpart)
    return x, w, Wpart


def _subspace_segment(setup, Ksp, X, ta, tb, tol, groups, m_guess=None,
                      warm_Q=None, const_c=None):
    """段传播（稀疏路径）：对角相互作用绘景 + Volterra–Picard。

    φ = e^{+iD(t−ta)}ψ：φ(t) = X + (−iC)∫ e^{+iD(t−s)}R(s)φ(s) ds，
    离散为逐节点方程，Picard 迭代（cumsum 结构）；节点倍增差 + Picard
    残差联合估计，超限由调用方细分。R 只含非对角（V_dd + 驱动），
    范数 ~百 MHz 量级，与巨大对角能量标度（~THz）无关 → 收敛快。
    返回 (psi_out, est_eff, 0, None)（后两项保持接口兼容）。"""
    C = CONV
    h = tb - ta
    X = np.asarray(X, complex)
    prev_phi_tb = None
    est_eff = np.inf
    phi_tb_ip = None
    for n_nodes in _NODE_LADDER:
        glx, glw, Wpart = _volterra_rule(n_nodes)
        nodes = ta + 0.5 * h * (glx + 1.0)
        ws = 0.5 * h * glw
        Wp = Wpart * (0.5 * h)                 # 映射回 [ta, t_q] 积分
        if const_c is not None:
            n_total_wfs = sum(len(g.get('envs_w', ['_'])) 
                              for g in groups) if groups else 0
            if n_total_wfs > 0 and len(const_c) > 0:
                base_vals = np.repeat(np.asarray(const_c, float),
                                      n_nodes // max(n_total_wfs, 1))
                c_nodes_wf = base_vals.reshape(-1, n_nodes)
            else:
                c_nodes_wf = None
        else:
            c_nodes_wf = setup._c_at_nodes_wf(groups, nodes)
        Pi = np.exp(1j * C * np.outer(setup.diag, nodes - ta))    # (dim,n)
        Pinv = np.exp(-1j * C * np.outer(setup.diag, nodes - ta))
        # 节点配置方程为线性系统 (I−T)φ = b：GMRES 直解（无收缩率约束，
        # 对任意 h 稳健）；预条件 = 因果（cumsum）Picard 扫掠近似求逆。
        dim_n = setup.dim * n_nodes

        def _t_full(vec):
            phi = vec.reshape(setup.dim, n_nodes)
            y = _volterra_rhs(setup, phi, c_nodes_wf, groups)
            S = np.einsum('qs,ds->dq', Wp, Pinv * y)
            return ((-1j * C) * (Pi * S)).ravel()

        b_rhs = np.broadcast_to(X[:, None], (setup.dim, n_nodes)).copy()
        Aop = LinearOperator((dim_n, dim_n),
                             matvec=lambda v: v - _t_full(v),
                             dtype=complex)

        def _pre(v):
            r = v.reshape(setup.dim, n_nodes)
            phi = np.zeros_like(r)
            for _s in range(_VOLT_PRE_SWEEPS):
                y = _volterra_rhs(setup, phi, c_nodes_wf, groups)
                S = np.cumsum(Pinv * y * ws[None, :], axis=1)
                phi = r + (-1j * C) * (Pi * S)
            return phi.ravel()

        Mop = LinearOperator((dim_n, dim_n), matvec=_pre, dtype=complex)
        bvec = b_rhs.ravel()
        sol, info = gmres(Aop, bvec, M=Mop, rtol=0.0,
                          atol=max(tol * _VOLT_PICARD_FRAC *
                                   max(float(np.linalg.norm(bvec)), 1.0),
                                   1e-15),
                          restart=min(40, dim_n),
                          maxiter=_VOLT_MAX_ITER)
        if info != 0:                       # 未收敛 → 交细分（不返回垃圾态）
            est_eff = np.inf
            break
        phi = sol.reshape(setup.dim, n_nodes)
        res = max(float(np.linalg.norm((Aop @ sol) - bvec)) /
                  max(float(np.linalg.norm(bvec)), 1.0), 1e-16)
        # 端点：全区间求积（同一节点集，与阶梯自洽）
        y = _volterra_rhs(setup, phi, c_nodes_wf, groups)
        S_tb = (Pinv * y * ws[None, :]).sum(axis=1)
        phi_tb_ip = X + (-1j * C) * np.exp(
            1j * C * setup.diag * h) * S_tb
        if prev_phi_tb is not None:
            est_eff = max(float(np.linalg.norm(phi_tb_ip - prev_phi_tb)),
                          res)
            if est_eff <= tol:
                break
        prev_phi_tb = phi_tb_ip
    if not np.isfinite(est_eff):
        return X, np.inf, 0, None               # 细分信号（不返回垃圾态）
    X_tb = np.exp(-1j * C * setup.diag * h) * phi_tb_ip
    return X_tb, est_eff, 0, None


# ============================================================
# 光子块阶数探针（常数峰值包络单次传播，M vs M+1）
# ============================================================
def _pair_m_probe(E_pair, N, groups, M, vdd_sp, gamma_pair_mhz, psi0_2d,
                  T, tol, log=None, progress=None):
    """M 递增收敛：常数峰值包络传播，M vs M+1 布居差 ≤ tol。
    稀疏路径：探针窗口取 max(10ns, T/4)（截断泄漏随时间增长，窗口过短会
    低估所需 M），按 1ns 分段链式子空间传播（与主循环同一机制）。
    progress：可选 callable(frac)——每轮探针后上报（阶段 0 内进度）。"""
    def run_at(Mc):
        stp = _PairSambeSetup(E_pair, N, groups, Mc, vdd_sp, gamma_pair_mhz)
        c_list = []
        for g in groups:
            pk = 0.0
            for wf in g['envs_w']:
                v = np.asarray(wf(np.linspace(0.0, T, _ENV_PROBE_N)), float)
                pk = max(pk, float(np.max(np.abs(v))))
            c_list.append(pk)
        K = stp.hamiltonian_seg(T / 2.0 if T > 0 else 1.0, groups)
        X = embed(psi0_2d, stp)
        if stp.dense:
            X = _prop_step(stp, K, 0.0, T, X)
            return _physical_pops(stp, X, T), 1.0
        T_pr = min(T, max(10.0, 0.25 * T))
        # 截断泄漏幅值随时间线性增长 → 布居差 ~ T²：探针窗口短于 T 时
        # 按 (T/T_pr)² 外推（保守上界，防低估）
        ext_scale = (T / T_pr) ** 2
        h_seg = 1.0
        n_seg = max(1, int(np.ceil(T_pr / h_seg)))
        hs = T_pr / n_seg
        ta = 0.0
        m_guess = None
        for _s in range(n_seg):
            X, _, m_guess, _ = _subspace_segment(
                stp, K[1], X, ta, ta + hs, tol, groups, m_guess=m_guess)
            ta += hs
        return _physical_pops(stp, X, T_pr), ext_scale

    Mc = max(2, M)
    prev = None
    ext_prev = 1.0
    _plog = log or (lambda *a: None)
    _iter = 0
    while True:
        cur, ext = run_at(Mc)
        _iter += 1
        if progress is not None:
            progress(min(0.99, 0.3 * _iter))
        if prev is not None:
            d = float(np.max(np.abs(cur - prev))) * max(ext, ext_prev)
            _plog(f'[pair_exact] 探针 M={Mc} vs M-1 差={d:.3e}'
                  f'（外推 ×{max(ext, ext_prev):.1f}）')
            if d <= tol:
                return Mc - 1, d
        prev = cur
        ext_prev = ext
        if Mc >= _M_MAX:
            return Mc, np.nan
        Mc += 1


# ============================================================
# 传播核心（evolve_sambe_pair / evolve_two_field_pair 共用）
# ============================================================
def _pair_propagate(E_pair_rot, N, groups, opt_terms, V, gamma_pair,
                    psi0_2d, t, tol, M, progress_arr, log, dense_max,
                    frozen_h_ns=None):
    """冻结段传播主循环（稠密本征基缺陷 / 稀疏 IP Volterra）。

    两体 Sambe 与两体两场变体的唯一差别在"喂进来的 groups / opt_terms /
    E_pair_rot 怎么构造"（载频是否全部进光子块），传播数学完全一致——
    故此处只保留一份实现（2026-08-31 核心-调度分层纪律）。

    **frozen_h_ns（t48 阶段 A）**：>0 时切"纯冻结"模式（t36 单原子同款）——
    固定 h 内部细分，每段只做中点 K 稠密 eigh + 精确指数（无缺陷修正/
    无 Gauss 节点）——THz 光子块下缺陷 Gauss 死局（t46 稀疏亦死）的解法：
    误差由包络段内变化决定（与 THz 解耦）。默认 None = 原缺陷路径不变。
    """
    T = float(t[-1])
    N2 = N * N
    from .coupling import stage_progress
    stage_progress(progress_arr, 0, 0.3)     # 阶段 0：扩展空间装配
    setup = _PairSambeSetup(E_pair_rot, N, groups, M, V, gamma_pair,
                            opt_terms=opt_terms, dense_max=dense_max)
    stage_progress(progress_arr, 0, 0.9)
    log(f'[pair_sambe] 扩展维 = {N2} × {setup.P} = {setup.dim}'
        f'（{"稠密" if setup.dense else "稀疏 Krylov"}）'
        + (f'；纯冻结 h={frozen_h_ns}ns' if frozen_h_ns else ''))

    # ---- 全常数包络快速路径（稠密）：一次本征分解覆盖全部输出时刻 ----
    # ⚠ 2026-09-22 修（手册 §8.1）：原用 64 点 np.ptp（对窄脉冲盲）⇒ 误判恒常
    # ⇒ 整窗按中点 CW 算。现走 env_is_const（Wave 包络解析精确）。
    all_const = True
    probes = [wf for g in groups for wf in g['envs_w']]
    probes = probes + list(setup.opt_envs_w)
    for wf in probes:
        if not env_is_const(wf, 0.0, T):
            all_const = False
            break
    report = dict(n_segments=0, max_richardson_diff=0.0, dt_min_hit=False,
                  sparse_uncontrolled=False, max_norm_dev=0.0)

    if (all_const or (not groups and not setup.opt_Ko)) and setup.dense:
        K = setup.hamiltonian_seg(T / 2.0 if T > 0 else 1.0, groups)
        X0 = embed(psi0_2d, setup)
        # 稠密：一次本征分解 + 全输出时刻向量化重构（支持非厄米）
        evals, evecs, left = _dense_decomp(K[1])
        a0 = left @ X0
        A = np.exp(-1j * CONV * np.outer(evals, t))      # (dim, n_t)
        Xall = evecs @ (a0[:, None] * A)                    # (dim, n_t)
        Xm = Xall.reshape(setup.P, setup.N2, len(t))
        PH = np.exp(-1j * np.outer(setup.nphase, t))        # (P, n_t)
        psi_all = np.einsum('pq,pkq->kq', PH, Xm)           # (N2, n_t)
        pops_2d = np.abs(psi_all).T ** 2
        X_final = Xall[:, -1]
        report['n_segments'] = 1
        stage_progress(progress_arr, 1, 1.0)
        return pops_2d, X_final, report, setup

    # ---- 自适应分段主循环（稠密：本征基缺陷；稀疏：IP Volterra）----
    pops_2d = np.zeros((len(t), N2))
    h_floor = max(T / _DT_MIN_FRAC, 1e-9)

    def seg_K(ta, tb):
        return setup.hamiltonian_seg(0.5 * (ta + tb), groups)

    # t57b：frozen 的 eigh 复用缓存——K 恒定相邻段（包络值相同）共享分解
    # （引擎级 const 合并：square 平台/全关区的段不再重复 eigh；仅无耗散
    #  Hermitian 路径——耗散 NonHermitian 不缓存）
    _eigh_cache = [None, None]  # t73：[env键, (evals, evecs)]——共享 frozen 用
    _seg_depth = [0]         # EP6 保护：稀疏自适应递归深度计数

    def _propagate_seg(ta, tb, X):
        if progress_arr[1] != 0.0:
            raise RuntimeError('用户取消')
        # EP6 保护（船长）：dt_min_hit = 某叶子细分到 h_floor 仍不收敛——
        # 稀疏 IP Volterra 病理（THz 光子块死局，t46）——立即报错而非继续
        # 爆炸细分（原行为：每输出区间细分到 h_floor → 2e9 段静默卡死）
        if report['dt_min_hit']:
            raise RuntimeError(
                f'[pair_sambe] 稀疏自适应不收敛（细分到 h_floor 仍 est>tol）'
                f'——THz 光子块 IP Volterra 死局（t46/EP6）；'
                f'请用 frozen_h_ns 冻结模式')
        if frozen_h_ns is not None and frozen_h_ns > 0:
            # t48/t73：纯冻结——共享实现（eigh 缓存键含全部波形，含两场
            # 变体光场 env——修复旧键漏光场的隐患）
            nsub = max(1, int(np.ceil((tb - ta) / float(frozen_h_ns))))
            report['n_segments'] += nsub
            return frozen_seg_propagate(
                setup, ta, tb, X, frozen_h_ns, groups,
                eigh_cache=_eigh_cache)
        K = seg_K(ta, tb)
        if setup.dense:
            dense_eig = _dense_decomp(K[1])
            evals, evecs, left = dense_eig
            a0 = left @ X
            psi_frozen = evecs @ (
                a0 * np.exp(-1j * CONV * (tb - ta) * evals))
            est = 0.0
            psi_out = psi_frozen
            prev = None
            for n_nodes in _NODE_LADDER:
                glx, glw = _gl_nodes(n_nodes)
                nodes = ta + 0.5 * (tb - ta) * (glx + 1.0)
                ws = 0.5 * (tb - ta) * glw
                delta, max_dc = _defect_pass(
                    setup, K, ta, tb, X, groups, nodes, ws, dense_eig)
                if max_dc < 1e-12:           # 包络平坦：冻结即精确
                    est = 0.0
                    psi_out = psi_frozen
                    break
                cur = psi_frozen + delta
                if prev is not None:
                    est = float(np.linalg.norm(cur - prev))
                    psi_out = cur
                    if est <= tol:
                        break
                else:
                    psi_out = cur
                prev = cur
        else:
            # 稀疏：对角相互作用绘景 + Volterra–Picard
            # 2026-09-22（手册 §8.12）：两体稀疏路径**有** est 与 EP6 保护，但
            # `expm_multiply` 本身不接受 tol ⇒ 仍是"记账式"精度；如实标记。
            report['sparse_uncontrolled'] = True
            psi_out, est, _mf, _qw = _subspace_segment(
                setup, K[1], X, ta, tb, tol, groups)
        if (not np.isfinite(est) or est > tol) and (tb - ta) > h_floor:
            # EP6 保护（船长）：稀疏自适应细分深度/段数上限——病理场景
            # （est 永不收敛 → 二分爆炸到 h_floor，静默卡死 >4min）明确报错。
            # 正常场景 est 在深度 1-3 收敛；深度 12 对应 h~5e-4ns（远细于
            # 任何物理需求）。报错建议 frozen_h_ns（THz 光子块正解，t48）。
            if _seg_depth[0] >= _SPARSE_MAX_DEPTH:
                raise RuntimeError(
                    f'[pair_sambe] 稀疏自适应细分过深（>'
                    f'{_SPARSE_MAX_DEPTH} 层，est 不收敛）——THz 光子块 IP '
                    f'Volterra 死局（t46/EP6）；请用 frozen_h_ns 冻结模式')
            if report['n_segments'] > _SPARSE_SEG_MAX:
                raise RuntimeError(
                    f'[pair_sambe] 稀疏自适应细分爆炸（est 不收敛，已超 '
                    f'{_SPARSE_SEG_MAX} 段）——场景病态（t46/EP6）；'
                    f'请用 frozen_h_ns 冻结模式')
            _seg_depth[0] += 1
            try:
                tm = 0.5 * (ta + tb)
                Xm = _propagate_seg(ta, tm, X)
                return _propagate_seg(tm, tb, Xm)
            finally:
                _seg_depth[0] -= 1
        report['max_richardson_diff'] = max(
            report['max_richardson_diff'],
            float(est) if np.isfinite(est) else 1e3)
        report['n_segments'] += 1
        if not np.isfinite(est) or est > tol:
            report['dt_min_hit'] = True
        return psi_out

    X = embed(psi0_2d, setup)
    tprev = 0.0
    stage_progress(progress_arr, 1, 0.0)     # 阶段 1：传播（逐输出区间写 t/T）
    _t_wall = _time.perf_counter()
    for i in range(1, len(t)):
        progress_arr[0] = min(tprev / T, 0.999)
        X = _propagate_seg(tprev, float(t[i]), X)
        if report['n_segments'] % 20 == 0:
            log(f'[pair_sambe] 进度 t={t[i]:.2f}/{T:.2f} ns，'
                f'{report["n_segments"]} 段'
                f'（{_time.perf_counter() - _t_wall:.0f}s）')
        pops_2d[i] = _physical_pops(setup, X, t[i])
        tprev = float(t[i])
    pops_2d[0] = np.abs(psi0_2d) ** 2
    return pops_2d, X, report, setup


# ============================================================
# 主入口
# ============================================================
def evolve_sambe_pair(states, fields_A, fields_B, psi0_A, psi0_B, t_grid,
                      vdd_matrix=None, R_um=None, theta_deg=0.0,
                      phi_deg=0.0, cache=None, tol=1e-6,
                      decays_A=None, decays_B=None,
                      progress_arr=None, log=None, record_amp=False,
                      frozen_h_ns=None, per_freq_M=None, device='cpu',
                      ac_ize=False, psi0_pair=None):
    """两体第一性原理含时演化（完整 V_dd，无 secular/RWA/旋转系）。

    签名与返回契约对齐 pair_evolve.pair_evolve（GUI 直接复用）；
    耗散仅支持寿命通道（落点=丢失，NonHermitian），显式落点/纯退相
    抛 NotImplementedError（同 pair_evolve v1 限制）。

    ac_ize : t62 目标 6——True 时自动 AC 化：光场远强对（r=Ω/ω>r_crit）
        剔除 + far_sos 位移注入物理能级（E_pair 自动含 δ_i+δ_j）。假设
        A/B 场同构（交换全过程场景）；异构场用 A 侧位移近似（log 提示）。
        默认 False 零行为变化。
    """
    from . import pair_core as _pc
    log = log or (lambda *a: None)
    if t_grid is None:
        raise ValueError('t_grid 必须提供')
    t = np.asarray(t_grid, float)
    T = float(t[-1])
    N = len(states)
    N2 = N * N
    E0 = np.array([s['E_mhz'] for s in states], float)

    # ---- 目标 6：AC 化（远强对剔除 + far_sos 位移注入物理 E）----
    E_shift = np.zeros(N)
    if ac_ize:
        from .evolve_mixed import ac_ize_physical_E
        # 2026-09-15 修（核查报告 A1）：
        #   ① 契约不符——被调方返回 **3** 元组 `(E, A_new, shifts)`，这里按 2 个解包
        #      ⇒ `ac_ize=True` **必崩**（ValueError，实测 sambe.py:1413/1416）。
        #   ② 更坏的是解包后的语义：返回的 `E` 是**未加位移**的原能级，位移在
        #      `shifts` 里（mixed 把它做成时变对角 `ac_waves`）。原来写
        #      `E_shift = E2a - E0` ⇒ **恒为 0** ⇒ 一旦只修解包就会变成
        #      "**删掉远强对却不补位移**"——比崩溃更糟（静默改物理）。
        #   ③ 本路径没有时变 AC 对角通道，故取**峰值强度**的位移作**静态对角**：
        #      这是明确的近似（sambe 本来就是分段静态/frozen-H 的精度档），
        #      故在此**大声写日志**，不静默。
        (E2a, A_newA, sh_a) = ac_ize_physical_E(
            E0, [f for f in fields_A
                 if f['omega_L_mhz'] > MW_MAX_MHZ])
        (E2b, A_newB, sh_b) = ac_ize_physical_E(
            E0, [f for f in fields_B
                 if f['omega_L_mhz'] > MW_MAX_MHZ])
        # A/B 同构假设：E_shift 取 A 侧（B 侧位移并入 A 侧——同场时同 δ）
        # N1 修（2026-09-15 第三方复核）：`shifts_list` 是**逐场列表**
        # （list[ndarray(N,)]）。直接 `np.asarray(sh, float)` 得 (n_field, N) ⇒
        # 有光场时 E 被广播成二维、随后 `E_pair[i*N+j] = E[i]+E[j]` 抛
        # "setting an array element with a sequence"；0 光场时 np.asarray([]) 是
        # (0,) ⇒ np.max/min 归约抛 zero-size。**必须逐场累加 + 0 场早退 + 形状断言**。
        def _sum_shifts(sh):
            arr = [np.asarray(x, float).ravel() for x in (sh or [])]
            return np.sum(np.stack(arr), axis=0) if arr else np.zeros(N)

        E_shift = _sum_shifts(sh_a)
        assert E_shift.shape == (N,), ('E_shift 形状应为 (N,)', E_shift.shape)
        _shb = _sum_shifts(sh_b)
        if np.max(np.abs(_shb - E_shift)) > 1.0:
            log(f'[pair_exact] ⚠ A/B 光场 AC 位移不同（max 差 '
                f'{np.max(np.abs(_shb - E_shift)):.1f} MHz）'
                f'——取 A 侧（E_pair 位移近似；异构场建议 per_freq_M 大 M 或手工 AC 化）')
        # ⚠ 近似声明（第三方 N1）：峰值位移被当作**整窗静态对角**（K_static 与时间
        # 无关）⇒ 脉冲之外也带着满位移。对"620 ns 窗 + 40 ns 脉冲"是**定性错误**；
        # mixed 用的是 env(t)² **时变**对角。精确做法是经 opt_terms 注入
        # kro(I_P, Ko)·env²（sambe 已支持该通道）。故本开关**只适用于包络近似恒定**
        # 的场景——时变脉冲请用 mixed。
        log(f'[pair_exact] AC 化位移按**静态峰值对角**注入：'
            f'{E_shift.min():+.2f}..{E_shift.max():+.2f} MHz'
            f'（⚠ 整窗恒定，仅适用包络近似恒定；时变脉冲请用 mixed）')
        n_opt = 0
        fa2, fb2 = [], []
        for f, Anew in zip([f for f in fields_A if f['omega_L_mhz'] > MW_MAX_MHZ],
                           A_newA):
            fa2.append(dict(f, A=Anew)); n_opt += 1
        for f, Anew in zip([f for f in fields_B if f['omega_L_mhz'] > MW_MAX_MHZ],
                           A_newB):
            fb2.append(dict(f, A=Anew))
        # 重组 fields（光场剔除后 + 微波原样）
        fields_A = [f for f in fields_A if f['omega_L_mhz'] <= MW_MAX_MHZ] + fa2
        fields_B = [f for f in fields_B if f['omega_L_mhz'] <= MW_MAX_MHZ] + fb2
        log(f'[pair_exact] AC 化 {n_opt} 组光场：E_shift 范围 '
            f'{E_shift.min():+.2f}..{E_shift.max():+.2f} MHz'
            f'（远强对剔除——t58 r 判据 r_crit={R_CRIT}）')

    groups, _ = _pair_groups(fields_A, fields_B)
    # 维度校验：场耦合矩阵 = N² 两体基
    for g in groups:
        if g['K2_w'][0].shape != (N2, N2):
            raise ValueError('两体耦合矩阵维度与 states 不一致')

    # ---- V_dd（vdd_matrix 优先，否则 pair_core.vdd_sparse）----
    if vdd_matrix is not None:
        V = vdd_matrix
    elif R_um is not None:
        if cache is None:
            raise ValueError(
                '两体演化需要 cache（core.ArcCache 实例）来计算 V_dd；'
                '请传入 cache，或显式提供 vdd_matrix。')
        V = _pc.vdd_sparse(cache, [dict(s) for s in states],
                           R_um, theta_deg, phi_deg)
    else:
        V = None
    if V is not None and not sp.issparse(V):
        V = sp.csr_matrix(np.asarray(V, complex))

    # ---- 耗散（寿命通道 → NonHermitian；速率向量复用 pair_evolve）----
    GammaA = GammaB = None
    has_decay = bool(decays_A or decays_B)
    if has_decay:
        GammaA, GammaB, _ = _pair_loss_vectors(
            states, decays_A, decays_B, N, N2)
        log('[pair_exact] 两体耗散：NonHermitian 寿命通道'
            + (f'（A {int((GammaA > 0).sum())} 态'
               if np.any(GammaA > 0) else '（A 无')
            + ('，B %d 态）' % int((GammaB > 0).sum())
               if np.any(GammaB > 0) else '，B 无）')
            + '，落点=丢失')
    gamma_pair = None
    if has_decay:
        # K 对角 −iΓ_MHz/2 经传播因子 CONV → 幅衰率 CONV·Γ_MHz/2，
        # 须等于物理速率 gam_ns/2 → Γ_MHz = gam_ns/CONV（同 pair_evolve
        # 的 gam/CONV 约定，gam 单位 /ns）
        gamma_pair = (GammaA + GammaB) / CONV

    # ---- 初态与能量（psi0_pair 优先：两体纠缠/任意两体叠加）----
    psi0_2d = pair_psi0_vector(states, psi0_A, psi0_B, psi0_pair)
    E = np.array([s['E_mhz'] for s in states], float)
    if ac_ize:
        # 目标 6：AC 位移注入物理能级——E_pair[i,j] 含 δ_i+δ_j（A/B 同构）
        E = E + E_shift
    E_pair = np.zeros(N2)
    for i in range(N):
        for j in range(N):
            E_pair[i * N + j] = E[i] + E[j]

    if progress_arr is None:
        progress_arr = np.zeros(3)
    from .coupling import stage_progress
    stage_progress(progress_arr, 0, 0.05)    # 阶段 0：探针/装配

    # ---- M 探针 / 逐载频光子数（t52：per_freq_M 可调）----
    # per_freq_M：每载频组独立光子数 M_g（list，长度 = 载频组数）或 int（全体）
    # ——光场 r=Ω/ω~1e-7 → M=1 即收敛；微波 r~3e-4 → M=1（实测 5.75e-5）或
    # 保守 M=2。None = 均匀 M 探针（历史行为）。
    if per_freq_M is None:
        M, mdiff = _pair_m_probe(E_pair, N, groups, 2, V, gamma_pair,
                                 psi0_2d, T, tol, log=log,
                                 progress=lambda f: stage_progress(
                                     progress_arr, 0, 0.05 + 0.6 * f))
        log(f'[pair_exact] 光子块收敛：M={M}'
            + (f'（探针差 {mdiff:.2e}）' if mdiff == mdiff else '（达上限）'))
    else:
        G = len(groups)
        if isinstance(per_freq_M, (list, tuple, np.ndarray)):
            if len(per_freq_M) != G:
                raise ValueError(
                    f'per_freq_M 长度 {len(per_freq_M)} ≠ 载频组数 {G}')
            M = [int(m) for m in per_freq_M]
        else:
            M = [int(per_freq_M)] * G
        log(f'[pair_exact] 逐载频光子块 M={M}'
            f'（用户指定 per_freq_M；dim = N²·Π(2M_g+1)）')

    # ---- 连续共振判据（与单体同一份实现 `_required_blocks`）----
    # 实测（tools/morder_rydberg_pair.py：doc 的红线段谱结构、单侧驱动、V_dd=0）：
    #   per_freq_M=[1,1] → A 侧 60S=2e-6（**静默 0**）；[2,2] → 0.999485
    #   ⇒ 两体同样会被 M=1 静默截断（同一对 60S↔60P 的 ±2 块缺失）。
    # 自动路径 `_pair_m_probe` 的起点写死 M=2，所以 **k=2 的结构自动路径本来
    # 就不触发**（这正是两体比单体"安全"的地方）；但显式 per_freq_M=1 会，且
    # k≥3 的链探针未必追得上 ⇒ 同一守门：M<k 报错，绝不静默升 M。
    M_list = ([int(M)] * len(groups) if isinstance(M, (int, np.integer))
              else [int(m) for m in M])
    if N2 <= _PAIR_BLOCK_CHECK_MAX:
        pair_labels = [f'{states[i]["label"]}⊗{states[j]["label"]}'
                       for i in range(N) for j in range(N)]
        ks, kinfo = _required_blocks(E_pair, groups, psi0_2d, pair_labels, T=T)
        if any(k > int(_M_MAX) for k in ks):
            raise PhotonBlockOrderError(_cap_violation_message(ks, kinfo))
        if any(k > m for k, m in zip(ks, M_list)):
            raise PhotonBlockOrderError(
                _block_shortfall_message(ks, kinfo, M_list,
                                         per_freq_M is not None))
    else:
        log(f'[pair_exact] 连续共振判据跳过：两体基组 N²={N2} > '
            f'{_PAIR_BLOCK_CHECK_MAX}（判据本身 O(nnz) 可行，但 BFS 容器规模'
            f'不划算；M 由探针负责，请注意 per_freq_M 显式值不要偏小）')

    if device == 'cuda':
        # t57：GPU 全驻留路径（torch；const 段合并移植自 scripts/tmp/_t50_full）
        from .evolve_sambe_pair_gpu import gpu_propagate_pair
        setup = _PairSambeSetup(E_pair, N, groups, M, V, gamma_pair,
                                dense_max=10 ** 9)
        stage_progress(progress_arr, 1, 0.0)
        pops_2d, n_eigh = gpu_propagate_pair(
            setup, groups, psi0_2d, t, frozen_h_ns or 8.0, log=log)
        stage_progress(progress_arr, 2, 0.5)
        X_final = None
        report = dict(n_segments=n_eigh, max_richardson_diff=0.0,
                      dt_min_hit=False, max_norm_dev=0.0)
    else:
        pops_2d, X_final, report, setup = _pair_propagate(
            E_pair, N, groups, None, V, gamma_pair, psi0_2d, t, tol, M,
            progress_arr, log, _DENSE_MAX, frozen_h_ns)
        stage_progress(progress_arr, 2, 0.3)  # 阶段 2：收尾（loss/约化）

    # ---- loss 曲线（NonHermitian 速率积分，同 pair_evolve 语义）----
    loss_A = np.zeros(len(t))
    loss_B = np.zeros(len(t))
    if has_decay:
        dt_arr = np.diff(t)
        rate_A = pops_2d @ (GammaA * 1.0)          # (n_t,)，GammaA 已 /ns
        rate_B = pops_2d @ GammaB
        loss_A[1:] = np.cumsum(0.5 * (rate_A[1:] + rate_A[:-1]) * dt_arr)
        loss_B[1:] = np.cumsum(0.5 * (rate_B[1:] + rate_B[:-1]) * dt_arr)
        norm_dev = float(np.max(np.abs(
            pops_2d.sum(axis=1) + loss_A + loss_B - 1.0)))
    else:
        norm_dev = float(np.max(np.abs(pops_2d.sum(axis=1) - 1.0)))
    report['max_norm_dev'] = max(report['max_norm_dev'], norm_dev)

    # ---- 约化布居 ----
    pops_A = _reduce_A(pops_2d, N)
    pops_B = _reduce_B(pops_2d, N)
    stage_progress(progress_arr, 2, 1.0)

    log(f'[pair_exact] 完成：{report["n_segments"]} 段，'
        f'最大残差 {report["max_richardson_diff"]:.2e}'
        f'（tol={tol:.1e}），范数偏差 {report["max_norm_dev"]:.2e}')

    report['photon_blocks'] = {
        f'{g["omega_mhz"]:.6g}MHz': (2 * M + 1 if isinstance(M, int)
                                     else 2 * M[gi] + 1)
        for gi, g in enumerate(groups)}
    report['tol'] = float(tol)

    out = dict(
        t=t,
        pops=pops_2d,
        pops_A=pops_A,
        pops_B=pops_B,
        loss_A=loss_A,
        loss_B=loss_B,
        states=[{
            'label': f"({states[i]['label']}) x ({states[j]['label']})",
            'E_mhz': E_pair[i * N + j],
            'ket_i': i,
            'ket_j': j,
        } for i in range(N) for j in range(N)],
        method='exact',
        backend='sambe-krylov',
        error_report=report,
    )
    if record_amp:
        Xm = np.asarray(X_final, complex).reshape(setup.P, setup.N2)
        ph = np.exp(-1j * setup.nphase * T)
        out['psi_amp'] = ph @ Xm
    return out


# ---- t19 函数级改名兼容别名（旧名 = 新名，外部零改动）----
evolve_exact_pair = evolve_sambe_pair
_PairSambeSetup.K_seg = _PairSambeSetup.hamiltonian_seg


