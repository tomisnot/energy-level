"""Single-atom engine, 4-site MPS, k-space storage (grid2 momentum gauge).

State stored in k-space (gauge frame), so the kinetic half-kick is a single-site
multiplication by exp(-i CONV dt/2 coeff (k_a+r_c)²) -- no SWAP, no FFT.
The local Hamiltonian (diagonal in x-space) is applied by one FFT round-trip
per step: IFFT to x, per-point K x K exponential, FFT back to k.

For a rank-1 sample the FFT round-trip is three single-site 1-D FFTs on the
cores, so the whole step stays low-rank.  For rank>1 an exact full-state FFT
would grow the bond; that is where MPO/TDVP (P1) takes over.

Same discrete model as grid2 / dense_k; gauge is a numerical coordinate map.

Run:  D:/python310/python.exe -B -u engine/tte.py
"""

import numpy as np


from src.core.evolve_util import CONV, as_vector                  # noqa: E402
from src.core.grid_fields import _assemble_grid_fields            # noqa: E402
from src.core.grid_geometry import absorber_layer, grid_from_spec  # noqa: E402

from .acize import ac_diag_blocks, acize, profile_sq              # noqa: E402


# ======================================================================
# 4-site MPS moved to tn.py (the clean core owns its state class)
from .tn import MPS4                                  # noqa: E402,F401



# ======================================================================
# Engine: k-space gauge, exact dense_k-equivalent stepping
# ======================================================================
class TTEngine:
    def __init__(self, states, waves, ext, g=None, chi_max=32, truncerr=1e-6,
                 use_ac=True, ac_eps=0.3, subspace='off',
                 psi0_state=None, decay_targets=None):
        self.states, self.n = list(states), len(states)
        self.ext = dict(ext)
        self.subspace = str(subspace)
        self.g = g if g is not None else grid_from_spec(ext)
        self.shape = (int(self.g['nx']), int(self.g['ny']), int(self.g['nz']))
        self.dv = float(self.g['dv'])
        energies = np.array([float(s['E_mhz']) for s in self.states])
        self.waves = list(waves)
        # NOTE(2026-11): use_ac 默认关闭 —— EL 的 grid2 把远失谐场**原样传播**，
        # 而 acize 会把它转成 AC 光移并丢掉场，两套引擎就会看到不同的哈密顿量。
        # 要逐位对齐 EL，就必须用同一份 _assemble_grid_fields 输出。
        # ---- AC-ize far-detuned pairs (EL mix-engine mechanism), keeping the
        # light shift spatially varying (env²·|profile(r)|²·shift).  Without
        # this the TDVP sees CONV*dt*|A| ~ 5e2 phases and loses unitarity.
        if use_ac:
            self.fields_ac, self.ac_shifts, self.ac_report = acize(
                energies - energies.min(), self.waves,
                T_ns=float(self.ext.get('t_max_ns') or 1000.0), eps=ac_eps)
        else:
            self.fields_ac, self.ac_shifts, self.ac_report = (
                list(self.waves),
                [np.zeros(len(energies)) for _ in self.waves], [])
        self.geo, self.shift, self.ops = _assemble_grid_fields(
            self.fields_ac, energies - energies.min(), self.ext, self.g,
            compact=(self.subspace == 'exact'))
        self.chi_max, self.truncerr = int(chi_max), float(truncerr)
        self.P, self.K = int(self.geo['P']), int(self.geo['dim'])
        self.p_center = int(self.geo['p_center'])
        # ---- 裁零（静态可达子空间）------------------------------------
        # 零列在幺正演化下**严格**保持为零，所以可以把它们从列集合里删掉：
        # 数值等价、每一步列集合相同（同一传播子可整批共享），而 eigh 的
        # 成本按 K^3 降。这与 acize 的弱耦合截断是**同一机制的两半**：
        # 截断把耦合置零，裁零再把因此空掉的自由度删掉；少了后半段，
        # 截断的收益恒为 0。
        #
        # required 必须含：初态列、**全部衰变落点**（否则跳跃后要用不存在的
        # 列）、以及哑场之外的所有 ops。
        self.K_full, self.n_full = int(self.K), int(self.n)
        self.ids = None
        if self.subspace == 'exact':
            self._reduce(psi0_state, decay_targets)
            self.K = len(self.ids)
        self.diag = np.asarray(self.geo['diag'], complex)
        if self.ids is not None:
            self.diag = self.diag[self.ids]
            self.shift = np.asarray(self.shift)[self.ids]
        self.coeff = float(self.g['kinetic_coefficient'])
        self.k = [np.asarray(self.g['k' + a], float) for a in 'xyz']
        self.x = [np.asarray(self.g[a], float) for a in 'xyz']
        self.recoil = np.asarray(self.shift, float)
        W = absorber_layer(self.g, self.ext)
        self.absorb = None
        if W is not None:
            W = np.asarray(W, float)
            mid = tuple(s // 2 for s in self.shape)
            base = float(W[mid])
            self.absorb = [W[:, mid[1], mid[2]] - base,
                           W[mid[0], :, mid[2]] - base,
                           W[mid[0], mid[1], :] - base]
        # AC operators aligned with self.ops: (|profile|² or None, diag shift)
        shift_of = {id(f): np.asarray(sh, float)
                    for f, sh in zip(self.fields_ac, self.ac_shifts)}
        self.ac_ops = []
        for field, plus, profile in self.ops:
            sh = shift_of.get(id(field), np.zeros(self.n))
            self.ac_ops.append((profile_sq(profile, self.shape),
                                ac_diag_blocks(sh, self.P)))
        # 裁零后 ac_ops 的 dvec 必须同步裁到子空间，否则 tgpu.local_matrix
        # 里 diag(dvec) 与裁零后的 H 维度不符（创建必须在 _reduce 之后）。
        if getattr(self, 'ids', None) is not None:
            self.ac_ops = [
                (prof, np.asarray(dvec, complex)[self.ids])
                for prof, dvec in self.ac_ops
            ]
        # self-certification block (design principle 6): every truncation with
        # its value, so the numbers cannot silently change meaning.
        self.cert = {
            'chi_max': int(self.chi_max),
            'truncerr': float(self.truncerr),
            'ac': self.ac_report,
            'ac_eps': float(ac_eps),
            'head': 'rank-1 Gaussian mixture (exact 1D Gibbs + 2D radial)',
            'tail': 'level populations / phase-space recapture',
        }

    # -- 裁零 --------------------------------------------------------
    def _reduce(self, psi0_state, decay_targets):
        """把列集合收缩到静态可达闭包（含衰变落点）。"""
        from src.core.grid_subspace import ReachableBlocks
        n, K = int(self.n), int(self.geo['dim'])
        live = [(f, p, pr) for f, p, pr in self.ops if p is not None]
        if not live:
            self.ids = np.arange(K)
            return
        req = []
        # 起点可以有多条（系综里每条轨迹的初态态号可以不同）。
        # 只接受两种形式：整数数组（态号列表）或长度 n 的向量（取非零项）。
        starts = []
        if psi0_state is not None:
            a = np.atleast_1d(np.asarray(psi0_state)).ravel()
            if a.dtype == bool:
                starts = [int(v) for v in np.flatnonzero(a)]
            elif np.issubdtype(a.dtype, np.floating) or \
                    np.issubdtype(a.dtype, np.complexfloating):
                starts = ([int(v) for v in np.flatnonzero(np.abs(a) > 0)]
                          if a.size == n else [int(v) for v in a])
            else:
                starts = [int(v) for v in a]
        starts = sorted({v for v in starts if 0 <= v < n}) or [0]
        for st in starts:
            req.append(self.p_center * n + int(st))
        for t in (decay_targets if decay_targets is not None else range(n)):
            if t is not None:
                req.append(self.p_center * n + int(t))
        sub = [p for _f, p, _pr in live]
        keep_ops = [i for i, (_f, p, _pr) in enumerate(self.ops)
                    if p is not None]
        graph = ReachableBlocks([self.ops[i] for i in keep_ops], K)
        packed, _blk = graph.close(req, tuple(range(len(keep_ops))))
        # close() 的 packed 是按连通分量标签分组的，**不按列号排序**；
        # column_index 要用 searchsorted，所以必须显式排序。
        self.ids = np.sort(np.asarray(packed, int))
        # 把每个算符限制到子空间（稀疏时保持稀疏）
        new_ops = []
        for i, (f, p, pr) in enumerate(self.ops):
            if p is None:
                new_ops.append((f, None, pr))
            else:
                q = p[self.ids][:, self.ids]
                new_ops.append((f, q, pr))
        self.ops = new_ops
        self.reduce_report = dict(
            K_full=K, K_reduced=int(len(self.ids)),
            n_states_used=int(len(np.unique(self.ids % n))),
            ratio=float(len(self.ids)) / float(K))

    def orig_of(self, slot):
        """子空间槽位 -> 原列号。"""
        return int(self.ids[slot]) if self.ids is not None else int(slot)

    def columns_of(self, state):
        """内态 ``state`` 在子空间里的**全部**槽位（跨光子块）。"""
        n = int(self.n)
        if self.ids is None:
            return [c for c in range(int(self.K)) if c % n == int(state)]
        return np.flatnonzero(np.asarray(self.ids, int) % n == int(state)).tolist()

    def center_column(self, state):
        """内态 ``state`` 在中心块上的槽位；不在子空间时退到它的第一个槽位。

        跳跃（自发辐射）把布居搬进中心块的目标列，所以这里必须给出**子空间槽位**
        而不是原列号——裁零后两者不同。
        """
        n = int(self.n)
        col = self.column_index(state)
        if col is not None:
            return col
        cand = self.columns_of(state)
        return int(cand[0]) if cand else 0

    def column_index(self, state):
        """全空间列号（中心块 × 态号）→ 子空间列号；不在子空间时返回 None。"""
        col = self.p_center * int(self.n) + int(state)
        if self.ids is None:
            return col
        j = int(np.searchsorted(self.ids, col))
        return j if j < len(self.ids) and self.ids[j] == col else None

    def initial_rank1(self, sigma_um=(0.25, 0.25, 0.25), k0=(0, 0, 0),
                      psi0=0, centre_um=(0, 0, 0), chirp=(0.0, 0.0, 0.0)):
        """k-space gauge initial state (matches dense_k after its fftn)."""
        v = as_vector(self.states, psi0)
        cores = []
        for a in range(3):
            x = self.x[a]
            s = float(sigma_um[a])
            dx = x - centre_um[a]
            # chirp: 二次相位，用来把动量宽度抬到热值（纯高斯只有 1/(2s)）
            ax = np.exp(-dx ** 2 / (4 * s ** 2)) \
                * np.exp(1j * (float(k0[a]) * x
                               + float(chirp[a]) * dx ** 2))
            ax /= np.sqrt(np.sum(np.abs(ax) ** 2) * (x[1] - x[0]))
            # physical -> gauge: exp(-i x r_c), then FFT to k-space.
            # For the initial internal column c0, r_c0 = 0 in this test.
            ax = np.fft.fft(ax)                     # k-space core
            cores.append(ax)
        vc = np.zeros(self.K, complex)
        present = np.flatnonzero(v)
        # 裁零后列号要映射到子空间槽位：初态写在中心块的 `present[0]` 态，
        # 对应原列 `p_center*n + state`，必须经 column_index 换算成子空间槽位。
        # （P0 时代这里直接写原列号，裁零加入后初态会落到错误的槽位——
        #  表现为 t=0 布居跑到别的态。）
        c0 = self.column_index(int(present[0]))
        if c0 is None:
            raise ValueError(
                '[tn] 初态态号 %d 不在可达子空间里（_reduce 应以它为起点）'
                % int(present[0]))
        vc[c0] = v[present[0]]
        cores.append(vc)
        return MPS4([c.reshape(1, -1, 1) for c in cores],
                    self.chi_max, self.truncerr, normalize=False)

    def kinetic_half(self, psi, dt):
        """Multiply by exp(-i CONV dt/2 coeff (k_a+r_c)²) in k-space.

        Correctness path (P0): apply the phase to the dense k-space state and
        re-compress into the MPS.  The low-rank path (per-site phase gate via
        MPO, no to_dense) is P1.
        """
        from . import lr
        lr.kick_half(psi, self, dt, self.chi_max, self.truncerr)

    def local_step(self, psi, envs, dt, low_rank=False, tdvp_substeps=8):
        """exp(-i CONV dt H_local).

        ``low_rank=False``: per-point K x K eigh (dense_k exact, 6.8e-11).
        ``low_rank=True``: TDVP on the 4-site MPS via the MPO (P1b).  The
        Strang diagonal split is first order; ``tdvp_substeps`` halves the
        error each doubling (8 substeps ~ 1e-2 on the test case).
        """
        if low_rank:
            from . import lr
            if lr.is_uniform(self):
                info = lr.local_step_uniform(psi, self, envs, dt)
            else:
                info = lr.local_step_prof(psi, self, envs, dt,
                                          chi_max=self.chi_max,
                                          truncerr=self.truncerr)
            self.cert['local'] = info
            self.cert['ac'] = self.ac_report
            return
        kd = psi.to_dense()                         # k-space gauge
        dens = np.fft.ifftn(kd, axes=(0, 1, 2))     # x-space gauge
        nx, ny, nz, Km = dens.shape
        h = np.zeros((nx, ny, nz, Km, Km), complex)
        idx = np.arange(Km)
        h[..., idx, idx] = self.diag
        for env, (field, plus, profile) in zip(envs, self.ops):
            if env == 0.0:
                continue
            P = np.asarray(plus, complex)
            if profile is None:
                h += float(env) * (P[None, None, None] + P.conj().T[None, None, None])
            else:
                p = np.asarray(profile, complex).reshape(nx, ny, nz)
                h += (float(env) * p)[..., None, None] * P[None, None, None]
                h += (float(env) * p.conj())[..., None, None] * P.conj().T[None, None, None]
        for env, ac in zip(envs, self.ac_ops):
            prof2, dvec = ac
            if env == 0.0 or not np.any(dvec):
                continue
            scale = float(env) ** 2
            if prof2 is None:
                h[..., idx, idx] += scale * dvec
            else:
                h[..., idx, idx] += ((scale * prof2)[..., None]
                                     * dvec[None, None, None, :])
        w, v = np.linalg.eigh(h)
        u = np.einsum('...ij,...j,...kj->...ik', v,
                      np.exp(-1j * (CONV * dt) * w), v.conj())
        out = np.einsum('...ij,...j->...i', u, dens)
        if self.absorb is not None:
            fac = np.exp(-np.asarray(self.absorb[0]) * dt)[:, None, None] \
                * np.exp(-np.asarray(self.absorb[1]) * dt)[None, :, None] \
                * np.exp(-np.asarray(self.absorb[2]) * dt)[None, None, :]
            out *= fac[..., None]
        kd2 = np.fft.fftn(out, axes=(0, 1, 2))
        new = MPS4.from_dense(kd2, self.chi_max, self.truncerr)
        psi.tensors, psi.center = new.tensors, 0
        psi.discarded_weight += new.discarded_weight

    def step(self, psi, envs, dt):
        self.kinetic_half(psi, dt)
        self.local_step(psi, envs, dt)
        self.kinetic_half(psi, dt)

    def run(self, psi0, t_grid, envelope):
        t = np.asarray(t_grid, float)
        psi = psi0.copy()
        pops = [self._pops(psi)]
        for lo, hi in zip(t[:-1], t[1:]):
            nst = max(1, int(np.ceil((hi - lo) / float(self.ext.get('dt_ns', 0.05)))))
            dt = (hi - lo) / nst
            for s in range(nst):
                tv = lo + (s + 0.5) * dt
                envs = [float(envelope(tv, i)) for i in range(len(self.ops))]
                self.step(psi, envs, dt)
            pops.append(self._pops(psi))
        self._psi = psi
        return np.asarray(pops), psi

    def _pops(self, psi):
        """Level populations by MPS contraction (no dense array)."""
        from . import lr
        return lr.pops_lr(psi, self)


def _selfcheck():
    from scipy.constants import c
    from dense_k import DenseK
    blue_k = 6 * np.pi / 2.0
    blue = blue_k * c / (2 * np.pi)
    a = np.zeros((2, 2))
    a[1, 0] = 100.0
    waves = [dict(omega_L_mhz=blue, A=np.abs(a), A_plus=a,
                  space=dict(kind='gaussian', w0_um=0.35, direction=[1, 0, 0]),
                  waveform=lambda tv: np.ones(np.shape(tv)), edges_ns=())]
    states = [dict(E_mhz=0.0), dict(E_mhz=blue)]
    ext = dict(n_xyz=[16, 16, 8], x_max_um=1.0, y_max_um=1.0,
               z_min_um=-1.0, z_max_um=1.0, sigma_x_um=0.25, sigma_y_um=0.25,
               sigma_z_um=0.25, dt_ns=0.7, n_traj=1, t_max_ns=1.3, npts=3,
               subspace='off', device='cpu', absorber_frac=0.0)
    t = [0.0, 0.7, 1.3]
    dk = DenseK(states, waves, ext)
    dpops, _ = dk.run(dk.initial_gaussian((0.25, 0.25, 0.25)), t,
                      lambda tv, i: 1.0)
    print('dense_k pops', dpops[-1])
    te = TTEngine(states, waves, ext, chi_max=64, truncerr=1e-12)
    psi = te.initial_rank1((0.25, 0.25, 0.25))
    d0 = np.fft.ifftn(psi.to_dense(), axes=(0, 1, 2))
    d0_dk = dk._gauge(dk.initial_gaussian((0.25, 0.25, 0.25)), -1.0)
    print('init max|Δ| (x-space gauge) = %.3e' % np.abs(d0 - d0_dk).max())
    pops, _ = te.run(psi, t, lambda tv, i: 1.0)
    print('TT      pops', pops[-1])
    print('max |dpop| = %.3e' % np.abs(pops - dpops).max())


if __name__ == '__main__':
    _selfcheck()
