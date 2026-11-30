# -*- coding: utf-8 -*-
"""单体三维外态的 torch 批处理引擎（``evolve_grid2``）。

对外接口与旧引擎签名对齐，便于将来整体切换；内核见
``grid2_torch.py`` 的说明。与旧引擎的三处**有意**差异（其余逐项等价）：

1. **吸收层是局域哈密顿量的虚对角元**，每步都在指数里（旧引擎每 8 步在一个
   特定相位点外挂一次掩膜，而且驱动分支整段跳过吸收）。
2. **传播步长网格只由 dt 与包络边沿决定**，输出采样点不切步（旧引擎拿采样点
   切步，于是全部账目随 npts 变）。采样落在步内时用"从上一格点的部分步"求值。
3. **轨迹维并进张量**：同一局域传播子（一次 eigh）对整批轨迹复用；衰变跳跃
   逐轨迹判定，但位置空间重构/FFT 整批一次。

读出支持 detector、phase_space 和束缚态投影。
"""
import time

import numpy as np
import torch

from src.core.evolve_util import CONV, as_vector
from .kernel import BatchObservables, Grid2Space, LocalKernel, real_of, resolve_backend


# =====================================================================
# 小工具
# =====================================================================
def _segments_no_samples(t, fields, dt):
    """步长网格：只切在包络边沿与端点，**不切在输出采样点**。

    区间内步长均匀（``ceil(区间/dt)`` 等分），形式与旧引擎 ``_time_segments``
    一致；唯一差别是不把 ``t`` 里的采样点当切点 ⇒ 物理与 npts 无关。
    """
    cuts = {float(t[0]), float(t[-1])}
    for field in fields:
        cuts.update(float(edge) for edge in field.get('edges_ns', ())
                    if t[0] < edge < t[-1])
    ordered = sorted(cuts)
    return [(lo, hi, max(1, int(np.ceil((hi - lo) / dt - 1e-12))))
            for lo, hi in zip(ordered[:-1], ordered[1:])]


def _floored(envs, floor):
    return tuple(0.0 if abs(v) < floor else v for v in envs)


def _envelope(wf, tv):
    if wf is None:
        return 1.0
    return float(np.asarray(wf(np.array([tv]))).flat[0])


class _Reconstructor:
    """动量规范（含 Sambe 块）→ 物理内态振幅。"""

    def __init__(self, space, geo, ids, n_phys, required=None):
        self.space = space
        self.ids = np.asarray(ids, dtype=np.int64)
        self.n = int(n_phys)
        self.P = int(geo['P'])
        self.p_center = int(geo['p_center'])
        self.K = int(self.ids.size)
        nphase = np.asarray(geo['nphase'], float)
        self.nphase = nphase - nphase[self.p_center]
        self.physical_ids = np.unique(self.ids % self.n)
        slots = self.ids % self.n
        self.slots = slots
        self.slots_t = torch.as_tensor(slots, dtype=torch.long,
                                       device=space.device)
        self.central_only = bool(np.array_equal(
            self.ids, self.p_center * self.n + self.physical_ids))
        self.photon_slots = []
        if not self.central_only:
            photons = self.ids // self.n
            for photon in np.unique(photons):
                selected = np.flatnonzero(photons == photon)
                # target 必须是 ``physical_ids`` 里的**位置**，不是物理态编号：
                # amp 的最后一维只有 len(physical_ids) 宽（compact 时可能远小于 n）。
                # 用 slots[selected] 当索引会在"部分物理态可达"时越界/串列。
                positions = np.searchsorted(self.physical_ids, slots[selected])
                self.photon_slots.append((
                    int(photon),
                    torch.as_tensor(selected, dtype=torch.long,
                                    device=space.device),
                    torch.as_tensor(positions, dtype=torch.long,
                                    device=space.device)))
        centre = self.p_center * self.n + np.arange(self.n)
        self.center_cols = np.searchsorted(self.ids, centre)
        self.center_present = np.isin(centre, self.ids)
        if required is not None:
            missing = [int(c) for c in np.asarray(required, int)
                       if c not in set(self.ids.tolist())]
            if missing:
                raise ValueError(
                    'grid2: 需要的列 %s 不在列集合内（初态列或衰变落点会被'
                    '静默丢掉）。拒绝继续；请改用 subspace="off" 或扩大可达集。'
                    % missing)

    def __call__(self, psi_x, tv):
        """psi_x (B,P,K)（规范帧）→ amp (B,P,len(physical_ids))（物理帧）。"""
        B, P, _K = psi_x.shape
        if self.central_only and _K == len(self.physical_ids):
            return psi_x
        amp = torch.zeros((B, P, len(self.physical_ids)), dtype=psi_x.dtype,
                          device=psi_x.device)
        for photon, source, target in self.photon_slots:
            if self.nphase[photon] == 0.0:
                amp[:, :, target] += psi_x[:, :, source]
            else:
                factor = torch.as_tensor(
                    np.exp(-1j * self.nphase[photon] * float(tv)),
                    dtype=psi_x.dtype, device=psi_x.device)
                amp[:, :, target] += psi_x[:, :, source] * factor
        return amp


# =====================================================================
# 引擎
# =====================================================================
class _Grid2Run:
    """一次 ``evolve_grid2`` 调用的全部状态。"""

    def __init__(self, states, fields, psi0, t, ext, decays, log, cancel, progress):
        self.states = list(states)
        self.fields = list(fields or [])
        self.psi0 = psi0
        self.t = np.asarray(t, float)
        self.ext = dict(ext or {})
        self.decays = list(decays or [])
        self.log = log or (lambda *a: None)
        self.cancel = cancel
        self.progress = progress
        self.warnings = []

    # -- 一次性准备 --------------------------------------------------
    def setup(self):
        from src.core.grid_fields import _assemble_grid_fields, _decay_channels
        from src.core.grid_geometry import absorber_layer, grid_from_spec
        from src.core.grid_modes import ENV_FLOOR, _trap_modes
        self.ENV_FLOOR = ENV_FLOOR
        ext = self.ext
        self._refuse_unimplemented()

        subspace = str(ext.get('subspace', 'off'))
        if subspace not in ('off', 'exact'):
            raise ValueError('dynamic.external.subspace 须为 off 或 exact')
        self.compact = subspace == 'exact'
        self.g = grid_from_spec(ext)
        g = self.g
        self.shape = (int(g['nx']), int(g['ny']), int(g['nz']))
        self.dv = float(g['dv'])
        self.n = len(self.states)
        if self.n == 0:
            raise ValueError('grid2 需要至少一个能级')
        self.energies = np.array([float(s['E_mhz']) for s in self.states])
        self.temperature = float(ext.get('bbr_temperature_K') or 0.0)
        if not np.isfinite(self.temperature) or self.temperature < 0.0:
            raise ValueError('bbr_temperature_K 须为有限非负数')

        # 吸收层：与旧引擎同一张速率表，这里只把它拆成三根一维（W 按轴可加）
        W = absorber_layer(g, ext)
        self.absorb_axes = None
        if W is not None:
            W = np.asarray(W, float)
            if not np.all(np.isfinite(W)) or np.any(W < 0.0):
                raise ValueError('grid2 吸收层速率须为有限非负数')
            # 拆法是唯一的：在另外两轴的**中心**切片，再减掉中心点的常数。
            # （切在 index 0 会带上另外两轴壁上的常数，等于给全盒子加了一层
            #   均匀吸收 —— 这正是"每步乘掩膜"那类写法最容易犯的错。）
            mid = (self.shape[0] // 2, self.shape[1] // 2, self.shape[2] // 2)
            base = float(W[mid])
            axes = [W[:, mid[1], mid[2]] - base,
                    W[mid[0], :, mid[2]] - base,
                    W[mid[0], mid[1], :] - base]
            rebuilt = (axes[0][:, None, None] + axes[1][None, :, None]
                       + axes[2][None, None, :])
            if not np.allclose(rebuilt, W, rtol=0.0, atol=1e-12):
                raise ValueError(
                    'grid2 吸收层不是逐轴可加的（|ΔW|max=%.3g）；'
                    '这种形状无法写成 exp(-Wx dt)⊗exp(-Wy dt)⊗exp(-Wz dt)，'
                    '拒绝继续。' % float(np.abs(rebuilt - W).max()))
            self.absorb_axes = axes

        # 活动光场（飞行期关掉的场仍可用于 prepare/recapture）
        self.active_fields = []
        reference_lo = np.nextafter(self.t[0], self.t[-1])
        reference_hi = np.nextafter(self.t[-1], self.t[0])
        for field in self.fields:
            owner = getattr(field['waveform'], '__self__', None)
            span = (owner.span(reference_lo, reference_hi)
                    if hasattr(owner, 'span') else None)
            if span != (0.0, 0.0):
                self.active_fields.append(field)
        propagation_options = self._field_options(self.active_fields)
        self.geo, self.shift, self.ops = _assemble_grid_fields(
            self.active_fields, self.energies - self.energies.min(),
            propagation_options, g, compact=self.compact)
        geo = self.geo
        self.P, self.dim, self.p_center = geo['P'], geo['dim'], geo['p_center']
        self.center_start = self.p_center * self.n

        # 列集合：dense = 全部；compact = 初态出发的**静态**可达闭合集（全波段并图），
        # 再并上初态列与**全部衰变落点**列（旧引擎在跳跃时动态加列，这里一次性
        # 备好；零列在幺正演化下严格保持为零 ⇒ 数值等价，且每一步列集合相同，
        # 于是同一传播子可以在整批轨迹上共享）。
        self.internal_initial = as_vector(self.states, self.psi0)
        start = np.flatnonzero(self.internal_initial) + self.center_start
        self.gamma, self.channels = _decay_channels(
            self.decays, self.states, self.temperature)
        self.sources = np.array([ch[0] for ch in self.channels], int)
        self.fractions = np.array([ch[2] / self.gamma[ch[0]]
                                   for ch in self.channels])
        self.n_chan = len(self.channels)
        targets = ([ch[1] for ch in self.channels if ch[1] is not None]
                   if self.n_chan else [])
        self.jump_targets = np.unique(np.asarray(targets, int)) if targets else \
            np.zeros(0, int)
        jump_columns = self.center_start + self.jump_targets
        self.device, self.dtype = resolve_backend(ext)
        self._readouts()
        required = np.union1d(start, jump_columns)
        if self.compact:
            from src.core.grid_subspace import ReachableBlocks
            from src.core.grid_bound_modes import TrapBasis
            if self.gibbs is not None:
                prepared = [self.gibbs_target]
            elif self.mixture is not None:
                prepared = [self.mixture_target]
            elif isinstance(self.preparation, TrapBasis):
                prepared = list(self.preparation.by_state)
            elif self.preparation is not None:
                prepared = np.flatnonzero(np.any(self.preparation, axis=(0, 1, 2, 3)))
            else:
                prepared = []
            required = np.union1d(required, self.center_start + np.asarray(prepared, int))
            reach = ReachableBlocks(self.ops, self.dim)
            packed, _blocks = reach.close(required, tuple(range(len(self.ops))))
            self.ids = np.sort(packed)
        else:
            self.ids = np.arange(self.dim, dtype=np.int64)

        self.space = Grid2Space(g, self.ids, self.shift, ext, self.device,
                                self.dtype, absorb_axes=self.absorb_axes)
        self.recon = _Reconstructor(self.space, geo, self.ids, self.n,
                                    required=required)
        self.obs = BatchObservables(g, self.space)
        self.waveforms = [field['waveform'] for field, _, _ in self.ops]

        # 局域传播子（标量轮廓折进算符，与旧引擎同一约定）
        waves = []
        for _field, operator, profile in self.ops:
            if hasattr(operator, 'toarray'):          # compact 路径给出稀疏算符
                block = operator[self.ids, :][:, self.ids]
                plus = np.asarray(block.toarray(), complex)
            else:
                plus = np.asarray(np.asarray(operator, complex)[np.ix_(self.ids,
                                                                      self.ids)])
            waves.append((plus, plus.conj().T.copy(), profile))
        self.kernel = LocalKernel(self.space, geo['diag'][self.ids], waves, ext)
        self._internal_cache = {}
        self._diag_cache = {}
        _flag = (ext or {}).get('timing')
        self._timing = bool(_flag)
        self._t_acc = {}
        self.detector = None
        if ext.get('detector') is not None:
            # 判据（区域 + 内态白名单 → 切片）直接复用 grid_detector.GridDetector，
            # 这里只把它变成 torch 切片求和。
            from src.core.grid_detector import GridDetector
            self.detector = GridDetector(ext['detector'], g, self.states)
            cols = self.detector.selection(self.recon.physical_ids)
            self.det_columns = cols[0]
            self.det_region = tuple(cols[1:])

        self.gamma_t = torch.as_tensor(self.gamma, dtype=torch.float64, device=self.device)
        self.sources_t = torch.as_tensor(self.sources, dtype=torch.long, device=self.device)
        self.fractions_t = torch.as_tensor(self.fractions, dtype=torch.float64, device=self.device)

        self.norm_guard = bool(ext.get('norm_guard', True))
        self.norm_track = bool(ext.get('norm_track', True))
        self.norm_every = max(1, int(ext.get('norm_guard_every', 20)))
        if self.n_chan and self.gamma.max() * self._dt_max() * 1e-3 > 0.1:
            self.warn('[grid2] 最大 Γ dt > 0.1；每步只允许一次跳跃，请检查 dt 收敛')
        if ext.get('external_view', True):
            self.warn('[grid2] external_view 未实现（诊断量，不影响物理）')
        if ext.get('profile_bins'):
            self.warn('[grid2] 按各格点的复电场传播，profile_bins 已停用')
        return self

    def _field_options(self, fields):
        orders = self.ext.get('M')
        if not isinstance(orders, (list, tuple)):
            return self.ext
        carriers = list(dict.fromkeys(f['omega_L_mhz'] for f in self.fields))
        if len(carriers) != len(orders):
            raise ValueError('dynamic.external.M 列表须与光场载频数一致')
        by_carrier = dict(zip(carriers, orders))
        selected = dict.fromkeys(f['omega_L_mhz'] for f in fields)
        return dict(self.ext, M=[by_carrier[f] for f in selected])

    def _refuse_unimplemented(self):
        """把"另一套判据/另一套账目"的入口显式拒绝，绝不静默。"""
        ext = self.ext
        for key, what in (('fluorescence', '荧光账目'),
                          ('calibrated_readout', '标定读出')):
            if ext.get(key) is not None:
                raise NotImplementedError(
                    'grid2 未实现 %s。它属于另一套读出/账目，不能在 grid2 里'
                    '静默近似；请先用归档引擎跑该算例，或给 grid2 补一条'
                    '与旧引擎逐位对拍的实现。' % what)

    def _readouts(self):
        from src.core.grid_fields import _assemble_grid_fields
        from src.core.grid_modes import _trap_modes
        ext, g = self.ext, self.g
        self.trap_cache = {}
        self.readout_reports = []
        self.preparation = None
        self.prep_probability = None
        self.prep_sigma = None
        self.gibbs = None
        self.mixture = None
        self.mixture_target = None
        self.prep_energies = None
        self.projector = None
        self.recapture_basis = None
        self.recapture_rows = None
        self.recapture_mode = None
        self.recapture_energies = None
        self.phase_space = None
        self.phase_space_columns = None
        prep_spec = ext.get('prepare')
        if isinstance(prep_spec, dict) and str(prep_spec.get('kind', '')) == 'harmonic':
            # 标量链完全复用旧实现（场曲率 → 阱深 → σ/n̄/ω），只有**张量**部分
            # （包络、热速度斜坡）在 build_initial 里落到 torch。
            from src.core.grid_harmonic import trap_harmonic_state
            from src.core.grid_phase_space import derive_depth_mhz
            traps = [f for f in self.fields if f.get('label') == prep_spec.get('field')]
            if len(traps) != 1 or (traps[0].get('space') or {}).get('kind') != 'gaussian':
                raise ValueError('grid2 prepare.kind=harmonic 的 field 须唯一指向一束高斯阱光')
            labels = prep_spec.get('state_labels')
            target = [i for i, s in enumerate(self.states)
                      if labels is None or s.get('label') in labels]
            if not target:
                raise ValueError('grid2 prepare.kind=harmonic 的 state_labels 未匹配任何态')
            energies_prep = np.array([float(s['E_mhz']) for s in self.states])
            geo_p, _, ops_p = _assemble_grid_fields(
                traps, energies_prep - energies_prep.min(), self._field_options(traps), g,
                compact=False)
            _, raising_p, _ = ops_p[0]
            depth_mhz = derive_depth_mhz(
                geo_p['diag'], raising_p,
                int(geo_p['p_center'] * len(self.states) + target[0]))
            space_spec = traps[0]['space']
            waist_um = float(space_spec.get('w0_um') or space_spec.get('w0') or 1.0)
            wavelength_nm = 2.99792458e8 / (float(traps[0]['omega_L_mhz']) * 1e6) * 1e9
            temperature = float(prep_spec.get('temperature_K',
                                              ext.get('thermal_K') or 0.0))
            sigma, nbar, omega = trap_harmonic_state(
                depth_mhz=depth_mhz, waist_um=waist_um,
                wavelength_nm=wavelength_nm, mass_kg=g['mass_kg'],
                temperature_K=temperature)
            self.prep_sigma = np.asarray(sigma, float)
            self.warn(
                '[grid2] prepare.kind=harmonic：用的是谐振近似初态（宽度由场曲率'
                '解析得到，未解束缚模）。阱深 %.6g MHz、sigma=%.3f/%.3f/%.3f um、'
                'nbar=%.2f/%.2f/%.2f；要精确请改用 prepare 显式束缚模。'
                % (depth_mhz, sigma[0], sigma[1], sigma[2],
                   nbar[0], nbar[1], nbar[2]))
            self.readout_reports.append(dict(
                stage='prepare', kind='harmonic', depth_mhz=float(depth_mhz),
                waist_um=waist_um, wavelength_nm=float(wavelength_nm),
                sigma_um=[float(v) for v in sigma], nbar=[float(v) for v in nbar],
                omega_hz=[float(v) for v in omega], approximation=True,
                states=[self.states[i]['label'] for i in target]))
        if (isinstance(prep_spec, dict)
                and str(prep_spec.get('kind', '')) == 'gibbs'):
            self._setup_gibbs(prep_spec)
        elif (isinstance(prep_spec, dict)
              and str(prep_spec.get('kind', '')) == 'gaussian_mixture'):
            self._setup_gaussian_mixture(prep_spec)
        elif prep_spec is not None and not (
                isinstance(prep_spec, dict)
                and str(prep_spec.get('kind', '')) in ('harmonic',
                                                       'gaussian_mixture')):
            self.prep_energies, self.preparation = _trap_modes(
                prep_spec, self.states, self.fields, ext, g, 0.0,
                self.internal_initial, self._check_cancel, self.trap_cache,
                self.readout_reports, 'prepare')
            if not len(self.prep_energies):
                raise ValueError('grid2 制备阱没有满足条件的束缚态')
            temperature = float(prep_spec.get('temperature_K',
                                              ext.get('thermal_K') or 0.0))
            if not np.isfinite(temperature) or temperature < 0.0:
                raise ValueError('grid2 制备温度须为有限非负数')
            from scipy.constants import h, k as kb
            above = self.prep_energies - self.prep_energies.min()
            if temperature:
                self.prep_probability = np.exp(-h * 1e6 * above / (kb * temperature))
            else:
                self.prep_probability = (above < 1e-9).astype(float)
            self.prep_probability /= self.prep_probability.sum()
        spec = ext.get('recapture')
        if spec is not None:
            from src.core.grid_bound_modes import TrapBasis
            from src.core.grid_bound_projection import BoundSpectralProjector
            if isinstance(spec, dict) and spec.get('phase_space') is not None:
                # 相空间判据（E = ½mv² + U(r) < 0）：判据本体直接复用
                # grid_phase_space.PhaseSpaceReadout（逐态阱势 + 从 ψ 读动量），
                # 这里只负责把批处理态送进它。
                from src.core.grid_phase_space import PhaseSpaceReadout
                ps_spec = (spec['phase_space']
                           if isinstance(spec['phase_space'], dict) else {})
                traps = [f for f in self.fields if f.get('label') == spec.get('field')]
                if len(traps) != 1 or (traps[0].get('space') or {}).get('kind') != 'gaussian':
                    raise ValueError('grid2 recapture.phase_space.field 须唯一指向一束高斯阱光')
                labels = spec.get('state_labels')
                wanted = [i for i, s in enumerate(self.states)
                          if labels is None or s.get('label') in labels]
                if not wanted:
                    raise ValueError('grid2 recapture.phase_space.state_labels 未匹配任何态')
                energies_for_trap = np.array([float(s['E_mhz']) for s in self.states])
                geo_ps, _, ops_ps = _assemble_grid_fields(
                    traps, energies_for_trap - energies_for_trap.min(),
                    self._field_options(traps), g, compact=False)
                _field_ps, raising_ps, profile_ps = ops_ps[0]
                targets = [int(geo_ps['p_center'] * self.n + w) for w in wanted]
                temperature = ps_spec.get('temperature_K',
                                          self.ext.get('thermal_K') or 1e-9)
                self.phase_space = PhaseSpaceReadout(
                    g, geo_ps['diag'], raising_ps, targets, profile_ps,
                    temperature_K=temperature, mass_kg=g['mass_kg'],
                    samples=int(ps_spec.get('samples', 96)))
                self.phase_space_columns = np.asarray(wanted, int)
                # 判据参数搬成 device 张量：掩码/求和全在 torch 上（一整个 run 一次）
                self.ps_depth_t = torch.as_tensor(
                    np.ascontiguousarray(self.phase_space.depth_per_point_mhz),
                    dtype=real_of(self.dtype), device=self.device)
                self.recapture_mode = 'phase_space'
                self.readout_reports.append(dict(
                    stage='recapture',
                    depth_mhz=[float(v) for v in
                               np.atleast_1d(self.phase_space.depth_mhz)],
                    temperature_K=float(self.phase_space.temperature_K),
                    sigma_v_m_per_s=float(self.phase_space.sigma_v),
                    field=spec.get('field'),
                    states=[self.states[i]['label'] for i in wanted]))
                return
            self.recapture_energies, modes = _trap_modes(
                spec, self.states, self.fields, ext, g, self.t[-1],
                self.internal_initial, self._check_cancel, self.trap_cache,
                self.readout_reports, 'recapture')
            if isinstance(modes, TrapBasis):
                self.recapture_mode = 'basis'
                self.recapture_basis = modes
            elif isinstance(modes, BoundSpectralProjector):
                self.recapture_mode = 'projector'
                self.projector = modes
            else:
                self.recapture_mode = 'rows'
                self.recapture_rows = modes.conj()

    def warn(self, message):
        self.warnings.append(message)

    def _dt_max(self):
        return float(self.ext.get('dt_ns', 0.05))

    def _check_cancel(self):
        if ((self.cancel is not None and self.cancel.is_set())
                or (self.progress is not None and len(self.progress) > 1
                    and self.progress[1])):
            raise RuntimeError('cancelled')

    # -- 初态（torch 原生：整态一次成形，无 numpy 大数组搬运）----------
    def _sigma_um(self):
        """初态宽度：``prepare.kind=harmonic`` 时用派生值，否则用 ext 的手填值。"""
        if self.prep_sigma is not None:
            return np.asarray(self.prep_sigma, float)
        ext = self.ext
        sigma = np.array([float(ext.get('sigma_' + a + '_um',
                                       ext.get('sigma_z_um', 1.0)))
                          for a in 'xyz'])
        return sigma

    def _k_rows(self, batch, rngs):
        """每轨迹的初动量（rad/µm）：k0 + 热速度抽样。

        热抽样用**宿主 numpy 单流**：旧引擎是 ``rng.normal(scale, size=3)`` 逐轨迹
        调用，等价于一次性 ``normal(size=(n_traj,3))`` 的前 n 行 —— 这样同一个
        seed 下两引擎抽到**同一组**速度（验收要求逐点对拍）。它只有 3n 个数，
        不是"网格规模"的搬运。
        """
        ext = self.ext
        k0 = np.asarray(ext.get('k0_xyz_per_um',
                                [0.0, 0.0, ext.get('k0_per_um', 0.0)]), float)
        if k0.shape != (3,) or not np.all(np.isfinite(k0)):
            raise ValueError('grid2 k0_xyz_per_um 须为有限三维矢量')
        rows = np.tile(k0, (len(batch), 1))
        if self.thermal_k:
            rows = rows + self._thermal_rows[batch]
        return rows

    def build_initial(self, batch, rngs):
        """→ (B, nx, ny, nz, K) 物理帧位置波函数（随后 from_physical + fft）。

        包络、k0/热速度斜坡、内态放置全部在 torch 上；只有两个例外是**标量或
        小数组**：``thermal_K`` 的 3n 个速度（要与旧引擎同流）、以及束缚模数组
        （求解器本身是 numpy 接口，按模上传**一次**并缓存）。
        """
        from src.core.grid_bound_modes import TrapBasis
        ext, space, dtype = self.ext, self.space, self.dtype
        dev, real = self.device, space.real
        nx, ny, nz = self.shape
        B = len(batch)
        if getattr(self, 'gibbs_sampler', None) is not None:
            col = int(self.recon.center_cols[self.gibbs_target])
            col_t = torch.as_tensor([col], dtype=torch.long, device=dev)
            out = torch.zeros((B, nx, ny, nz, space.K), dtype=dtype, device=dev)
            norms = np.zeros(B)
            for b in range(B):
                gen = torch.Generator(device=dev)
                gen.manual_seed(int(self._gibbs_seed_base) + int(batch[b]))
                xi = torch.randn((nx, ny, nz), generator=gen,
                                 dtype=self.space.real, device=dev)
                wave = self.gibbs_sampler.sample(xi)
                info = self.gibbs_sampler.info
                self.probe_logs[batch[b]] = info['log_probe_weight']
                self.unconverged_probes += int(not info['converged'])
                self.max_probe_diff = max(self.max_probe_diff, info['convergence_diff'])
                self.max_log_weight_diff = max(self.max_log_weight_diff, info['log_weight_diff'])
                norm = float((wave.double() ** 2).sum()) * self.dv
                norms[b] = norm
                wave = wave / np.sqrt(norm)
                out[b][..., col_t] = wave.to(dtype).unsqueeze(-1)
            if not getattr(self, '_gibbs_reported', False):
                self._gibbs_reported = True
                info = dict(self.gibbs_sampler.info)
                self.readout_reports.append(dict(
                    stage='prepare', kind='gibbs',
                    modes_kept=None, modes_total=None, dropped_weight=0.0,
                    overlap_norm=float(norms.mean()), method='lanczos_half_boltzmann',
                    states=[self.states[self.gibbs_target]['label']], **info))
            return out
        if self.mixture is not None:
            # 经典非相干混合：每个轨迹是一个**纯高斯**，振幅不跨轨迹相加；
            # 轨迹权重走 probe_logs → _weight_batch → pops 加权平均。
            rows = self.mixture['rows']
            x, y, z = space.coords_t
            centre = [0.5 * (float(a[0]) + float(a[-1])) for a in space.axes]
            col = int(np.searchsorted(
                self.ids, self.center_start + self.mixture_target))
            col_t = torch.as_tensor([col], dtype=torch.long, device=dev)
            out = torch.zeros((B, nx, ny, nz, space.K), dtype=dtype, device=dev)
            for b in batch:
                i = int(b)
                row = rows[i]
                c = row[0:3]          # centre, measured from box centre (um)
                s = row[3:6]          # density widths (um)
                k = row[6:9]          # mean momentum (rad/um)
                nrm = (2.0 * np.pi * s ** 2) ** -0.25
                xr, yr, zr = x - centre[0], y - centre[1], z - centre[2]
                ax = (float(nrm[0]) * torch.exp(-((xr - c[0]) ** 2)
                                                / (4.0 * s[0] ** 2))
                      * torch.exp(1j * float(k[0]) * xr))
                ay = (float(nrm[1]) * torch.exp(-((yr - c[1]) ** 2)
                                                / (4.0 * s[1] ** 2))
                      * torch.exp(1j * float(k[1]) * yr))
                az = (float(nrm[2]) * torch.exp(-((zr - c[2]) ** 2)
                                                / (4.0 * s[2] ** 2))
                      * torch.exp(1j * float(k[2]) * zr))
                out[b][..., col_t] = (ax[:, None, None] * ay[None, :, None]
                                      * az[None, None, :]).unsqueeze(-1)
                self.probe_logs[i] = float(np.log(row[9]))
            return out
        x, y, z = space.coords_t
        sig = torch.as_tensor(self._sigma_um(), dtype=real, device=dev)
        if not bool(torch.all(torch.isfinite(sig))) or bool(torch.any(sig <= 0)):
            raise ValueError('grid2 高斯初始原子波包的宽度须为有限正数')
        centre = [float(ext.get(a + '0_um', 0.0)) for a in 'xyz']
        rx = (x - centre[0]) / (2.0 * sig[0])
        ry = (y - centre[1]) / (2.0 * sig[1])
        rz = (z - centre[2]) / (2.0 * sig[2])
        packet = torch.exp(-(rx.view(nx, 1, 1) ** 2 + ry.view(1, ny, 1) ** 2
                             + rz.view(1, 1, nz) ** 2))
        if self.preparation is None:
            norm = float((packet.double() ** 2).sum()) * self.dv
            if not np.isfinite(norm) or norm <= 0:
                raise ValueError('grid2 初态波函数范数无效')
            packet = packet / np.sqrt(norm)
        k = self._k_rows(batch, rngs)
        self.k_sampled[batch] = k
        k_t = torch.as_tensor(k, dtype=real, device=dev)
        phase = (k_t[:, 0].view(B, 1, 1, 1) * x.view(1, nx, 1, 1)
                 + k_t[:, 1].view(B, 1, 1, 1) * y.view(1, 1, ny, 1)
                 + k_t[:, 2].view(B, 1, 1, 1) * z.view(1, 1, 1, nz))
        wave = packet.view(1, nx, ny, nz) * torch.exp(1j * phase)
        out = torch.zeros((B, nx, ny, nz, space.K), dtype=dtype, device=dev)
        if self.preparation is None:
            present = np.flatnonzero(self.internal_initial)
            cols = torch.as_tensor(np.searchsorted(
                self.ids, self.center_start + present), dtype=torch.long,
                device=dev)
            amp = torch.as_tensor(self.internal_initial[present], dtype=dtype,
                                  device=dev)
            out[..., cols] = wave.unsqueeze(-1) * amp
            return out
        if self.gibbs is not None:
            kept = self.gibbs['keep']
            weights = self.gibbs['weights']
            modes = self._gibbs_modes(kept)
            norms = np.zeros(B)
            for b in range(B):
                phases = rngs[b].uniform(0.0, 2.0 * np.pi, len(kept))
                acc = torch.zeros((nx, ny, nz, space.K), dtype=dtype, device=dev)
                for (cols_t, mode_t), weight, phi in zip(modes, weights, phases):
                    acc[..., cols_t] += (float(np.sqrt(weight))
                                         * complex(np.exp(1j * phi)) * mode_t)
                norm = float((acc.real.double() ** 2
                              + acc.imag.double() ** 2).sum()) * self.dv
                if not np.isfinite(norm) or norm <= 0:
                    raise ValueError('grid2 prepare.kind=gibbs 的叠加态范数无效')
                norms[b] = norm
                out[b] = acc / np.sqrt(norm)
            if not getattr(self, '_gibbs_reported', False):
                self._gibbs_reported = True
                self.readout_reports.append(dict(
                    stage='prepare', kind='gibbs',
                    modes_kept=int(len(kept)),
                    modes_total=int(len(self.preparation)),
                    dropped_weight=float(self.gibbs['dropped']),
                    overlap_norm=float(norms.mean()),
                    states=[self.states[int(self.ids[int(c)] % self.n)]
                            ['label']
                            for c in np.unique(np.concatenate(
                                [c.cpu().numpy() for c, _ in modes]))]))
            return out
        for b, rng in enumerate(rngs):
            mode = int(rng.choice(len(self.preparation), p=self.prep_probability))
            cols_t, mode_t = self._mode(mode, space, dev, dtype)
            out[b][..., cols_t] = mode_t
        return out

    def _setup_gibbs(self, prep_spec):
        """吉布斯初态：**半玻尔兹曼抽样**（不再枚举束缚模）。

        H = K + U(r)，U 为目标通道的带符号光移（从局域哈密顿量的本征值插值）。
        一条轨迹一个随机向量 ξ ⇒ 一个 ψ；集合平均就是截断吉布斯态。
        """
        from src.core.grid_fields import _assemble_grid_fields
        from .gibbs import HalfBoltzmannGibbs, kT_mhz, dressed_potential_mhz

        ext, g = self.ext, self.g
        if float(ext.get('thermal_K') or 0.0):
            raise ValueError(
                'grid2 prepare.kind=gibbs 已含动量分布，不能再设 '
                'dynamic.external.thermal_K（会重复计入）')
        traps = [f for f in self.fields if f.get('label') == prep_spec.get('field')]
        if len(traps) != 1 or (traps[0].get('space') or {}).get('kind') != 'gaussian':
            raise ValueError('grid2 prepare.kind=gibbs 的 field 须唯一指向一束高斯阱光')
        labels = prep_spec.get('state_labels')
        if labels is None:
            init = np.flatnonzero(self.internal_initial)
            if len(init) != 1:
                raise ValueError('grid2 prepare.kind=gibbs 在叠加初态下须显式给 state_labels')
            targets = [int(init[0])]
        else:
            targets = [i for i, st in enumerate(self.states)
                       if st.get('label') in labels]
        if len(targets) != 1:
            raise ValueError('grid2 prepare.kind=gibbs 需要**唯一**目标态（state_labels）')
        energies = np.array([float(st['E_mhz']) for st in self.states])
        geo_p, _, ops_p = _assemble_grid_fields(
            traps, energies - energies.min(), self._field_options(traps), g, compact=False)
        target_col = int(geo_p['p_center'] * self.n + targets[0])
        U = dressed_potential_mhz(
            geo_p['diag'], ops_p[0][1], target_col,
            np.asarray(ops_p[0][2]), table_n=int(prep_spec.get('shift_table_n', 96)))
        temperature = float(prep_spec.get('temperature_K',
                                          ext.get('thermal_K') or 0.0))
        sampler = HalfBoltzmannGibbs(
            g['kin3'], U, kT_mhz(temperature),
            K_max=int(prep_spec.get('lanczos_K', 120)),
            tol=float(prep_spec.get('lanczos_tol', 1e-5)),
            device=self.device,
            dtype=real_of(self.dtype))
        self.gibbs_sampler = sampler
        self.gibbs_target = int(targets[0])
        self.gibbs = dict(sampler=True)
        self.warn('[grid2] prepare.kind=gibbs：半玻尔兹曼抽样（Lanczos + Krylov 谱滤波），'
                  '不枚举束缚模。kT/h=%.4g MHz、阱底 %.3f MHz、目标态 %s'
                  % (sampler.kT, float(np.min(U)),
                     self.states[targets[0]]['label']))

    def _setup_gaussian_mixture(self, prep_spec):
        """通用高斯混合初态：外部表 → 经典非相干轨迹系综。

        引擎不内置任何实验分量值；表由 ``prepare.table_file`` 指定。
        """
        from . import gaussian_mixture as GM

        table, target, rows = GM.validate_spec(
            prep_spec, self.ext, self.states, self.internal_initial,
            method='grid2')
        mom = GM.moments(rows)
        self.mixture = dict(table=table, rows=rows, moments=mom,
                            spec=dict(prep_spec))
        self.mixture_target = int(target)
        # 一条表行 = 一条轨迹；mirror_kz 时表行已展开为 ±kz 两条。
        self.ext['n_traj'] = int(len(rows))
        self.warn('[grid2] prepare.kind=gaussian_mixture：外部表 %d 行 → %d 轨迹，'
                  '经典非相干混合（按权重对概率贡献，不做振幅叠加）'
                  % (len(table['rows']), len(rows)))
        self.readout_reports.append(dict(
            stage='prepare', kind='gaussian_mixture',
            n_comp=int(len(table['rows'])),
            n_traj=int(len(rows)),
            table_file=str(prep_spec.get('table_file')),
            mirror_kz=bool(prep_spec.get('mirror_kz', False)),
            weight_sum=float(mom['weight_sum']),
            position_variance_um2=mom['position_variance'].tolist(),
            momentum_variance_per_um2=mom['momentum_variance'].tolist(),
            states=[self.states[target]['label']]))

    def _mode(self, index, space, dev, dtype):
        """取一条束缚模并**缓存已上传的 torch 副本**（同一个模只搬一次）。"""
        cache = getattr(self, '_mode_cache', None)
        if cache is None:
            cache = self._mode_cache = {}
        if index in cache:
            return cache[index]
        from src.core.grid_bound_modes import TrapBasis
        g = self.g
        if isinstance(self.preparation, TrapBasis):
            ids_t, wave = self.preparation.sample(int(index), dtype=np.complex128)
            local = self.center_start + np.asarray(ids_t, int)
        else:
            wave = np.asarray(self.preparation[int(index)])
            ids_t = np.flatnonzero(np.any(wave != 0, axis=(0, 1, 2)))
            wave = wave[..., ids_t]
            local = self.center_start + ids_t
        cols = np.searchsorted(self.ids, local)
        # 只上传模覆盖的包围盒（束缚模在内部切片以外恒为零）
        wave = np.ascontiguousarray(wave)
        item = (torch.as_tensor(cols, dtype=torch.long, device=dev),
                torch.as_tensor(wave, dtype=dtype, device=dev))
        cache[index] = item
        return item

    def _gibbs_modes(self, kept):
        """把要保留的模逐个上传成 (cols, mode) 列表（每个模只搬一次）。"""
        cache = getattr(self, '_gibbs_cache', None)
        if cache is not None and cache[0] == tuple(int(i) for i in kept):
            return cache[1]
        space, dev, dtype = self.space, self.device, self.dtype
        modes = [self._mode(int(i), space, dev, dtype) for i in kept]
        self._gibbs_cache = (tuple(int(i) for i in kept), modes)
        return modes

    def _make_rngs(self, n_traj, seed):
        """逐轨迹独立 RNG。

        n_traj==1 时**就是**旧引擎的 ``default_rng(seed)``（同一串数，可逐位对拍）；
        多轨迹用 ``SeedSequence(seed).spawn`` 的子序列 —— 第 i 条轨迹的随机流与总
        轨迹数无关（这是"产物与轨迹数无关"的又一条保证）。
        """
        if n_traj == 1:
            return [np.random.default_rng(seed)]
        children = np.random.SeedSequence(seed).spawn(max(2, n_traj))
        return [np.random.default_rng(children[i]) for i in range(n_traj)]

    # -- 物理重构 / 布居 --------------------------------------------
    def _physical(self, psi, tv):
        psi_x = torch.fft.ifftn(psi, dim=(1, 2, 3))
        self.space.to_physical(psi_x)
        psi_x = psi_x.reshape(psi_x.shape[0], -1, self.space.K)
        return self.recon(psi_x, tv)

    def _pops(self, amp):
        """amp (B,P,ncols) → (B,n) 物理态布居（compact 时映射回全物理编号）。"""
        pops_cols = (amp.real**2 + amp.imag**2).sum(dim=1) * self.dv
        return self._full_populations(pops_cols)

    def _full_populations(self, pops_cols):
        if len(self.recon.physical_ids) == self.n:
            return pops_cols
        pops = torch.zeros((pops_cols.shape[0], self.n), dtype=pops_cols.dtype,
                           device=self.device)
        cols = torch.as_tensor(self.recon.physical_ids, dtype=torch.long,
                               device=self.device)
        pops[:, cols] = pops_cols
        return pops

    # -- 衰变（量子跳跃） -------------------------------------------
    def _dissipate(self, psi, dt, alive, lost_time, rngs, now):
        """一步的跳跃账目：整批一次重构，逐轨迹判定。

        与旧引擎唯一的账目差异：无跳跃分支按 ``1 - p`` 归一（``p`` 是本步的
        **相对**跳跃概率），不再把总范数补回 1 —— 否则吸收层拿走的份额会被
        悄悄还原（旧引擎的 bug 之一）。
        """
        from src.core.grid_fields import _recoil_direction
        amp = self._physical(psi, now)
        pops = self._pops(amp).to(torch.float64)
        lost = pops * (-torch.expm1(-1e-3 * dt * self.gamma_t.unsqueeze(0)))
        weights = lost[:, self.sources_t] * self.fractions_t
        total = weights.sum(dim=1)
        norm = pops.sum(dim=1)
        total_h = total.detach().cpu().numpy()
        norm_h = norm.detach().cpu().numpy()
        weights_h = weights.detach().cpu().numpy()
        pop_h = pops.detach().cpu().numpy()
        r = np.array([float(g.random()) for g in rngs])
        jumped = np.flatnonzero(alive & ((r * norm_h) < total_h))
        attenuation = torch.exp(-0.5e-3 * dt * self.gamma_t)
        remaining = (pops * attenuation.square()).sum(dim=1)
        scale = attenuation * torch.sqrt(norm / remaining.clamp_min(1e-300))[:, None]
        # The no-jump factor is diagonal in the bare states in either frame.
        # Keep the propagation tensor in its momentum gauge and leave the
        # pre-jump laboratory amplitude intact for channel projection.
        weights_before = self._norm_k(psi) if len(jumped) else None
        psi.mul_(scale[:, self.recon.slots_t].to(self.dtype)[:, None, None, None, :])
        self.n_jumps += int(len(jumped))
        if len(jumped):
            gx, gy, gz = self.space.coords_t
            for b in jumped:
                channel = int(rngs[b].choice(self.n_chan, p=weights_h[b] / total_h[b]))
                source, target = self.channels[channel][0], self.channels[channel][1]
                q, recoil = self.channels[channel][3], self.channels[channel][4]
                if target is None:
                    alive[b] = False
                    lost_time[b] = now
                    psi[b].zero_()
                    continue
                slot = int(np.searchsorted(self.recon.physical_ids, source))
                pop = float(pop_h[b][source])
                if pop <= 0.0:
                    raise RuntimeError(
                        'grid2: 跳跃选中的源态 %d 布居为零（%.3g），轨迹 %d。'
                        '这不该发生：请检查衰变通道与基组。' % (source, pop, b))
                projected = amp[b, :, slot] * torch.sqrt(weights_before[b] / pop)
                if recoil:
                    direction = _recoil_direction(q, rngs[b])
                    vector = recoil * direction
                    phase = (float(vector[0]) * gx[:, None, None]
                             + float(vector[1]) * gy[None, :, None]
                             + float(vector[2]) * gz[None, None, :])
                    projected = projected * torch.exp(1j * phase.reshape(-1))
                # The central photon block has zero recoil shift.
                psi[b].zero_()
                psi[b, ..., self.recon.center_cols[target]] = torch.fft.fftn(
                    projected.reshape(self.shape))
        return psi

    # -- 单步 --------------------------------------------------------
    def _diag_factors(self, dt_key):
        """无驱动段的两个对角因子，按 dt 缓存：``damp⊗internal`` 与 ``1-damp²``。

        纯代数：吸收层的 ``damp`` 在位置空间对角、内态相位 ``internal`` 在列空间
        对角，二者对易，所以乘积可以**预先算一次**，每步用一次整块乘法代替两次
        （少一整遍状态读写）。``1-damp²`` 同样只与 dt 有关，不必每步重算。
        ``damp⊗internal`` 是 (nx,ny,nz,K) 的整块，显存超预算时退回分两次乘，
        结果不变、只是少省一遍。
        """
        got = self._diag_cache.get(dt_key)
        if got is not None:
            return got
        damp = self.space.damp_flat(dt_key) if self.space.has_absorber() else None
        if damp is None:
            got = (None, None, None)
        else:
            one_minus = 1.0 - damp ** 2
            need = self.P * self.space.K * (8 if self.dtype == torch.complex64
                                           else 16)
            combined = None
            if need <= 256 * 1024 ** 2:
                combined = (damp.view(*self.shape, 1)
                            * self._internal_phase(dt_key).view(
                                1, 1, 1, self.space.K))
            got = (damp, one_minus, combined)
        self._diag_cache = {dt_key: got}
        return got

    def _internal_phase(self, dt_key):
        """exp(-i·c·dt·E_internal)，按 dt 缓存（内态对角与时间无关）。"""
        got = self._internal_cache.get(dt_key)
        if got is None:
            got = torch.exp(-1j * (CONV * float(dt_key)) * self.kernel.diag64).to(self.dtype)
            self._internal_cache = {dt_key: got}
        return got

    def _step_once(self, psi, dt, tv):
        """走一个完整分裂步；返回张量（可能原地改过 ``psi``）。

        吸收损失在这里按 ``Σ|ψ|²(1−e^{−2Wdt})·dv`` **直接算**（作用前），累加进
        ``self._lost_step``：这样 ``tracked`` 只含物理损失，FFT 往返的漂移留给
        ``norm_drift`` 去报，二者不混。
        """
        space, kernel = self.space, self.kernel
        _tm = None
        if self._timing:
            import time as _time
            _tm = _time.perf_counter
            acc = self._t_acc
            def _mark(k, t0):
                acc[k] = acc.get(k, 0.0) + (_time.perf_counter() - t0)
            _t0 = _tm()
        self._lost_step.zero_()
        envs = _floored(tuple(_envelope(wf, tv) for wf in self.waveforms),
                        self.ENV_FLOOR)
        driven = any(envs)
        key_dt = float(format(dt, '.14g'))
        space.apply_kick(psi, key_dt)
        if _tm is not None:
            _mark('kick', _t0); _t0 = _tm()
        if driven:
            damp = space.damp_flat(key_dt) if space.has_absorber() else None
            if kernel.uniform and damp is None:
                # 逐点同一矩阵 ⇒ 在动量空间直接作用（与旧引擎的 uniform 路一致）
                flat = psi.reshape(psi.shape[0], -1, space.K)
                flat = kernel.step_uniform(flat, envs, key_dt, damp,
                                           lost=self._lost_step)
                psi = flat.reshape(psi.shape[0], *self.shape, space.K)
            else:
                # Both the field profile and the absorbing potential live in position space.
                psi_x = torch.fft.ifftn(psi, dim=(1, 2, 3))
                flat = psi_x.reshape(psi.shape[0], -1, space.K)
                local_step = kernel.step_uniform if kernel.uniform else kernel.step_spatial
                flat = local_step(flat, envs, key_dt, damp, lost=self._lost_step)
                psi = torch.fft.fftn(flat.reshape(psi.shape[0], *self.shape,
                                                 space.K), dim=(1, 2, 3))
                del psi_x, flat
        else:
            if _tm is not None:
                _mark('driven_or_local', _t0); _t0 = _tm()
            internal = self._internal_phase(key_dt)
            if space.has_absorber():
                psi_x = torch.fft.ifftn(psi, dim=(1, 2, 3))
                damp, one_minus, combined = self._diag_factors(key_dt)
                self._lost_step += ((psi_x.real ** 2 + psi_x.imag ** 2)
                                    * one_minus.view(1, *self.shape, 1)
                                    ).sum(dim=(1, 2, 3, 4)) * space.dv
                if combined is not None:
                    psi_x.mul_(combined.view(1, *self.shape, space.K))
                else:
                    psi_x.mul_(damp.view(1, *self.shape, 1))
                    psi_x.mul_(internal.view(1, 1, 1, 1, space.K))
                psi = torch.fft.fftn(psi_x, dim=(1, 2, 3))
                del psi_x
                if _tm is not None:
                    _mark('fft_roundtrip+damp+lost', _t0); _t0 = _tm()
            else:
                psi.mul_(internal.view(1, 1, 1, 1, space.K))
        space.apply_kick(psi, key_dt)
        if _tm is not None:
            _mark('kick2', _t0)
        return psi

    def _anchor(self, psi, tracked):
        """把状态重标到 ``sqrt(tracked)``（只清数值漂移，物理不动）。

        采样前也调一次：否则报告出来的布居/RR 会带着"上一次重标以来"的漂移。
        """
        n_now = self._norm_k(psi)
        scale = torch.sqrt(tracked / torch.where(n_now > 0, n_now, 1.0))
        return psi * scale.to(self.space.real).view(-1, 1, 1, 1, 1)


    def _norm_k(self, psi):
        """‖ψ‖² = Σ|ψ_k|²·dv/N（Parseval：fftn 未归一化 ⇒ Σ|ψ_k|² = N·Σ|ψ_x|²）。"""
        d = (psi.real ** 2 + psi.imag ** 2).sum(dim=(1, 2, 3, 4))
        return d.to(torch.float64) * (self.dv / float(np.prod(self.shape)))

    def _weight_batch(self, local):
        """Use a common exponential scale for all filtered-probe weights."""
        logs = self.probe_logs[local]
        origin = max(self.weight_origin, float(logs.max()))
        if origin > self.weight_origin and local[0] > 0:
            ratio = np.exp(self.weight_origin - origin)
            for tensor in self.linear_sums:
                tensor.mul_(ratio)
            for tensor in self.quadratic_sums:
                tensor.mul_(ratio ** 2)
        self.weight_origin = origin
        return torch.as_tensor(np.exp(logs - origin), device=self.device)

    # -- 主循环 ------------------------------------------------------
    def run(self):
        start = time.perf_counter()
        self.setup()
        ext, t, n = self.ext, self.t, self.n
        n_traj = max(1, int(ext.get('n_traj') or 1))
        seed = int(ext.get('seed') or 0)
        rngs = self._make_rngs(n_traj, seed)
        # 热速度抽样：宿主单流，与旧引擎同 seed 抽到同一组速度（详见 _k_rows）
        thermal = float(ext.get('thermal_K') or 0.0)
        if not np.isfinite(thermal) or thermal < 0.0:
            raise ValueError('thermal_K 须为有限非负数')
        self.k_sampled = np.zeros((n_traj, 3))
        self._gibbs_seed_base = int(seed) * 1000
        if thermal:
            from scipy.constants import hbar, k as kb
            self.thermal_k = np.sqrt(self.g['mass_kg'] * kb * thermal) / hbar * 1e-6
            self._thermal_rows = np.random.default_rng(seed).normal(
                scale=self.thermal_k, size=(n_traj, 3))
            self.warn('[grid2] thermal_K 使用自由高斯包加热速度抽样，'
                      '未制备光镊热态')
        else:
            self.thermal_k = 0.0
            self._thermal_rows = None
        batch = max(1, int(ext.get('traj_batch') or min(n_traj, 16)))
        dt_max = self._dt_max()
        if not np.isfinite(dt_max) or dt_max <= 0.0:
            raise ValueError('dynamic.external.dt_ns 须为有限正数')
        intervals = _segments_no_samples(t, self.active_fields, dt_max)
        self.n_steps = sum(item[2] for item in intervals)
        self._dt_step = max((hi - lo) / steps for lo, hi, steps in intervals)
        n_samples = len(t)
        # 累积量全部留在 device（float64）：整条步循环只有末端一次 host 搬运
        dev = self.device
        f64 = torch.float64
        self.pops_sum = torch.zeros((n_samples, n), dtype=f64, device=dev)
        self.pops_sq = torch.zeros((n_samples, n), dtype=f64, device=dev)
        self.mean_sum = torch.zeros((n_samples, 4), dtype=f64, device=dev)
        self.k_by_traj = torch.zeros((n_traj, n_samples), dtype=f64, device=dev)
        loss_time = np.full(n_traj, np.inf)
        final_norm = np.zeros(n_traj)
        self.recapture_t = (torch.zeros(n_traj, dtype=f64, device=dev)
                            if self.recapture_mode is not None else None)
        recapture = self.recapture_t
        self.ps_k = (torch.zeros((n_traj, 3), dtype=f64, device=dev)
                     if self.recapture_mode == 'phase_space' else None)
        self.absorbed_t = torch.zeros(n_traj, dtype=f64, device=dev)
        if self.detector is not None:
            self.detected_sum = torch.zeros(n_samples, dtype=f64, device=dev)
            self.detected_sq = torch.zeros(n_samples, dtype=f64, device=dev)
        self.drift_t = torch.zeros(n_traj, dtype=f64, device=dev)
        self.measured_t = torch.zeros(n_traj, dtype=f64, device=dev)
        self.recapture_bounds = (np.zeros((n_traj, 2))
                                 if self.recapture_mode == 'projector' else None)
        self.recapture_scan = (np.zeros((n_traj, len(self.projector.orders)))
                               if self.recapture_mode == 'projector' else None)
        keep_final = bool(ext.get('keep_psi'))
        psi_all = [] if ext.get('keep_psi_all') else None
        psi_final = None
        self.n_jumps = 0
        self.probe_logs = np.zeros(n_traj)
        self.weight_origin = 0.
        self.batch_weights = None
        if self.gibbs is not None or self.mixture is not None:
            self.weight_origin = -np.inf
            self.unconverged_probes = 0
            self.max_probe_diff = 0.
            self.max_log_weight_diff = 0.
            self.pops_w2 = torch.zeros_like(self.pops_sum)
            self.linear_sums = [self.pops_sum, self.mean_sum]
            self.quadratic_sums = [self.pops_sq, self.pops_w2]
            if self.detector is not None:
                self.detected_w2 = torch.zeros_like(self.detected_sum)
                self.linear_sums.append(self.detected_sum)
                self.quadratic_sums.extend([self.detected_sq, self.detected_w2])

        for lo_traj in range(0, n_traj, batch):
            local = list(range(lo_traj, min(lo_traj + batch, n_traj)))
            B = len(local)
            rng_b = [rngs[i] for i in local]
            psi = torch.as_tensor(self.build_initial(local, rng_b),
                                  dtype=self.dtype, device=self.device)
            if self.gibbs is not None or self.mixture is not None:
                self.batch_weights = self._weight_batch(local)
            psi = self.space.from_physical(psi)
            psi = torch.fft.fftn(psi, dim=(1, 2, 3))
            alive = np.ones(B, bool)
            lost_at = np.full(B, np.inf)
            absorbed_b = torch.zeros(B, dtype=torch.float64, device=self.device)
            drift_b = torch.zeros(B, dtype=torch.float64, device=self.device)
            # 高斯混合分量在有限盒内可能有解析尾丢失：保留真实初范数，
            # 不让 norm_guard 把丢掉的尾巴重新标回 1。
            tracked_b = (self._norm_k(psi) if self.mixture is not None
                         else torch.ones(B, dtype=torch.float64, device=self.device))
            step_global = 0
            self._lost_step = torch.zeros(B, dtype=torch.float64,
                                          device=self.device)
            last_boundary = float(t[0])
            self._sample(0, psi, t[0], local, alive, recapture)
            next_sample = 1
            for lo, hi, count in intervals:
                step_dt = (hi - lo) / count
                for step in range(count):
                    self._check_cancel()
                    tv = lo + (step + 0.5) * step_dt
                    boundary = (hi if step + 1 == count
                                else lo + (step + 1) * step_dt)
                    # Interior observations start at the left boundary. The
                    # discrete jump operator acts at the right boundary.
                    while next_sample < n_samples and t[next_sample] < boundary:
                        t_s = float(t[next_sample])
                        sample_psi = self._step_once(
                            psi.clone(), t_s - last_boundary, 0.5 * (last_boundary + t_s))
                        if self.norm_guard:
                            weight = (tracked_b - self._lost_step).clamp_min(0)
                            sample_psi = self._anchor(sample_psi, weight)
                        self._sample(next_sample, sample_psi, t_s, local, alive, recapture)
                        del sample_psi
                        next_sample += 1
                    psi = self._step_once(psi, step_dt, tv)
                    if self.n_chan:
                        psi = self._dissipate(psi, step_dt, alive, lost_at, rng_b, boundary)
                    absorbed_b += self._lost_step
                    tracked_b = (tracked_b - self._lost_step).clamp_min(0)
                    if self.n_chan:
                        tracked_b *= torch.as_tensor(alive, device=dev)
                    if self.norm_track:
                        drift_b = torch.maximum(drift_b, (self._norm_k(psi) - tracked_b).abs())
                    if self.norm_guard and step_global % self.norm_every == 0:
                        psi = self._anchor(psi, tracked_b)
                    step_global += 1
                    if next_sample < n_samples and t[next_sample] == boundary:
                        final = next_sample == n_samples - 1
                        sample_psi = self._anchor(psi, tracked_b) if self.norm_guard else psi
                        snapshot = self._sample(next_sample, sample_psi, boundary, local,
                                                alive, recapture, final=final,
                                                keep_final=keep_final and local[-1] == n_traj - 1,
                                                psi_all=psi_all)
                        if snapshot is not None:
                            psi_final = snapshot
                        del sample_psi
                        next_sample += 1
                    last_boundary = boundary
                if self.progress is not None and len(self.progress) > 1:
                    self.progress[0] = min(
                        1.0, (lo_traj + (step + 1) / count) / n_traj)
            norms = self._norm_k(psi)
            idx = torch.as_tensor(np.asarray(local), dtype=torch.long,
                                  device=self.device)
            self.absorbed_t[idx] = absorbed_b
            self.drift_t[idx] = drift_b
            self.measured_t[idx] = norms.to(torch.float64)
            final_norm[local] = tracked_b.cpu().numpy()
            loss_time[local] = lost_at
            del psi
        return self._finish(t, n_traj, loss_time, final_norm, recapture,
                            psi_final, psi_all, start)

    def _sample(self, index, psi, tv, local, alive, recapture, final=False,
                keep_final=False, psi_all=None):
        """采样：**累积量全部留在 device**，只在末样本（结果组装）过一次 host。

        没有衰变时，整条步循环里没有任何 ``.cpu()``/``.item()`` —— 这与旧引擎
        "每步一次 host 归约"是主要的差别（见 ``--sync`` 的计数）。
        """
        phase_space = final and self.recapture_mode == 'phase_space'
        pops, moments, amp, detected, momenta = self._record(psi, tv, phase_space)
        dev = self.device
        w = torch.as_tensor(np.asarray(alive, np.float64), dtype=torch.float64,
                            device=dev)
        weights = w if self.batch_weights is None else w * self.batch_weights
        weighted_pops = pops * weights[:, None]
        self.pops_sum[index] += weighted_pops.sum(dim=0)
        self.pops_sq[index] += weighted_pops.square().sum(dim=0)
        self.mean_sum[index] += (moments * weights[:, None]).sum(dim=0)
        if self.batch_weights is not None:
            self.pops_w2[index] += (weighted_pops * weights[:, None]).sum(dim=0)
        cols = torch.as_tensor(np.asarray(local, np.int64), dtype=torch.long,
                               device=dev)
        self.k_by_traj[cols, index] = moments[:, 1] * w
        if detected is not None:
            # 与旧引擎同义：概率 = 区域/内态内的布居 / 该轨迹的范数
            norm = pops.sum(dim=1).clamp_min(1e-300)
            weighted = detected / norm * weights
            self.detected_sum[index] += weighted.sum()
            self.detected_sq[index] += weighted.square().sum()
            if self.batch_weights is not None:
                self.detected_w2[index] += (weighted * weights).sum()
        if recapture is not None and final:
            if self.recapture_mode == 'phase_space':
                values = self._phase_space_values(amp, momenta)
                self.recapture_t[cols] = values * w
                self.ps_k[cols] = momenta * w.unsqueeze(1)
            else:
                for b in range(len(local)):
                    if not alive[b]:
                        continue
                    recapture[local[b]] = self._recapture_value(
                        local[b], amp[b], float(pops[b].sum()))
        if final and (keep_final or psi_all is not None):
            selected = amp if psi_all is not None else amp[-1:]
            for row in selected.detach().cpu().numpy():
                out = np.zeros((self.n, *self.shape), complex)
                out[self.recon.physical_ids] = np.moveaxis(
                    row.reshape(*self.shape, len(self.recon.physical_ids)), -1, 0)
                if psi_all is not None:
                    psi_all.append(out)
            if keep_final:
                return out

    def _record(self, psi, tv, mean_vector):
        amp = self._physical(psi, tv)
        amp3 = amp.reshape(amp.shape[0], *self.shape, amp.shape[-1])
        # 布居必须映射回**全物理态编号**（compact 时列集合只含可达的几条）：
        # 直接用 observe 的 (B, len(physical_ids)) 会在累积时被广播成整行。
        observed = self.obs.observe(amp3, mean_vector=mean_vector)
        pops = self._full_populations(observed[0])
        moments = observed[1]
        momenta = observed[2] if mean_vector else None
        detected = None
        if self.detector is not None:
            view = amp3[:, self.det_region[0], self.det_region[1],
                        self.det_region[2], :]
            if self.det_columns != slice(None):
                view = view[..., torch.as_tensor(np.asarray(self.det_columns),
                                                 dtype=torch.long,
                                                 device=self.device)]
            detected = (view.real ** 2 + view.imag ** 2).sum(dim=(1, 2, 3, 4)) \
                * self.dv
        return pops, moments, amp, detected, momenta



    def _phase_space_values(self, amp, momenta):
        """整批一次的相空间读出（``E=½mv²+U(r)<0``），**判据全在 torch 上**。

        ``grid_phase_space.PhaseSpaceReadout`` 只提供**参数**（逐态阱深表、
        σ_v、温度），这里把阈值、掩码、求和都做成 device 张量；返回的 values
        也是 device 张量，host 只在 ``_finish`` 过。<1 次/批。
        """
        B, P, ncols = amp.shape
        amp3 = amp.reshape(B, *self.shape, ncols)
        cols_full = self.phase_space_columns
        if self.compact:
            cols = np.where(np.isin(self.recon.physical_ids, cols_full))[0]
            keep = np.isin(cols_full, self.recon.physical_ids)
        else:
            cols = cols_full
            keep = np.ones(len(cols_full), bool)
        density = torch.zeros((B, *self.shape, len(cols_full)),
                              dtype=self.space.real, device=self.device)
        if len(cols):
            src = amp3[..., torch.as_tensor(np.asarray(cols), dtype=torch.long,
                                            device=self.device)]
            dst = torch.as_tensor(np.flatnonzero(keep), dtype=torch.long,
                                  device=self.device)
            density[..., dst] = (src.real ** 2 + src.imag ** 2).to(density.dtype)
        energy = (momenta ** 2).sum(dim=1) * float(self.g['kinetic_coefficient'])
        mask = energy.view(B, 1, 1, 1, 1) < self.ps_depth_t.view(1, *self.shape, -1)
        values = (density * mask).sum(dim=(1, 2, 3, 4)) * self.dv
        return values

    def _recapture_value(self, traj, amp, norm):
        amp_np = amp.detach().cpu().numpy()
        ids = self.recon.physical_ids if self.compact else np.arange(self.n)
        if self.recapture_mode == 'projector':
            probability, bounds, scan = self.projector.estimate(amp_np, ids, norm)
            self.recapture_bounds[traj] = bounds
            self.recapture_scan[traj] = scan
            return float(probability)
        if self.recapture_mode == 'basis':
            coefficients = self.recapture_basis.overlaps(amp_np, ids)
            return float(np.sum(np.abs(coefficients)**2) / norm)
        rows = self.recapture_rows
        if amp_np.shape[-1] != self.n:
            rows = rows[..., ids]
        coefficients = (rows.reshape(len(rows), amp_np.size) @ amp_np.ravel()) * self.dv
        return float(np.sum(np.abs(coefficients)**2) / norm)

    # -- 收尾 --------------------------------------------------------
    def _finish(self, t, n_traj, loss_time, final_norm, recapture, psi_final,
                psi_all, start):
        # **唯一一次** device→host（结果组装）：累积量在这里一次性取回
        raw_weights = np.exp(self.probe_logs - self.weight_origin)
        weight_sum = raw_weights.sum()
        weights = raw_weights / weight_sum

        def sampling_error(average, squares, first_w2):
            # Variance of the self-normalized estimator, sum w_i² (x_i - mean)².
            first = (first_w2.cpu().numpy() if first_w2 is not None
                     else average * weight_sum)
            residual = (squares.cpu().numpy() - 2 * average * first
                        + average**2 * np.dot(raw_weights, raw_weights))
            return np.sqrt(np.maximum(residual, 0.)) / weight_sum

        pops = (self.pops_sum / weight_sum).cpu().numpy()
        mean = (self.mean_sum / weight_sum).cpu().numpy()
        k_by_traj = self.k_by_traj.cpu().numpy()
        recapture = None if recapture is None else recapture.cpu().numpy()
        ps_k = None if self.ps_k is None else self.ps_k.cpu().numpy()
        pops_err = sampling_error(pops, self.pops_sq, getattr(self, 'pops_w2', None))
        loss = np.array([weights[loss_time <= tv].sum() for tv in t])
        absorbed_t = self.absorbed_t.cpu().numpy()
        drift_t = self.drift_t.cpu().numpy()
        measured_last = self.measured_t.cpu().numpy()
        # 与旧引擎同口径：N 条轨迹的**总和**（evolve_grid 的 absorbed_fraction 是
        # absorbed_norm[0] 对全部样本/轨迹累加的结果），不是平均值。
        absorbed_fraction = float(np.dot(weights, absorbed_t) * n_traj)
        drift_max = float(drift_t.max()) if drift_t.size else 0.0
        result = dict(
            t=t, pops=pops, states=self.states, method='grid2',
            backend='grid2-torch-batched',
            loss=loss,
            # 波函数只在显式要求时返回：它是 (dim, nx, ny, nz) 的整块数组，
            # 48^3/dim=32 就是 54 MB，随结果搬回客户端会主导整个运行时长
            # （实测引擎本身 1.6 s、搬运 117 s）。旧引擎同样只在 keep_psi 时给。
            psi_phys=psi_final if self.ext.get('keep_psi') else None,
            psi_all=psi_all,
            pops_err=pops_err, warnings=self.warnings,
            observables=dict(
                z_mean_um=mean[:, 0], k_mean_per_um=mean[:, 1],
                k_var_per_um2=mean[:, 2], k2_mean_per_um2=mean[:, 3],
                k_ens_mean_per_um=mean[:, 1],
                k_ens_var_per_um2=weights @ (k_by_traj - mean[:, 1])**2,
                internal_norm=pops.sum(axis=1)),
            survival_probability=float(weights @ final_norm),
            absorbed_fraction=absorbed_fraction,
            error_report=dict(
                dim=self.dim, n_xyz=list(self.shape), n_blocks=self.P,
                Ms=self.geo['Ms'], n_waves=len(self.waveforms),
                dt_ns=self._dt_step,
                n_steps=self.n_steps, n_traj=n_traj, n_jumps=self.n_jumps,
                mass_kg=self.space.mass_kg,
                gpu=self.device.startswith('cuda'),
                momentum_gauge=True,
                npts_independent=True,
                absorber='imaginary_diagonal',
                norm_guard=bool(self.norm_guard),
                norm_guard_every=int(self.norm_every),
                norm_drift_max=drift_max,
                norm_drift_by_traj=[float(v) for v in drift_t],
                final_norm_measured=[float(v) for v in measured_last],
                traj_batch=int(self.ext.get('traj_batch') or min(n_traj, 16)),
                grid2=self.space.report(),
                **(dict(bound_readout=self.readout_reports)
                   if self.readout_reports else {})))
        if self.detector is not None:
            detection = (self.detected_sum / weight_sum).cpu().numpy()
            error = sampling_error(detection, self.detected_sq, getattr(self, 'detected_w2', None))
            result['detector'] = dict(
                probability=detection,
                stderr=(error * np.sqrt(n_traj / (n_traj - 1)) if n_traj > 1 else None))
        if recapture is not None:
            rr = float(weights @ recapture)
            result.update(
                recapture_probability=rr,
                recapture_stderr=(float(np.linalg.norm(weights * (recapture - rr))
                                        * np.sqrt(n_traj / (n_traj - 1)))
                                  if n_traj > 1 else None),
                recapture_energies_mhz=self.recapture_energies,
                recapture_time_ns=float(t[-1]))
            if self.projector is not None:
                result['recapture_projection'] = self.projector.report(
                    rr, (weights @ self.recapture_bounds)[None, :],
                    (weights @ self.recapture_scan)[None, :])
            if self.phase_space is not None:
                from scipy.constants import hbar as HBAR
                result.update(
                    recapture_energies_mhz=None,
                    recapture_phase_space=dict(
                        depth_mhz=[float(v) for v in
                                   np.atleast_1d(self.phase_space.depth_mhz)],
                        temperature_K=float(self.phase_space.temperature_K),
                        sigma_v_m_per_s=float(self.phase_space.sigma_v),
                        momentum_statistic='squared_trajectory_mean',
                        method='phase_space'))
                mean_k = weights @ ps_k
                result['recapture_mean_k_per_um'] = mean_k.tolist()
                result['recapture_sigma_v_um_per_ns'] = [
                    float(v) for v in (np.sqrt(weights @ (ps_k - mean_k)**2)
                                       * (HBAR / self.space.mass_kg) * 1e3)]
        if self.gibbs is not None:
            result['preparation_trajectory_weights'] = weights
            result['error_report']['effective_trajectories'] = float(1. / np.dot(weights, weights))
            result['error_report']['gibbs_convergence'] = dict(
                unconverged_probes=self.unconverged_probes, max_wavefunction_diff=self.max_probe_diff,
                max_log_weight_diff=self.max_log_weight_diff)
            if self.unconverged_probes:
                self.warn('[grid2] %d/%d 条 Gibbs 初态探针达到阶数上限，尚未满足 Lanczos 精度要求'
                          % (self.unconverged_probes, n_traj))
        if self.mixture is not None:
            result['preparation_trajectory_weights'] = weights
            result['error_report']['effective_trajectories'] = float(
                1.0 / np.dot(weights, weights))
            result['error_report']['gaussian_mixture'] = dict(
                n_comp=int(len(self.mixture['table']['rows'])),
                n_traj=int(len(self.mixture['rows'])),
                table_file=str(self.mixture['spec'].get('table_file')),
                mirror_kz=bool(self.mixture['spec'].get('mirror_kz', False)),
                moments=self.mixture['moments'])
        if self.prep_energies is not None:
            result.update(preparation_energies_mhz=self.prep_energies,
                          preparation_probabilities=self.prep_probability)
        self.log('[grid2] 3D %dx%dx%d P=%d dim=%d 列=%d dt<=%.4g ns 轨迹=%d 跳跃=%d '
                 '批次=%d %.3fs'
                 % (*self.shape, self.P, self.dim, self.space.K,
                    self._dt_step,
                    n_traj, self.n_jumps,
                    int(self.ext.get('traj_batch') or min(n_traj, 16)),
                    time.perf_counter() - start))
        if self._timing and self._t_acc:
            _tot = sum(self._t_acc.values()) or 1.0
            _parts = ['%s=%.3fs(%.0f%%)' % (k, v, 100.0 * v / _tot)
                      for k, v in sorted(self._t_acc.items(), key=lambda kv: -kv[1])]
            print('[grid2-timing] 步循环 %.3f s | 全run %.1f s | %s' % (_tot,
                                                              time.perf_counter() - start, '  '.join(_parts),
                                                      ), flush=True)
        return result


def evolve_grid2(states, fields, psi0, t_grid, *, external=None, decays=None,
                 progress_arr=None, log=None, cancel=None, **kw):
    """单体三维外态（torch 批处理）。签名与 ``evolve_grid`` 对齐。"""
    t = np.asarray(t_grid, float)
    if (t.ndim != 1 or len(t) < 2 or not np.all(np.isfinite(t))
            or t[0] != 0.0 or np.any(np.diff(t) <= 0.0)):
        raise ValueError('grid2 时间点须从 0 开始、有限且严格递增（至少两点）')
    if kw:
        raise TypeError('evolve_grid2 不认识这些关键字参数：%s' % sorted(kw))
    run = _Grid2Run(states, fields, psi0, t, external, decays, log, cancel,
                    progress_arr)
    return run.run()
