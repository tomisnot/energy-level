"""EL entry point for the single-atom, three-dimensional MPS engine."""
from itertools import zip_longest
import time

import numpy as np
import torch

from src.core.evolve_util import as_vector
from src.core.field_build import env_feature_ns, env_span
from src.core.grid_fields import DecayOperators, active_fields
from src.core.grid_geometry import DEFAULT_SPATIAL_DT_NS, _time_segments
from src.core.progress import set_progress

from . import prepare, tn
from .config import integer, validate_external
from .jumps_mps import Jumps
from .readout import build_recapture
from .tte import Support, TTEngine


def _propagation_intervals(t, model, dt, gamma_mhz):
    """Choose one step for each interval between waveform edges."""
    jump_limit = 100. / gamma_mhz if gamma_mhz > 0. else np.inf
    features = {id(field): env_feature_ns(field.get('waveform')) for field in model.fields}
    can_merge = gamma_mhz == 0. and model.local_commutes_with_kinetic

    def limit(lo, hi):
        active = active_fields(model.fields, lo, hi)
        if active and can_merge:
            interior = np.nextafter(lo, hi), np.nextafter(hi, lo)
            spans = [env_span(field.get('waveform'), *interior, fallback=False) for field in active]
            if all(span is not None and span[0] == span[1] for span in spans):
                return hi - lo
        cap = dt if dt is not None else (
            DEFAULT_SPATIAL_DT_NS if active or model.absorber is not None else hi - lo)
        for field in active:
            feature = features[id(field)]
            if feature is not None and feature > 0.:
                cap = min(cap, feature)
        return min(cap, jump_limit)

    return _time_segments(t, model.fields, limit, include_samples=False)


def _steps_at(sample, start, step):
    """Last completed lattice step, using the same float boundaries as propagation."""
    index = int((sample - start) / step)
    if start + index * step > sample:
        return index - 1
    return index + int(start + (index + 1) * step <= sample)


def _dark_suffix(model, start, end, count):
    """First lattice boundary with an identically zero field through the end."""
    dt = (end - start) / count
    if not active_fields(model.fields, start, end):
        return 0
    if active_fields(model.fields, start + (count - 1) * dt, end):
        return count
    lo, hi = 0, count
    while lo < hi:
        probe = (lo + hi) // 2
        if active_fields(model.fields, start + probe * dt, end):
            lo = probe + 1
        else:
            hi = probe
    return lo


def _resident_batches(model, batch_size, batches, *, readout_workspace=0):
    """Bound simultaneous fused states, retaining traj_batch as the kernel size."""
    axis = model.paired_axis
    if axis is None or batches == 1:
        return 1
    joint = model.shape[axis]
    elements = batch_size * (sum(model.shape) - joint + joint * len(model.columns.ids))
    state_bytes = elements * model.diag.element_size() * 2
    if model.device.type == 'cuda':
        free, _ = torch.cuda.mem_get_info(model.device)
        free += torch.cuda.memory_reserved(model.device) - torch.cuda.memory_allocated(model.device)
    else:
        free = 512 * 1024**2
    # Keep room for the current step's copies, eigensolver and readout
    # temporaries. Large connected blocks take precedence over residency.
    block_bytes = max(model.uniform_workspace_bytes, readout_workspace)
    budget = min(free // 2, free - block_bytes - 6 * state_bytes)
    return max(1, min(batches, budget // state_bytes))


class _Observations:
    """Ensemble sums of absolute trajectory contributions."""

    def __init__(self, model, samples, capture, frame_compress):
        self.model = model
        self.capture = capture
        self.frame_compress = frame_compress
        self.pops = model.diag.new_zeros((samples, model.columns.n))
        self.survival = model.diag.new_zeros(samples)
        self.radiative = model.diag.new_zeros(samples)
        self.recapture_bounds = None
        if capture is not None:
            count = 1 if capture.final_only else samples
            self.recapture = model.diag.new_zeros(count)
            self.recapture_squared = model.diag.new_zeros(count)
            self.recapture_omitted = model.diag.new_zeros(count)
            if getattr(capture, 'reports_bounds', False):
                self.recapture_bounds = model.diag.new_zeros((count, 2))

    def _capture_at(self, index):
        return self.capture is not None and (not self.capture.final_only or index == len(self.pops) - 1)

    def weights_only(self, index, layout):
        return layout.distinct_levels and not self._capture_at(index)

    def record(self, index, time_ns, cores, survival, radiative, recoil=None, layout=None, *, weights=None):
        layout = layout or self.model.columns
        capture = self._capture_at(index)
        if layout.distinct_levels and not capture:
            pop = layout.level_weights(tn.marginal(cores, 3) if weights is None else weights)
        else:
            lab = layout.laboratory(cores, time_ns, self.frame_compress, recoil=recoil)
            pop = tn.marginal(lab, 3)
        pop = pop.clamp_min(0.)
        norm = pop.sum(1)
        weight = survival / torch.where(norm > 0., norm, 1.)
        self.pops[index] += (pop * weight[:, None]).sum(0)
        self.survival[index] += survival.sum()
        self.radiative[index] += radiative.sum()
        if capture:
            values, omitted = self.capture.estimate(
                lab, pop, norm, survival > 0., momentum_offset=self.model.momentum_offset(time_ns))
            values = values * weight
            row = 0 if self.capture.final_only else index
            self.recapture[row] += values.sum()
            self.recapture_squared[row] += values.square().sum()
            if self.recapture_bounds is not None:
                self.recapture_bounds[row] += (self.capture.last_bounds * weight[:, None]).sum(0)
            if omitted is not None:
                self.recapture_omitted[row] += (omitted * weight).sum()

    def result(self, t, trajectories):
        pops = (self.pops / trajectories).cpu().numpy()
        survival = (self.survival / trajectories).cpu().numpy()
        result = dict(t=t, pops=pops, loss=1. - survival,
                      radiative_loss=(self.radiative / trajectories).cpu().numpy(),
                      survival_probability=float(survival[-1]),
                      observables=dict(internal_norm=pops.sum(1)))
        if self.capture is not None:
            rr = (self.recapture / trajectories).cpu().numpy()
            variance = (self.recapture_squared / trajectories).cpu().numpy() - rr**2
            error = np.sqrt(np.maximum(variance, 0.) / max(trajectories - 1, 1))
            result.update(recapture_probability=float(rr[-1]), recapture_stderr=float(error[-1]),
                          recapture_time_ns=float(t[-1]), recapture_energies_mhz=self.capture.energies,
                          recapture_report=self.capture.report)
            if self.recapture_bounds is not None:
                lo, hi = (self.recapture_bounds[-1] / trajectories).cpu().tolist()
                radius = (hi - lo) / 2.
                result['recapture_projection'] = dict(lower=lo, upper=hi, absolute_error=radius,
                                                       tolerance=self.capture.tolerance,
                                                       tolerance_met=radius <= self.capture.tolerance)
            if not self.capture.final_only:
                omitted = (self.recapture_omitted / trajectories).cpu().numpy()
                result['recapture_omitted_population'] = float(omitted[-1])
                result['recapture_series'] = dict(probability=rr, stderr=error,
                                                   omitted_population=omitted)
        return result


@torch.no_grad()
def evolve_tn(states, fields, psi0, t_grid, *, external=None, decays=None,
              n_xyz=None, dt_ns=None, per_freq_M=None, r_crit=0.,
              chi_max=None, truncerr=1e-10, progress_arr=None, log=None, cancel=None):
    """Evolve four MPS cores with the same schedule and operators on either device."""
    started = time.perf_counter()
    t = np.asarray(t_grid, float)
    if (t.ndim != 1 or len(t) < 2 or t[0] != 0. or not np.all(np.isfinite(t))
            or np.any(np.diff(t) <= 0.)):
        raise ValueError('tn 时间点须从 0 开始、有限且严格递增（至少两点）')
    states, fields = list(states), list(fields or [])
    if not states:
        raise ValueError('tn 需要至少一个能级')
    ext = {} if external is None else external
    validate_external(ext, compiled=True)
    prep_spec, capture_spec = ext.get('prepare'), ext.get('recapture')
    check_cuda = torch.cuda.is_available()
    use_gpu = ext.get('gpu')
    if use_gpu and not check_cuda:
        raise RuntimeError('tn 请求 GPU，但 Torch 无法使用 CUDA')
    device = torch.device('cuda' if (check_cuda if use_gpu is None else use_gpu) else 'cpu')
    if chi_max is not None:
        chi_max = integer(chi_max, 'TN CHI_MAX', minimum=1)
    tolerance = float(truncerr)
    if not 0. <= tolerance < 1.:
        raise ValueError('tn TRUNCERR 须在 [0,1)')
    dt = None if dt_ns is None else float(dt_ns)
    if dt is not None and (not np.isfinite(dt) or dt <= 0.):
        raise ValueError('TN DT_NS 须为有限正数')

    def check_cancel():
        flagged = cancel is not None and (cancel.is_set() if hasattr(cancel, 'is_set') else cancel())
        if flagged or (progress_arr is not None and len(progress_arr) > 1 and progress_arr[1]):
            raise RuntimeError('tn 演化已取消')

    check_cancel()
    initial = as_vector(states, psi0)
    initial_norm = float(np.linalg.norm(initial))
    if not np.isfinite(initial_norm) or initial_norm <= 0.:
        raise ValueError('tn 初态须具有有限正范数')
    initial = initial / initial_norm
    bbr = float(ext.get('bbr_temperature_K') or 0.)
    if not np.isfinite(bbr) or bbr < 0.:
        raise ValueError('tn bbr_temperature_K 须有限且非负')
    radiation = DecayOperators(decays or [], states, bbr)

    grid, temperature, derived = prepare.grid_and_temperature(ext, n_xyz)
    source = prepare.resolve(ext, prep_spec, grid, temperature)
    trajectories = len(source)
    batch_size = min(trajectories, ext.get('traj_batch', 16))
    compression = tn.Compression(chi_max, tolerance, device)
    frame_compress = tn.Compression(chi_max, tolerance, device)
    model = TTEngine(states, fields, float(t[-1]), grid, ext, initial, radiation,
                     device, compression, per_freq_M=per_freq_M, r_crit=r_crit)
    jumps = Jumps(model, radiation, frame_compress) if radiation.channels else None
    capture = (None if capture_spec is None
               else build_recapture(states, fields, model, capture_spec, temperature,
                                    float(t[-1]), initial, check_cancel))
    internal = model.columns.initial(initial)
    gamma_max = jumps.sampler.max_rate if jumps is not None else 0.
    intervals = _propagation_intervals(t, model, dt, gamma_max)
    # A clock can skip probability tests even when the no-jump state needs
    # every lattice step. Long free flights require diagonal attenuation.
    paired = model.paired_axis is not None
    can_pack = paired and not radiation.coupled and ext.get('subspace', 'exact') == 'exact'
    can_fly = not radiation.coupled and model.absorber is None
    fuse_kicks = not radiation.coupled and (paired or model.columns.common_recoil)
    dark_starts = [_dark_suffix(model, lo, hi, n) if can_pack or can_fly or jumps is not None else n
                   for lo, hi, n, _ in intervals]
    step_count = sum(n for _, _, n, _ in intervals)
    actual_dt = max((hi - lo) / n for lo, hi, n, _ in intervals)
    batches = (trajectories + batch_size - 1) // batch_size
    total_steps = step_count * batches
    observations = _Observations(model, len(t), capture, frame_compress)

    warnings = []
    if dt is not None and gamma_max * dt * 1e-3 > 0.1:
        warnings.append('tn 统一步长按辐射速率限制到 Γ·dt ≤ 0.1')
    if radiation.coupled and ext.get('subspace', 'exact') == 'exact':
        warnings.append('tn 辐射无跳跃算符耦合内态，使用完整光子列')
    if any(residual > source.report['tol'] for residual in source.report.get('axis_l1', ())):
        warnings.append('tn 热制备的高斯混合拟合达到分量上限，部分轴未达到 prepare.tol')
    seed = int(ext.get('seed') or 0)
    absorbed = model.diag.new_zeros(())
    max_norm_error = model.diag.new_zeros(())
    n_jumps = completed = skipped = radiative_skipped = dark_proposals = fused_kicks = 0
    min_dark_columns = None

    def propagate_batch(first):
        nonlocal absorbed, max_norm_error, n_jumps, completed, skipped, radiative_skipped
        nonlocal dark_proposals, fused_kicks, min_dark_columns
        last = min(first + batch_size, trajectories)
        cores = tn.pair(source.cores(slice(first, last), model.coordinates, internal), model.paired_axis)
        support = Support(internal) if paired and not radiation.coupled else None
        survival = model.diag.new_ones(last - first)
        radiative = torch.zeros_like(survival)
        rngs = [np.random.default_rng(seed * 100000 + i) for i in range(first, last)]
        no_proposals = np.empty(0, dtype=int), np.empty(0)
        observations.record(0, float(t[0]), cores, survival, radiative)
        next_sample = 1
        left = float(t[0])
        for (lo, hi, count, _), dark in zip(intervals, dark_starts):
            step = float((hi - lo) / count)
            recoil = None
            flight = False
            pending_kinetic = 0.
            waiting = None
            next_proposal = count + 1
            slots, layout = None, model.columns
            step_support = support
            k = 0
            while k < count:
                check_cancel()
                if k == dark:
                    if can_pack and count - k > 1:
                        targets = jumps.targets if jumps is not None else []
                        slots, packed = model.squeeze(cores, targets)
                        if slots is not None:
                            cores = [*cores[:3], cores[3].index_select(2, slots)]
                            layout = packed
                            step_support = None
                    width = cores[3].size(2)
                    min_dark_columns = width if min_dark_columns is None else min(min_dark_columns, width)
                    if can_fly:
                        recoil = None if paired else layout.free_recoil(cores)
                        flight = paired or recoil is not None
                    if flight:
                        populations = tn.marginal(cores, 3)
                        if jumps is not None:
                            waiting, thresholds = jumps.waiting_steps(
                                populations, step, count - k, rngs, layout=layout)
                    elif jumps is not None and count - k > 1:
                        waiting, thresholds = jumps.proposal_steps(cores, step, count - k, rngs, layout)
                    if waiting is not None:
                        waiting += k
                        next_proposal = int(waiting.min())
                    # Compact every resident batch before advancing any of
                    # them through the long dark suffix.
                    yield
                stop = min(count, next_proposal) if flight else k + 1
                end = float(hi if stop == count else lo + stop * step)
                span = stop - k
                scheduled = None if waiting is None else no_proposals
                if stop == next_proposal:
                    due = np.flatnonzero(waiting == stop)
                    scheduled = due, thresholds[due]
                    dark_proposals += len(due)
                else:
                    due = None
                while next_sample < len(t) and t[next_sample] < end:
                    sample = float(t[next_sample])
                    weight = survival
                    sample_populations = None
                    if not flight:
                        snapshot, fraction, _ = model.step(cores, sample - left, (left + sample) / 2.,
                                                           slots=slots, pending_kinetic=pending_kinetic)
                        if fraction is not None:
                            weight = survival * fraction
                    else:
                        check_cancel()
                        # Interior outputs inherit attenuation only through the
                        # preceding lattice boundary, as in the ordinary loop.
                        through = min(_steps_at(sample, lo, step), stop - 1) - k
                        if observations.weights_only(next_sample, layout):
                            snapshot = None
                            sample_populations = (populations if jumps is None else
                                                  jumps.decay_weights(through * step, populations, layout))
                        else:
                            snapshot = model.free_step(cores, sample - left, recoil, slots,
                                                       midpoint=(left + sample) / 2.)
                            if jumps is not None:
                                snapshot = jumps.free_decay(snapshot, through * step, populations, layout)
                    observations.record(next_sample, sample, snapshot, weight, radiative, recoil, layout,
                                        weights=sample_populations)
                    # A resident batch keeps its loop locals across yields.
                    del snapshot
                    next_sample += 1
                lost = None
                if not flight:
                    midpoint = float(lo + (k + 0.5) * step)
                    # Diagonal no-jump attenuation commutes with a deferred
                    # kinetic phase. A proposal or boundary readout needs the
                    # fully propagated endpoint.
                    defer_kinetic = (fuse_kicks and (jumps is None or scheduled is no_proposals)
                                     and stop < (dark if k < dark else count)
                                     and (next_sample == len(t) or t[next_sample] != end))
                    cores, retained, populations = model.step(
                        cores, step, midpoint, step_support, slots=slots,
                        pending_kinetic=pending_kinetic, defer_kinetic=defer_kinetic)
                    fused_kicks += bool(pending_kinetic)
                    pending_kinetic = step / 2. if defer_kinetic else 0.
                    if retained is not None:
                        absorbed += (survival * (1. - retained)).sum()
                        survival = survival * retained
                    if populations is None:
                        columns = step_support.sparse_indices(cores[3]) if step_support is not None else None
                        populations = tn.marginal(cores, 3, columns)
                    norm = populations.sum(1).clamp_min(0.)
                    expected = 1. if retained is None else retained
                    drift = torch.where(survival > 0., (norm - expected).abs(), 0.)
                    max_norm_error = torch.maximum(max_norm_error, drift.max())
                    if jumps is None:
                        cores = tn.normalize(cores, norm)
                    else:
                        cores, lost, events = jumps.step(
                            cores, step, end, survival > 0., rngs, populations,
                            scheduled=scheduled, layout=layout, support=step_support)
                        n_jumps += events
                else:
                    cores = model.free_step(cores, span * step, recoil, slots,
                                            midpoint=(left + end) / 2.)
                    skipped += span - 1
                    if jumps is not None:
                        radiative_skipped += span - 1
                        cores = jumps.free_decay(cores, (span - (due is not None)) * step, populations, layout)
                        if due is not None:
                            cores, lost, events = jumps.step(
                                cores, step, end, survival > 0., rngs, tn.marginal(cores, 3),
                                scheduled=scheduled, recoil=recoil, layout=layout, support=step_support)
                            n_jumps += events
                if due is not None and stop < count:
                    rows = torch.as_tensor(due, device=device)
                    event_rngs = [rngs[row] for row in due]
                    if flight:
                        populations = tn.marginal(cores, 3)
                        offsets, thresholds[due] = jumps.waiting_steps(
                            populations.index_select(0, rows), step, count - stop, event_rngs, layout=layout)
                    else:
                        offsets, thresholds[due] = jumps.proposal_steps(
                            tn.take_rows(cores, rows), step, count - stop, event_rngs, layout)
                    waiting[due] = stop + offsets
                    next_proposal = int(waiting.min())
                if lost is not None:
                    radiative += survival * lost
                    survival = torch.where(lost, 0., survival)
                completed += span
                set_progress(progress_arr, 1, completed / total_steps)
                if next_sample < len(t) and t[next_sample] == end:
                    observations.record(next_sample, end, cores, survival, radiative, recoil, layout)
                    next_sample += 1
                left = end
                k = stop
                # All batches meet at the same driven steps and waveform
                # boundaries. A dark suffix can have independent event times.
                if k < dark or k == count:
                    yield
            if slots is not None and hi < t[-1]:
                shape = cores[3].shape
                right = cores[3].new_zeros((*shape[:2], len(internal), shape[-1]))
                cores = [*cores[:3], right.index_copy_(2, slots, cores[3])]
                if support is not None:
                    support.extend(slots.cpu().numpy())

    resident = _resident_batches(model, batch_size, batches,
                                 readout_workspace=getattr(capture, 'workspace_bytes', 0))
    group_size = resident * batch_size
    for first in range(0, trajectories, group_size):
        group = range(first, min(first + group_size, trajectories), batch_size)
        for _ in zip_longest(*(propagate_batch(index) for index in group)):
            pass

    reports = [source.report]
    if capture is not None:
        reports.append(capture.report)
        reports.extend(capture.mode_reports)
    limited = int(compression.limited + frame_compress.limited)
    compression_error = float(compression.max_error)
    frame_error = float(frame_compress.max_error)
    peak_error = max(compression_error, frame_error, model.kick_residual, model.profile_step_error)
    tolerance_met = peak_error <= tolerance
    if not tolerance_met:
        reason = '（CHI_MAX 资源上限）' if limited else ''
        warnings.append('tn 单次相对范数误差 %.3g 超过 TRUNCERR %.3g%s'
                        % (peak_error, tolerance, reason))
    report = dict(
        dim=len(model.columns.ids), K_full=int(model.geo['dim']),
        K_reduced=len(model.columns.ids), n_blocks=int(model.geo['P']),
        max_uniform_block=model.max_uniform_block, uniform_eigensolves=model.uniform_eigensolves,
        uniform_spectral_reuses=model.uniform_spectral_reuses, min_dark_columns=min_dark_columns,
        axial_fused=paired, paired_axis='xyz'[model.paired_axis] if paired else None,
        weak_uniform_steps=model.weak_uniform_steps,
        Ms=list(model.geo['Ms']), n_states_used=int(model.columns.levels.unique().numel()),
        n_xyz=list(model.shape), n_waves=len(model.fields), n_steps=step_count,
        dt_ns=actual_dt, dt_limit_ns=dt, dt_out_ns=float(np.diff(t).max()), n_traj=trajectories,
        traj_batch=batch_size, resident_batches=resident, n_jumps=n_jumps, gpu=device.type == 'cuda',
        n_radiative_lab_rows=0 if jumps is None else jumps.reconstructed_rows,
        n_dark_steps_skipped=skipped, n_propagation_steps=completed - skipped,
        n_radiative_steps_skipped=radiative_skipped, n_dark_jump_proposals=dark_proposals,
        n_fused_kinetic_kicks=fused_kicks,
        gpu_choice='auto' if use_gpu is None else 'explicit',
        subspace='off' if radiation.coupled else ext.get('subspace', 'exact'), momentum_gauge=True,
        gravity_m_s2=model.gravity_m_s2.tolist(),
        absorber='imaginary_diagonal' if model.absorber is not None else None,
        norm_drift_max=float(max_norm_error), max_discarded_weight=float(compression.max_discarded),
        max_frame_discarded_weight=float(frame_compress.max_discarded),
        max_kick_discarded_weight=model.kick_discarded, max_kick_abs_error=model.kick_residual,
        two_site_kicks=model.two_site_kicks,
        max_profile_discarded_weight=float(model.profile_discarded),
        max_profile_abs_error=float(model.profile_residual),
        max_profile_step_error=model.profile_step_error, max_profile_rank=model.max_profile_rank,
        profile_bank_actions=model.profile_bank_actions,
        max_compression_error=compression_error, max_frame_compression_error=frame_error,
        truncerr_met=tolerance_met, chi_cap_limited_cuts=limited,
        chi_max=chi_max, chi_actual_max=max(compression.max_rank, frame_compress.max_rank),
        truncerr=tolerance,
        use_ac=bool(model.ac_r_crit), ac_r_crit=model.ac_r_crit, ac=model.ac_report,
        spatial_step='magnus1' if model.used_spatial_step else None,
        npts_independent=True,
        prepare_kind=source.report['kind'], prepare_cert=source.report, derived=derived,
        readout=None if capture is None else capture.criterion,
        readout_field=None if capture is None else capture.report['field'],
        bound_readout=reports, loss_tracked=True,
        radiative_loss_probability=float(observations.radiative[-1] / trajectories))
    report['reduce_ratio'] = report['K_reduced'] / report['K_full']
    result = observations.result(t, trajectories)
    projection = result.get('recapture_projection')
    if projection is not None and not projection['tolerance_met']:
        warnings.append('tn 直接束缚投影的概率区间 [%.6g, %.6g] 超出误差预算 %.3g'
                        % (projection['lower'], projection['upper'], projection['tolerance']))
    report['elapsed_s'] = time.perf_counter() - started
    result.update(states=states, method='tn', backend='tn-mps-' + ('gpu' if device.type == 'cuda' else 'cpu'),
                  warnings=warnings, error_report=report, absorbed_fraction=float(absorbed / trajectories),
                  psi_phys=None, psi_all=None, pops_err=None)
    if log is not None:
        log('[tn] K=%d 轨迹=%d 跳跃=%d %.3fs' %
            (report['dim'], trajectories, n_jumps, report['elapsed_s']))
    return result
