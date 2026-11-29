"""EL entry point for the single-atom, three-dimensional MPS engine."""
import time

import numpy as np
import torch

from src.core.evolve_util import as_vector
from src.core.grid_fields import _decay_channels
from src.core.grid_geometry import _time_segments
from src.core.progress import set_progress

from . import prepare, tn
from .jumps_mps import Jumps
from .readout import Recapture
from .tte import TTEngine


def _check_options(ext):
    unsupported = ('detector', 'calibrated_readout', 'fluorescence', 'thermal_rr', 'keep_psi',
                   'keep_psi_all', 'tn_reuse_grid2_prepare')
    for key in unsupported:
        if ext.get(key) not in (None, False, {}):
            raise NotImplementedError('tn 不支持 external.%s' % key)
    if 'compact' in ext or 'device' in ext:
        raise ValueError("tn 使用 external.subspace='exact'/'off' 和 external.gpu")
    if ext.get('subspace', 'exact') not in ('exact', 'off'):
        raise ValueError("tn external.subspace 须为 'exact' 或 'off'")

    prep = ext.get('prepare')
    if prep is None:
        prep = {}
    if not isinstance(prep, dict):
        raise ValueError('tn external.prepare 须为字典')
    if prep.get('kind', '') not in ('', 'head', 'gibbs'):
        raise NotImplementedError('tn prepare 使用原生热制备参数 depth_uk、waist_um、temperature_K')
    recapture = ext.get('recapture')
    if recapture is not None and (not isinstance(recapture, dict)
                                 or recapture.get('phase_space') is None
                                 or recapture.get('projector') is not None):
        raise NotImplementedError('tn recapture 支持 phase_space')
    return prep, recapture


class _Observations:
    """Ensemble sums of absolute trajectory contributions."""

    def __init__(self, model, samples, capture, frame_compress):
        self.model = model
        self.capture = capture
        self.frame_compress = frame_compress
        self.pops = model.diag.new_zeros((samples, model.columns.n))
        self.survival = model.diag.new_zeros(samples)
        if capture is not None:
            self.recapture = model.diag.new_zeros(samples)
            self.recapture_squared = model.diag.new_zeros(samples)

    def record(self, index, time_ns, cores, survival):
        lab = self.model.columns.laboratory(cores, time_ns, self.frame_compress)
        pop = tn.marginal(lab, 3).clamp_min(0.)
        norm = pop.sum(1)
        weight = survival / torch.where(norm > 0., norm, 1.)
        self.pops[index] += (pop * weight[:, None]).sum(0)
        self.survival[index] += survival.sum()
        if self.capture is not None:
            values = self.capture.estimate(lab, norm) * weight
            self.recapture[index] += values.sum()
            self.recapture_squared[index] += values.square().sum()

    def result(self, t, trajectories):
        pops = (self.pops / trajectories).cpu().numpy()
        survival = (self.survival / trajectories).cpu().numpy()
        result = dict(t=t, pops=pops, loss=1. - survival,
                      survival_probability=float(survival[-1]),
                      observables=dict(internal_norm=pops.sum(1)))
        if self.capture is not None:
            rr = (self.recapture / trajectories).cpu().numpy()
            variance = (self.recapture_squared / trajectories).cpu().numpy() - rr**2
            error = np.sqrt(np.maximum(variance, 0.) / max(trajectories - 1, 1))
            result.update(recapture_probability=rr, recapture_stderr=error,
                          recapture_time_ns=t, recapture_report=self.capture.report)
        return result


@torch.no_grad()
def evolve_tn(states, fields, psi0, t_grid, *, external=None, decays=None,
              progress_arr=None, log=None, cancel=None, **kwargs):
    """Evolve four MPS cores with the same schedule and operators on either device."""
    started = time.perf_counter()
    if kwargs:
        raise TypeError('evolve_tn 不认识这些关键字参数：%s' % sorted(kwargs))
    t = np.asarray(t_grid, float)
    if (t.ndim != 1 or len(t) < 2 or t[0] != 0. or not np.all(np.isfinite(t))
            or np.any(np.diff(t) <= 0.)):
        raise ValueError('tn 时间点须从 0 开始、有限且严格递增（至少两点）')
    states, fields = list(states), list(fields or [])
    if not states:
        raise ValueError('tn 需要至少一个能级')
    ext = dict(external or {})
    prep_spec, capture_spec = _check_options(ext)
    check_cuda = torch.cuda.is_available()
    use_gpu = ext.get('gpu')
    if use_gpu is not None and not isinstance(use_gpu, (bool, np.bool_)):
        raise ValueError('tn external.gpu 须为布尔值')
    if use_gpu and not check_cuda:
        raise RuntimeError('tn 请求 GPU，但 Torch 无法使用 CUDA')
    device = torch.device('cuda' if (check_cuda if use_gpu is None else use_gpu) else 'cpu')
    chi_max = int(ext.get('chi_max', 64))
    tolerance = float(ext.get('truncerr', 1e-10))
    if chi_max < 1 or not 0. <= tolerance < 1.:
        raise ValueError('tn 需要正键维 chi_max 与 [0,1) 内的 truncerr')
    dt = ext.get('dt_ns')
    dt = float(np.diff(t).max() if dt is None else dt)
    if not np.isfinite(dt) or dt <= 0.:
        raise ValueError('tn external.dt_ns 须有限且为正')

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
    gamma, channels = _decay_channels(decays or [], states, bbr)
    if any(ch[1] is not None and not 0 <= ch[1] < len(states) for ch in channels):
        raise ValueError('tn 衰变落点超出当前基组')

    grid, temperature, derived = prepare.grid_and_temperature(ext, prep_spec)
    source = prepare.resolve(ext, prep_spec, grid, temperature)
    trajectories = len(source)
    batch_size = min(trajectories, int(ext.get('traj_batch', 16)))
    if batch_size < 1:
        raise ValueError('tn traj_batch 须为正整数')
    compression = tn.Compression(chi_max, tolerance, device)
    frame_compress = tn.Compression(chi_max, tolerance, device)
    model = TTEngine(states, fields, float(t[-1]), grid, ext, initial, channels,
                     device, compression)
    jumps = Jumps(model, gamma, channels, frame_compress) if channels else None
    capture = (None if capture_spec is None
               else Recapture(states, fields, model, capture_spec, temperature))
    internal = model.columns.initial(initial)
    intervals = _time_segments(t, model.fields, dt)
    step_count = sum(n for _, _, n, _ in intervals)
    actual_dt = max((hi - lo) / n for lo, hi, n, _ in intervals)
    batches = (trajectories + batch_size - 1) // batch_size
    total_steps = step_count * batches
    observations = _Observations(model, len(t), capture, frame_compress)

    warnings = []
    if channels and actual_dt * gamma.max() * 1e-3 > 0.1:
        warnings.append('tn 每个子步抽样至多一次辐射跳跃，当前最大 Γ·dt > 0.1')
    if any(residual > source.report['tol'] for residual in source.report.get('axis_l1', ())):
        warnings.append('tn 热制备的高斯混合拟合达到分量上限，部分轴未达到 prepare.tol')
    seed = int(ext.get('seed') or 0)
    absorbed = model.diag.new_zeros(())
    radiative = model.diag.new_zeros(())
    max_norm_error = model.diag.new_zeros(())
    n_jumps = completed = 0
    for first in range(0, trajectories, batch_size):
        last = min(first + batch_size, trajectories)
        cores = source.cores(slice(first, last), model.coordinates, internal)
        survival = model.diag.new_ones(last - first)
        rngs = [np.random.default_rng(seed * 100000 + i) for i in range(first, last)]
        observations.record(0, float(t[0]), cores, survival)
        for lo, hi, count, sample in intervals:
            step = float((hi - lo) / count)
            for k in range(count):
                check_cancel()
                midpoint = float(lo + (k + 0.5) * step)
                end = float(hi if k + 1 == count else lo + (k + 1) * step)
                cores, retained = model.step(cores, step, midpoint)
                if retained is not None:
                    absorbed += (survival * (1. - retained)).sum()
                    survival = survival * retained
                norm = tn.norm2(cores)
                expected = 1. if retained is None else retained
                drift = torch.where(survival > 0., (norm - expected).abs(), 0.)
                max_norm_error = torch.maximum(max_norm_error, drift.max())
                cores = tn.normalize(cores, norm)
                if jumps is not None:
                    cores, lost, events = jumps.step(cores, step, end, survival > 0., rngs)
                    radiative += (survival * lost).sum()
                    survival = torch.where(lost, 0., survival)
                    n_jumps += events
                completed += 1
                set_progress(progress_arr, 1, completed / total_steps)
            if sample is not None:
                observations.record(sample, float(hi), cores, survival)

    reports = [source.report]
    if capture is not None:
        reports.append(capture.report)
    report = dict(
        dim=len(model.columns.ids), K_full=int(model.geo['dim']),
        K_reduced=len(model.columns.ids), n_blocks=int(model.geo['P']),
        Ms=list(model.geo['Ms']), n_states_used=int(model.columns.levels.unique().numel()),
        n_xyz=list(model.shape), n_waves=len(model.fields), n_steps=step_count,
        dt_ns=actual_dt, dt_out_ns=float(np.diff(t).max()), n_traj=trajectories,
        traj_batch=batch_size, n_jumps=n_jumps, gpu=device.type == 'cuda',
        gpu_choice='auto' if use_gpu is None else 'explicit',
        subspace=ext.get('subspace', 'exact'), momentum_gauge=True,
        absorber='imaginary_diagonal' if model.absorber is not None else None,
        norm_drift_max=float(max_norm_error), max_discarded_weight=float(compression.max_discarded),
        max_frame_discarded_weight=float(frame_compress.max_discarded),
        max_kick_discarded_weight=float(model.kick_discarded),
        max_profile_discarded_weight=float(model.profile_discarded),
        chi_max=chi_max, truncerr=tolerance,
        use_ac=bool(ext.get('use_ac', True)), ac_r_crit=model.ac_r_crit, ac=model.ac_report,
        spatial_step='magnus1' if model.used_spatial_step else None,
        prepare_kind=source.report['kind'], prepare_cert=source.report, derived=derived,
        readout=None if capture is None else capture.criterion,
        readout_field=None if capture is None else capture.report['field'],
        bound_readout=reports, loss_tracked=True,
        radiative_loss_probability=float(radiative / trajectories))
    report['reduce_ratio'] = report['K_reduced'] / report['K_full']
    result = observations.result(t, trajectories)
    report['elapsed_s'] = time.perf_counter() - started
    result.update(states=states, method='tn', backend='tn-mps-' + ('gpu' if device.type == 'cuda' else 'cpu'),
                  warnings=warnings, error_report=report, absorbed_fraction=float(absorbed / trajectories),
                  psi_phys=None, psi_all=None, pops_err=None)
    if log is not None:
        log('[tn] K=%d 轨迹=%d 跳跃=%d %.3fs' %
            (report['dim'], trajectories, n_jumps, report['elapsed_s']))
    return result
