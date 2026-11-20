"""Build twisted iDMRG models and follow the charge at a fixed cut."""
from __future__ import annotations

import numpy as np

from .idmrg import (_digest, idmrg_ground_state, idmrg_solver_options, infinite_fingerprints, infinite_model,
                    schmidt_cut, validate_infinite_spec, validate_infinite_state)
from .runtime import check_cancel, report_progress
from .state import checkpoint_path, load_state_checkpoint, save_state_checkpoint

__all__ = ['fluxed_spec', 'build_flux_mpo', 'idmrg_state', 'schmidt_cut',
           'branch_match', 'PolarizationTracker', 'pump_sweep', 'charge_pump_toy_spec']

_ADJOINT = {'P': 'M', 'M': 'P'}


def _term_key(t):
    if t['kind'] == 'onsite':
        return ('onsite', t['site'], t['op'])
    return ('pair', t['i'], t['j'], t['dx'], t['op_i'], t['op_j'])


def _adjoint(t):
    terms = ('op',) if t['kind'] == 'onsite' else ('op_i', 'op_j')
    return {**t, **{k: _ADJOINT.get(t[k], t[k]) for k in terms}}


def fluxed_spec(spec, phi, *, winding=None, add_hc=True):
    """Apply exp(+i winding phi) to each directed exchange before summing images."""
    norm = validate_infinite_spec(spec)
    phi = float(phi)
    if not np.isfinite(phi):
        raise ValueError('通量必须有限')
    per_term = None
    if winding is not None and not (callable(winding) or isinstance(winding, (dict, int, np.integer))):
        per_term = list(winding)
        if len(per_term) != len(norm['terms']):
            raise ValueError('winding 序列须与 terms 等长')
    entries = {}
    for i, (raw, term) in enumerate(zip(spec['terms'], norm['terms'])):
        w = raw.get('winding', raw.get('w', 0))
        if per_term is not None:
            w = per_term[i]
        elif callable(winding):
            w = winding({**raw, **term}, i)
        elif isinstance(winding, dict):
            w = winding.get(i, w)
        elif winding is not None:
            w = winding
        if isinstance(w, bool) or int(w) != w:
            raise ValueError('winding 必须是整数')
        if w and (term['kind'] != 'pair' or {term['op_i'], term['op_j']} != {'P', 'M'}):
            raise ValueError('非零 winding 只适用于守恒 P/M 交换项')
        key = (_term_key(term), int(w))
        coef = term['coeff'] + (entries[key]['coeff'] if key in entries else 0j)
        entries[key] = dict(term, coeff=coef, winding=int(w))
    for (_, w), term in list(entries.items()):
        adj = _adjoint(term)
        reverse = (_term_key(adj), -w)
        expected = term['coeff'].conjugate()
        if reverse not in entries:
            if not add_hc:
                raise ValueError('通量模型缺少共轭项（反向 winding 须相反）')
            entries[reverse] = dict(adj, coeff=expected, winding=-w)
        elif not np.isclose(entries[reverse]['coeff'], expected, rtol=1e-12, atol=1e-14):
            raise ValueError('通量模型的显式共轭项不匹配')
    return {'cell': norm['cell'],
            'terms': [dict(t, coeff=complex(t['coeff'] * np.exp(1j * w * phi)))
                      for (_, w), t in entries.items()]}


def build_flux_mpo(spec, phi, *, charge_sector=None, winding=None, add_hc=True,
                   mps_dtype='complex'):
    return infinite_model(fluxed_spec(spec, phi, winding=winding, add_hc=add_hc),
                          charge_sector=charge_sector, mps_dtype=mps_dtype)


def _at_flux(spec, phi, winding=None, add_hc=True):
    if winding is None and not any(t.get('winding', t.get('w')) for t in spec['terms']):
        return spec
    return fluxed_spec(spec, phi, winding=winding, add_hc=add_hc)


def idmrg_state(spec, *, phi=None, winding=None, add_hc=True, **options):
    """Convenience wrapper; the state and MPO environment come from the main solver."""
    model = _at_flux(spec, 0. if phi is None else phi, winding, add_hc)
    result = idmrg_ground_state(model, return_state=True, **options)
    return dict(result, phi=phi, psi=result['state']['psi'])

def charge_pump_toy_spec(phi, *, t=0.6, delta=0.35, staggering=0.5, flux_phase=False):
    """快速自检用的 2-site 单胞「单位电荷转移」玩具（Rice–Mele 泵浦环）。

    δ(Φ)=delta·cos Φ 控制二聚化，Δ(Φ)=staggering·sin Φ 控制交错势；
    一周期 (δ,Δ) 绕原点一周，每个单胞净转移 1 个粒子（符号由绕行方向定）。
    ``flux_phase=True`` 时额外在单胞内 hopping 上加真正的 ``e^{iΦ}`` 复相位
    （走 ``fluxed_spec`` 的 winding 通路，演示复 MPO 构造）。
    """
    phi = float(phi)
    D = staggering * np.sin(phi)
    dl = delta * np.cos(phi)
    terms = [
        {'kind': 'onsite', 'site': 0, 'op': 'N', 'coeff': D},
        {'kind': 'onsite', 'site': 1, 'op': 'N', 'coeff': -D},
    ]
    for (i, j, dx, amp) in ((0, 1, 0, t + dl), (1, 0, 1, t - dl)):
        w = 1 if (flux_phase and dx == 0) else 0
        terms.append({'kind': 'pair', 'i': i, 'j': j, 'dx': dx,
                      'op_i': 'P', 'op_j': 'M', 'coeff': float(amp),
                      'winding': w})
        terms.append({'kind': 'pair', 'i': i, 'j': j, 'dx': dx,
                      'op_i': 'M', 'op_j': 'P', 'coeff': float(amp),
                      'winding': -w})
    return {'cell': [{'site': 0}, {'site': 1}], 'terms': terms}


def branch_match(prev, cur, *, max_shift=4, distance_tol=0.90):
    """Compare neighboring cut spectra and report the mixed transfer eigenvalue."""
    p, c = prev.get('schmidt', prev), cur.get('schmidt', cur)
    if p.get('cut') != c.get('cut') or p.get('side') != c.get('side'):
        raise ValueError('只能比较同一切口和方向的 Schmidt 荷谱')
    wp, wc = p['charge_weights'], c['charge_weights']
    candidates = []
    for shift in range(-int(max_shift), int(max_shift) + 1):
        qs = set(wc) | {q + shift for q in wp}
        dist = sum(abs(wc.get(q, 0.) - wp.get(q - shift, 0.)) for q in qs)
        fid = sum(np.sqrt(wc.get(q, 0.) * wp.get(q - shift, 0.)) for q in qs)
        candidates.append((float(dist), abs(shift), shift, float(fid)))
    dist, _, shift, fid = min(candidates)
    a, b = prev.get('psi'), cur.get('psi')
    fidelity = None
    if a is not None and b is not None:
        try:
            # States are independently normalized by idmrg_ground_state.
            fidelity = min(1., float(abs(a.overlap(b, understood_infinite=True))))
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            pass
    local_change = (float(np.max(np.abs(np.asarray(prev['n_atom']) - cur['n_atom'])))
                    if 'n_atom' in prev and 'n_atom' in cur else None)
    weights_change = None
    if 'weights' in p and 'weights' in c:
        old, new = (np.sort(weights)[::-1] for weights in (p['weights'], c['weights']))
        n = max(len(old), len(new))
        weights_change = float(np.abs(np.pad(old, (0, n-len(old))) -
                                      np.pad(new, (0, n-len(new)))).sum())
    return dict(same_branch=dist <= distance_tol, charge_shift=shift, spectrum_distance=dist,
                spectrum_overlap=min(1., fid), fidelity_per_cell=fidelity,
                max_local_change=local_change, schmidt_weight_change=weights_change)


def _different_branch(comparison):
    return (not comparison['same_branch']
            or (comparison['max_local_change'] or 0.) > 0.01
            or (comparison['schmidt_weight_change'] or 0.) > 0.1)


class PolarizationTracker:
    """Unwrap successive charge changes in units defined by the local site."""
    def __init__(self, *, cut=0, ref_q_mean=None, max_shift=4, distance_tol=0.90):
        self.cut, self.q_ref = cut, ref_q_mean
        self.max_shift, self.distance_tol = max_shift, distance_tol
        self.records = []

    def add(self, result, *, anchor=None):
        sd = result.get('schmidt') or schmidt_cut(result['psi'], self.cut)
        if 'q_mean' not in sd:
            raise ValueError('泵浦路径需要守恒荷扇区和左切口的荷分布')
        q = float(sd['q_mean'])
        scale = float(sd.get('excitation_per_charge', -0.5))
        if self.q_ref is None:
            self.q_ref = q
        match = dict(same_branch=True, charge_shift=0, spectrum_distance=0.,
                     spectrum_overlap=1., fidelity_per_cell=None, max_local_change=None,
                     schmidt_weight_change=None)
        gauge, raw_step, delta = 0, 0., 0.
        Q = scale * (q - self.q_ref)
        if self.records:
            previous = self.records[-1]
            match = branch_match(previous, result, max_shift=self.max_shift,
                                 distance_tol=self.distance_tol)
            gauge = previous['gauge_shift'] + match['charge_shift']
            raw_step = scale * (q - gauge - previous['q_mean_corr'])
            delta = raw_step - round(raw_step)
            Q = previous['Q'] + delta
        elif anchor is not None:
            Q += round(anchor['Q'] - Q)
        record = dict(result, schmidt=sd, gauge_shift=gauge, q_mean_corr=q-gauge,
                      q_raw=scale*(q-gauge-self.q_ref), Q=float(Q), delta_Q=float(delta),
                      delta_Q_raw=float(raw_step), match=match)
        self.records.append(record)
        return record


def pump_sweep(spec_fn, phis, *, charge_sector=None, solver=None,
               adaptive=True, max_dq_step=0.7, min_step=1e-3, max_halvings=6,
               reverse=True, reverse_to=None, reverse_warm='forward_endpoint', cut=0,
               chi_max=128, truncerr=1e-10, max_sweeps=20, min_sweeps=2, mixer=True,
               fidelity_min=None, checkpoint_prefix=None, resume=False, on_step=None,
               cancel=None, psi0=None, retain_states=True, progress_arr=None,
               pauli_strings=None, solver_options=None, cold_mixer=None):
    """Follow an ordered flux path; each accepted step can be committed to HDF5.

    Resume uses the same prefix, grid, Hamiltonians, cut, and solver settings.
    A resumed path starts at the first uncommitted point. Every MPO and
    environment is rebuilt for its own Hamiltonian; only the MPS is carried.
    """
    phis = np.asarray(list(phis), float)
    if (len(phis) < 2 or not np.isfinite(phis).all()
            or not (np.all(np.diff(phis) > 0) or np.all(np.diff(phis) < 0))):
        raise ValueError('phis 须为严格单调、有限且至少两个点的路径')
    if resume and checkpoint_prefix is None:
        raise ValueError('恢复路径需要 checkpoint_prefix')
    if checkpoint_prefix is not None and solver is not None:
        raise ValueError('路径 checkpoint 需要可验证的 spec_fn，不能使用自定义 solver')
    extra = idmrg_solver_options(solver_options)
    if solver is not None and (extra or cold_mixer is not None):
        raise ValueError('自定义 solver 应自行设置求解器和初态参数')
    if solver is None and charge_sector is None:
        raise ValueError('泵浦路径需要显式的 charge_sector')
    if reverse_warm not in ('forward_endpoint', 'cold'):
        raise ValueError('reverse_warm 须为 forward_endpoint 或 cold')
    if min_step <= 0 or max_dq_step <= 0 or max_halvings < 0:
        raise ValueError('细化步长和跳变阈值须为正，max_halvings 不得为负')
    end = float(phis[-1] if reverse_to is None else reverse_to)
    grid = list(map(float, phis))
    down = grid[-1] < grid[0]
    if reverse and min(grid) <= end <= max(grid):
        grid = sorted(set([end, *grid]), reverse=down)
    elif reverse:
        raise ValueError('reverse_to 须在正扫范围内')
    pending = [['forward', value] for value in grid]
    if reverse:
        pending += [['reverse', value] for value in grid[:grid.index(end)+1][::-1]]
    total_steps = len(pending)
    trackers = {d: PolarizationTracker(cut=cut) for d in ('forward', 'reverse')}
    stats = dict(halvings=0, solves=0)
    coarse_steps = {}
    options = dict(charge_sector=charge_sector, chi_max=chi_max, truncerr=truncerr,
                   max_sweeps=max_sweeps, min_sweeps=min_sweeps, mixer=mixer, cut=cut,
                   pauli_strings=pauli_strings)

    def model(phi):
        return _at_flux(spec_fn(phi), phi)

    def solve(phi, warm):
        check_cancel(progress_arr, cancel)
        stats['solves'] += 1
        if solver is not None:
            return solver(phi, warm=warm)
        initial = warm['state'] if warm is not None else psi0
        local_options = dict(options, **extra)
        is_native = isinstance(initial, dict) and initial.get('kind') in ('mps', 'infinite_mps')
        if cold_mixer is not None and not is_native:
            local_options['mixer'] = cold_mixer
        out = idmrg_ground_state(model(phi), psi0=initial, return_state=True,
                                  cancel=cancel, **local_options)
        return dict(out, psi=out['state']['psi'])

    def filename(index):
        return f'{checkpoint_prefix}_{index:06d}.h5'

    def release(record, direction):
        if (record is not None and not retain_states
                and not (reverse and direction == 'forward' and record['phi'] == end)):
            record.pop('state', None)
            record.pop('psi', None)

    path_id = None
    index = 0
    if checkpoint_prefix is not None:
        hashes = [infinite_fingerprints(model(phi), charge_sector)[1] for phi in grid]
        path_id = _digest([1, pending, hashes, options, adaptive, max_dq_step, min_step,
                           max_halvings, fidelity_min, reverse_warm,
                           *([extra, cold_mixer] if extra or cold_mixer is not None else [])])
        if not resume:
            checkpoint_path(filename(index), for_write=True)
        else:
            while checkpoint_path(filename(index), for_write=False).is_file():
                state = load_state_checkpoint(filename(index))
                step = state.get('pump_step', {})
                if step.get('path_id') != path_id or step.get('index') != index:
                    raise ValueError('泵浦 checkpoint 的路径、选项或步号不匹配')
                record = step['record']
                space, h = infinite_fingerprints(model(record['phi']), charge_sector)
                psi = validate_infinite_state(state, space=space, hamiltonian=h)
                native = {k: v for k, v in state.items() if k != 'pump_step'}
                tracker = trackers[step['direction']]
                tracker.q_ref = step['q_ref']
                if tracker.records:
                    release(tracker.records[-1], step['direction'])
                tracker.records.append(dict(record, state=native, psi=psi))
                pending, stats = step['pending'], step['stats']
                coarse_steps = step.get('coarse_steps', {})
                index += 1
            if index == 0:
                # Use the existing device-aware missing-checkpoint error.
                load_state_checkpoint(filename(index))
    while pending:
        check_cancel(progress_arr, cancel)
        direction, phi = pending.pop(0)
        tracker = trackers[direction]
        prior = tracker.records[-1] if tracker.records else None
        if direction == 'reverse' and prior is None:
            forward = trackers['forward']
            tracker.q_ref = forward.q_ref
            anchor = next(r for r in forward.records if r['phi'] == phi)
            data = (anchor if reverse_warm == 'forward_endpoint' else solve(phi, None))
        else:
            anchor = None
            data = solve(phi, prior)
        record = tracker.add(dict(data, phi=phi), anchor=anchor)
        if anchor is not None and reverse_warm == 'forward_endpoint':
            # Preserve the already unwrapped branch at the turning point.
            record.update(Q=anchor['Q'], gauge_shift=anchor['gauge_shift'],
                          q_mean_corr=anchor['q_mean_corr'], q_raw=anchor['q_raw'])
        step = record['delta_Q_raw']
        match = record['match']
        confidence = match['fidelity_per_cell']
        reasons = []
        if not match['same_branch']:
            reasons.append('charge_spectrum')
        if abs(step) > max_dq_step or abs(abs(step-round(step)) - 0.5) < 1e-8:
            reasons.append('charge_step')
        if fidelity_min is not None and prior is not None and (
                confidence is None or confidence < fidelity_min):
            reasons.append('mixed_transfer')
        step_key = f'{direction}:{float(phi).hex()}'
        if (reasons and adaptive and prior is not None and abs(phi-prior['phi']) > min_step
                and stats['halvings'] < max_halvings):
            coarse_steps.setdefault(step_key, {k: record[k] for k in ('schmidt', 'n_atom')
                                               if k in record})
            tracker.records.pop()
            pending[:0] = [[direction, (prior['phi']+phi)/2], [direction, phi]]
            stats['halvings'] += 1
            continue
        if not record.get('solver_converged', True):
            reasons.append('not_converged')
        coarse = coarse_steps.pop(step_key, None)
        if coarse is not None:
            comparison = branch_match(coarse, record)
            record['refinement_comparison'] = comparison
            if _different_branch(comparison):
                reasons.append('refinement_changed_branch')
        if anchor is not None and reverse_warm == 'cold':
            comparison = branch_match(anchor, record)
            record['independent_seed_comparison'] = comparison
            if _different_branch(comparison):
                reasons.append('initial_state_dependence')
        record.update(branch_status='undetermined' if reasons else 'tracked', reasons=reasons)
        if checkpoint_prefix is not None:
            packet = {k: v for k, v in record.items() if k not in ('psi', 'state')}
            step_data = dict(path_id=path_id, index=index, direction=direction, q_ref=tracker.q_ref,
                             pending=pending, stats=stats, record=packet, coarse_steps=coarse_steps)
            save_state_checkpoint(dict(record['state'], pump_step=step_data), filename(index))
        index += 1
        release(prior, direction)
        report_progress(progress_arr, index / (index + len(pending)),
                        f'泵浦 {direction}：{index} / {max(total_steps, index + len(pending))}')
        if on_step is not None:
            on_step(direction, record)
    fw, rv = (trackers[d].records for d in ('forward', 'reverse'))
    if not retain_states:
        for record in fw+rv:
            record.pop('state', None)
            record.pop('psi', None)

    def charge_at(recs, phi):
        return next((r['Q'] for r in recs if abs(r['phi']-phi) < 1e-6), None)

    q0 = fw[0]['Q']
    dq = dict(forward_total=fw[-1]['Q']-q0)
    for direction, recs in (('forward', fw), ('reverse', rv)):
        for turns, target in (('2pi', 2*np.pi), ('4pi', 4*np.pi)):
            q = charge_at(recs, target)
            if q is not None:
                dq[f'{direction}_{turns}'] = q - q0
    if rv:
        dq['reverse_total'] = rv[-1]['Q']-rv[0]['Q']
        dq['loop_closure'] = rv[-1]['Q']-q0
    result = dict(forward=fw, reverse=rv, delta_Q=dq, stats=stats, cut=cut,
                  q_ref=trackers['forward'].q_ref,
                  branch_status='undetermined' if any(r['reasons'] for r in fw+rv) else 'tracked')
    if checkpoint_prefix is not None:
        result['checkpoint'] = dict(prefix=checkpoint_prefix, committed=index,
                                    latest=filename(index-1))
    return result
