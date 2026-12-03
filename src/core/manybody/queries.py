"""Read-only inspection of the model and basis used by a many-body run."""
import numpy as np

from ..run_model import run_kind
from . import cost_mb
from .backends import equilibrium_backend_for, normalize_time_backend
from .calib import calib_receipt
from .calib_build import resolve_model_input
from .hamiltonian_plan import plan_summary
from .runspec_mb import prepare_finite_model
from .runtime import describe_drive
from .schema_mb import mb_get


def _want(snap):
    return str(snap['manybody.want']).strip().lower() if run_kind(snap) == 'many-eq' else None


def _inspect(cache, snap, notes, *, cached_arc=False):
    source, model = resolve_model_input(cache, snap, cached_arc=cached_arc)
    if source is None:
        notes.append('请提供 manybody.calib 或 manybody.build')
        return dict(model_state='missing', n_atoms=0, dim=0, basis_enough=False), None, None, None
    if source == 'pending':
        notes.append('ARC 耦合待标定，目前可确认原子数。预览可进行首次标定。')
        data = dict(model_state='pending', model_source=model['source'], n_atoms=len(model['atoms']),
                    dim=None, basis_enough=False)
        return data, model, None, None
    data = dict(model_state='resolved', model_source=source, basis_enough=True)
    if source in ('idmrg', 'cylinder'):
        n = len(model['cell'])
        data.update(n_atoms=n, n_unit_cell_sites=n, dim=None, full_dim=None)
        if receipt := model.get('cylinder_receipt'):
            data.update(cylinder_receipt=receipt, n_images=receipt['n_images'],
                        dropped=receipt['dropped'], dropped_amp=receipt['dropped_amp'])
        notes.append(f'iDMRG 无限系统的单胞有 {n} 个站点')
        return data, model, None, None

    params = snap if source == 'calib' else {**snap, 'manybody.calib': model}
    plan, segments = prepare_finite_model(params, want=_want(snap), materialize=False, warnings=notes)
    n, dim = plan['n_atoms'], plan['dim']
    data.update(n_atoms=n, dim=dim, full_dim=plan['full_dim'], plan_summary=plan_summary(plan))
    cap = int(mb_get(snap, 'manybody.ed_max_dim'))
    if plan['projected'] and dim > cap:
        data['basis_enough'] = False
        notes.append(f'投影基维度 {dim} 超过装配上限 ed_max_dim={cap}')
    return data, plan['calib'], plan, segments


def estimate(cache, snap):
    want = _want(snap)
    solver = (equilibrium_backend_for(snap, want) if want
              else normalize_time_backend(mb_get(snap, 'manybody.solver')))
    notes = []
    data, _, plan, _ = _inspect(cache, snap, notes, cached_arc=True)
    out = dict(backend='sim', method=solver, nbody='many', two_body=False, warnings=notes, **data)
    if plan is None:
        return out
    n, dim = plan['n_atoms'], plan['dim']
    ed_max = int(mb_get(snap, 'manybody.ed_max_dim'))
    ed_supported = bool(want) or plan['charge_sector'] is None
    out.update(effective_dim=dim, reduction_ratio=round(dim / plan['full_dim'], 6),
               ed_feasible=ed_supported and cost_mb.ed_feasible(n, ed_max, effective_dim=dim))
    if not ed_supported:
        notes.append('含时固定扇区可用支持 charge_sector 的 MPS 后端')
    elif dim > ed_max:
        notes.append(f'有效维度 {dim} 超过 ED 参考上限 {ed_max}')
    if want:
        out['note'] = f'平衡态有效基维度为 {dim}'
    elif ed_supported:
        out.update(cost_model='ed', note=f'多体 ED 耗时和内存按有效维度 {dim} 粗估')
        axis = snap.get('dynamic.time_ns')
        if axis is not None:
            from ..time_axis import parse_time_axis

            t_max, npts, _ = parse_time_axis(axis)
            out['est_sec'] = round(cost_mb.estimate_mb_cost(n, float(t_max), int(npts),
                                                             effective_dim=dim), 1)
            gb = cost_mb.estimate_mb_peak_gb(n, int(npts), effective_dim=dim)
            out['est_peak_gb'] = round(gb, 3) if gb else None
        if solver not in ('auto', 'ed'):
            out['backend_note'] = f'{solver} 的实际成本取决于其算法、步长和状态复杂度'
    return out


def preview(cache, snap):
    notes = []
    data, model, plan, segments = _inspect(cache, snap, notes)
    out = dict(backend='sim', nbody='many', waves=[], driven=[], notes=notes, **data)
    want = _want(snap)
    method = equilibrium_backend_for(snap, want) if want else None
    n_eig = snap.get('manybody.n_eig')
    grid = snap.get('manybody.twist_grid')
    if grid is not None and plan is not None:
        from .twist_scan import grid_request
        grid = grid_request(grid, plan, method, want, n_eig)
        n_eig = grid['n_eig']
    if n_eig is None and want == 'gs' and method in ('ed', 'lanczos', 'auto'):
        n_eig = 2
    out.update(build=snap.get('manybody.build'), twist=snap.get('manybody.twist'),
               twist_grid=grid, n_eig=n_eig,
               charge_sector=snap.get('manybody.charge_sector'),
               cylinder=snap.get('manybody.cylinder'), eq_backend=method)
    if method in ('dmrg', 'idmrg'):
        infinite_options = ((snap.get('manybody.idmrg') or {}).get('solver_options') or {}
                            if method == 'idmrg' else {})
        out['dmrg_diag_method'] = (snap.get('manybody.dmrg_diag_method') or infinite_options.get('diag_method')
                                   or ('auto' if method == 'idmrg' else 'default'))
    if plan is None:
        if model is not None:
            out['n_terms'] = len(model['terms'])
        return out
    n, dim = plan['n_atoms'], plan['dim']
    interp = mb_get(snap, 'manybody.drive_interp')
    base_om, base_de = np.asarray(plan['Om']), np.asarray(plan['delta'])
    from ..time_axis import parse_time_axis

    axis = snap.get('dynamic.time_ns')
    end = None if axis is None or want else parse_time_axis(axis)[0]
    drive = describe_drive(segments, base_om, base_de, n, end,
                           interp=interp, n_trace=0)
    table = drive['segments']
    om_max = max((s['omega_max'] for s in table), default=float(np.max(np.abs(base_om))))
    de_max = max((s['delta_max'] for s in table), default=float(np.max(np.abs(base_de))))
    receipt = calib_receipt(model)
    vs = [abs(p['V']) for p in model['pairs']]
    out.update(receipt, terms=plan['terms'], max_V_mhz=round(max(vs, default=0.0), 6),
               max_Omega_mhz=round(om_max, 6), max_delta_mhz=round(de_max, 6),
               drive={k: drive[k] for k in ('kind', 'n_segments', 'segments', 'interp')},
               n_segments=drive['n_segments'], drive_interp=interp,
               segment_t0=[s['t0'] for s in table])
    if out['max_V_mhz'] and out['max_Omega_mhz']:
        out['blockade_note'] = 'max|V|/max|Ω|=%.3g（≫1 为 blockade 区）' % (
            out['max_V_mhz'] / out['max_Omega_mhz'])
    pauli = snap.get('manybody.pauli_strings')
    out['pauli_count'] = len(pauli) if isinstance(pauli, (list, tuple)) else 0
    notes.append(f'多体模型有 {n} 个原子、{receipt["n_pairs"]} 个耦合对，有效维度为 {dim}')
    return out


def list_levels(cache, snap):
    notes = []
    data, model, plan, _ = _inspect(cache, snap, notes)
    atoms = []
    if plan is not None:
        atoms = [{key: a.get(key) for key in ('id', 'g', 'r', 'pos', 'Omega_mhz', 'delta_mhz')}
                 for a in model['atoms']]
        notes.append('有限系统产物态按原子顺序编码，原子 0 对应最高位')
    elif model is not None and 'cell' in model:
        atoms = [dict(site, id=site.get('id', i)) for i, site in enumerate(model['cell'])]
    return dict(nbody='many', atoms=atoms, note='；'.join(notes), **data,
                psi0_hint='manybody.psi0 支持 |g/r⟩ 模式串、产物态索引和显式初态规格')
