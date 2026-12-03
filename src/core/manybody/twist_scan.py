"""A finite ED spectrum on a boundary-twist grid with optional Fukui links."""
from contextlib import nullcontext
from tempfile import TemporaryDirectory

import numpy as np

from .equilibrium import ground_state
from .fixed_charge import compile_fixed_charge
from .periodic_models import project_torus, twist_angles
from .resources import dense_limit, require_workspace
from .runtime import check_cancel, report_progress
from .topology import fukui_chern


def grid_request(value, plan, backend, want, n_eig):
    if value is None:
        return None
    if not isinstance(value, dict) or value.keys() - {'shape', 'rank'}:
        raise ValueError('manybody.twist_grid 须为 {shape:[n1,n2],rank?}')
    shape, rank = value.get('shape'), value.get('rank', 2)
    if (not isinstance(shape, (list, tuple)) or len(shape) != 2 or type(rank) is not int
            or rank < 0 or any(type(n) is not int or n < (2 if rank else 1) for n in shape)):
        raise ValueError('twist_grid 的 shape 须为两个正整数，Chern 网格每方向至少两点，rank 须为非负整数')
    if want != 'gs' or backend not in ('auto', 'ed', 'lanczos'):
        raise ValueError('twist_grid 需要 ED/Lanczos 的基态低谱')
    if plan['charge_sector'] is None or plan['projected'] or any(plan['gamma']):
        raise ValueError('twist_grid 需要不含投影约束的厄米固定荷 Hamiltonian')
    if rank >= plan['dim'] or (n_eig is not None and n_eig < rank + 1):
        raise ValueError('twist_grid 需要至少 rank+1 个本征值，以测量子空间上方的能隙')
    boundary = plan['calib'].get('boundary') or {}
    rank_periods = len(boundary.get('vectors_um') or boundary.get('periods_um') or ())
    if rank_periods != 2:
        raise ValueError('twist_grid 需要两个周期方向')
    project_torus(plan['calib'], (0., 0.))  # validate the winding data before submitting
    return dict(shape=list(shape), rank=rank, n_eig=n_eig if n_eig is not None else max(2, rank+1))


def solve_twist_grid(spec, *, progress_arr=None, cancel=None):
    request = spec['twist_grid']
    nx, ny = request['shape']
    rank, k = request['rank'], request['n_eig']
    base = spec['calib']
    charge, budget = spec['charge_sector'], spec.get('memory_budget_mb')
    dim = spec['dim']
    # Large sectors keep the three streaming rows on disk. The basis and
    # compiled sparsity stay resident and are reused at every point.
    frame_bytes = dim * rank * ny * min(nx, 3) * 16
    disk = frame_bytes > 64*2**20
    workspace = min(frame_bytes, dim*rank*16*4) if disk else frame_bytes
    require_workspace(workspace + 2**20, budget, '扭转网格工作区')
    solver_budget = None if budget is None else budget - workspace / 2**20
    compiled = compile_fixed_charge(base, charge, memory_budget_mb=solver_budget,
                                    krylov_vectors=max(20, 2*k+1), n_eigenpairs=k, shared_structure=True)
    seed = (spec.get('kpm') or {}).get('seed', 0)
    offset = twist_angles(spec.get('twist')) or (0., 0.)
    t1 = 2 * np.pi * np.arange(nx) / nx
    t2 = 2 * np.pi * np.arange(ny) / ny
    dense_max = dense_limit(2048, solver_budget) if spec['method'] != 'lanczos' else 0
    evals = []
    first = None

    def point(theta1, theta2):
        nonlocal first
        check_cancel(progress_arr, cancel)
        theta = (float(theta1 + offset[0]), float(theta2 + offset[1]))
        h = compiled.hamiltonian(project_torus(base, theta))
        if compiled.dim > max(3, dense_max) and k < compiled.dim - 1 and progress_arr is not None:
            from scipy.sparse.linalg import LinearOperator
            matrix = h
            def matvec(v):
                check_cancel(progress_arr, cancel)
                return matrix @ v
            h = LinearOperator(h.shape, matvec=matvec, dtype=h.dtype)
        result = ground_state(h, dense_max=dense_max, k=k, seed=seed,
                              return_evecs=bool(rank), memory_budget_mb=solver_budget, tol=1e-10)
        if first is None:
            first = {key: result[key] for key in ('E0', 'gap', 'backend', 'evals')}
        evals.append(result['evals'])
        report_progress(progress_arr, len(evals) / (nx*ny))
        return result.get('evecs', np.empty((0, 0)))[:, :rank]

    topology = None
    if rank:
        with (TemporaryDirectory(prefix='el-berry-') if disk else nullcontext()) as directory:
            topology = fukui_chern(point, grid=(nx, ny), streaming=True, frame_dir=directory,
                                   allow_singular=True)
    else:
        for a in t1:
            for b in t2:
                point(a, b)
    energies = np.asarray(evals).reshape(nx, ny, -1)
    out = dict(shape=[nx, ny], rank=rank, theta1_rad=(t1+offset[0]).tolist(),
               theta2_rad=(t2+offset[1]).tolist(), evals=energies.tolist(),
               storage=compiled.storage, peak_estimate_mib=(compiled.estimated_peak_bytes + workspace)/2**20)
    for level, key in ((1, 'min_gap'), (2, 'min_gap2')):
        if energies.shape[-1] > level:
            out[key] = float(np.min(energies[..., level] - energies[..., level-1]))
    if topology is not None:
        eigengap = float(np.min(energies[..., rank]-energies[..., rank-1]))
        out['min_subspace_gap'] = eigengap
        status = 'ok'
        if eigengap <= 1e-9 * max(1., float(np.max(np.abs(energies)))):
            status = 'gap_closed'
        elif topology['chern'] is None:
            status = 'singular_links'
        out.update({key: topology[key] for key in ('min_link_overlap', 'min_link_singular_value', 'max_abs_curvature')})
        out.update(status=status, chern=topology['chern'] if status == 'ok' else None,
                   chern_rounded=topology['chern_rounded'] if status == 'ok' else None)
        for key in ('curvature', 'link_determinant_abs', 'link_min_singular_values'):
            values = topology[key]
            out[key] = values.tolist() if values is not None else None
    if charge == 1 and compiled.dim == 2 and energies.shape[-1] == 2:
        lower, upper = energies[..., 0], energies[..., 1]
        width = float(np.ptp(lower))
        gap = float(upper.min() - lower.max())
        out['bands'] = dict(lower_bandwidth=width, indirect_gap=gap,
                            flatness=gap/width if width > 0 else None)
    return dict(want='gs', backend=spec['method'], E0=first['E0'], gap=first['gap'],
                evals=first['evals'], eigensolver=first['backend'], dim_sub=compiled.dim,
                charge_sector=charge, twist_grid=out)
