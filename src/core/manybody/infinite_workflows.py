"""Convergence and chemical-potential sweeps over the same iDMRG model."""
import numpy as np

from .runtime import check_cancel, progress_range


def normalize_chi(value):
    if value is None:
        return None
    if (not isinstance(value, (list, tuple)) or not value
            or any(type(chi) is not int or chi < 1 for chi in value)):
        raise ValueError('manybody.chi_sweep 须为非空的正整数列表')
    return sorted(set(value))


def normalize_density_scan(value, n):
    if value is None:
        return None
    if not isinstance(value, dict) or value.keys() - {'mu_mhz', 'charge_sectors'}:
        raise ValueError('manybody.density_scan 须为 {mu_mhz,charge_sectors?}')
    mus = value.get('mu_mhz')
    if (not isinstance(mus, (list, tuple)) or not mus
            or any(type(mu) not in (int, float) or not np.isfinite(mu) for mu in mus)):
        raise ValueError('density_scan.mu_mhz 须为非空的有限数值列表')
    charges = value.get('charge_sectors', list(range(n + 1)))
    if (not isinstance(charges, (list, tuple))
            or any(type(q) is not int or not 0 <= q <= n for q in charges) or len(set(charges)) < 2):
        raise ValueError('density_scan.charge_sectors 须包含至少两个在 0..单胞大小 的整数荷')
    return dict(mu_mhz=list(map(float, mus)), charge_sectors=sorted(set(charges)))


def schmidt_data(cut):
    """JSON data for the requested cut, in the native charge convention."""
    if cut is None:
        return None
    keys = ('cut', 'side', 'q_mean', 'excitation_per_charge', 'excitation_unit', 'entropy', 'chi')
    out = {key: cut[key] for key in keys if key in cut}
    out['weights'] = weights = [float(p) for p in cut['weights']]
    out['entanglement_energies'] = [-float(np.log(p)) if p > 0 else None for p in weights]
    if 'charges' in cut:
        out['charges'] = [int(q) for q in cut['charges']]
    return out


def solve_chi_sweep(spec, values, options):
    from .idmrg import idmrg_ground_state

    points = []
    cut = options['cut'] if options['cut'] is not None else 0
    psi0 = options['psi0']
    for i, chi in enumerate(values):
        last = i == len(values) - 1
        res = idmrg_ground_state(spec, **dict(options, chi_max=chi, cut=cut, psi0=psi0,
            psi0_checkpoint=options['psi0_checkpoint'] if i == 0 else None,
            resume=options['resume'] if i == 0 else False,
            checkpoint_out=options['checkpoint_out'] if last else None,
            return_state=options['return_state'] if last else True,
            progress_arr=progress_range(options['progress_arr'], i/len(values), (i+1)/len(values))))
        psi0 = res.get('state') if last else res.pop('state')
        points.append(dict(chi=chi, chi_actual=res['chi'], E_per_site=res['E_per_site'],
                           S=float(res['schmidt']['entropy']), schmidt=schmidt_data(res['schmidt']),
                           corr_length=res['corr_length'], converged=res['solver_converged'],
                           trunc_err=res['trunc_err'], sweeps=res['sweeps']))
    return dict(res, chi_sweep=points)


def solve_density_scan(spec, scan, options):
    from .idmrg import idmrg_ground_state

    charges = scan['charge_sectors']
    n = len(spec['cell'])
    energies, states = [], []
    for i, q in enumerate(charges):
        check_cancel(options['progress_arr'], options['cancel'])
        res = idmrg_ground_state(spec, **dict(options, charge_sector=q,
            verify_energy=True,
            progress_arr=progress_range(options['progress_arr'], i/len(charges), (i+1)/len(charges))))
        states.append(res)
        energies.append(dict(charge=q, E_per_cell=res['E_per_cell'], density=q/n,
                             converged=res['solver_converged'], trunc_err=res['trunc_err']))
    energy = np.array([point['E_per_cell'] for point in energies])
    points = []
    for mu in scan['mu_mhz']:
        grand = energy - mu * np.asarray(charges)
        order = np.argsort(grand, kind='stable')
        index = order[0]
        points.append(dict(mu_mhz=mu, charge=charges[index], density=charges[index]/n,
                           grand_energy_per_cell=float(grand[index]),
                           sector_gap=float(grand[order[1]] - grand[index])))
    windows = []
    for i, q in enumerate(charges):
        lo = max(((energy[i] - energy[j])/(q - r) for j, r in enumerate(charges) if r < q), default=None)
        hi = min(((energy[i] - energy[j])/(q - r) for j, r in enumerate(charges) if r > q), default=None)
        if lo is None or hi is None or lo < hi:
            windows.append(dict(charge=q, density=q/n, min_mu_mhz=None if lo is None else float(lo),
                                max_mu_mhz=None if hi is None else float(hi)))
    return dict(states[charges.index(points[0]['charge'])], density_scan=dict(
        points=points, sectors=energies, windows=windows, complete_sector_set=len(charges) == n+1,
        converged=all(item['converged'] for item in energies)))


def extrapolate_entropy(sweeps, *, require_converged=True):
    """Fit S(χ)=S∞−Aχ⁻ᵖ before fitting S∞(L_y)=αL_y−γ."""
    from scipy.optimize import least_squares

    cylinders = []
    for ly, rows in sorted(sweeps.items()):
        by_chi = {row['chi_actual']: row['S'] for row in rows
                  if not require_converged or row.get('converged')}
        if len(by_chi) < 3:
            raise ValueError(f'L_y={ly} 至少需要三个不同的实际 χ 的熵，当前有 {len(by_chi)} 个')
        chi, ent = np.asarray(sorted(by_chi.items()), float).T
        if not np.isfinite(ent).all() or np.ptp(ent) <= 1e-12:
            raise ValueError(f'L_y={ly} 的熵变化不足以拟合幂律')
        # Normalize χ to keep the fitted amplitude well conditioned.
        x = chi / chi[0]
        def residual(params):
            limit, amplitude, exponent = params
            return limit - amplitude * x**(-exponent) - ent
        result = least_squares(residual, [ent[-1] + np.ptp(ent), 2*np.ptp(ent), 1.],
                               bounds=([-np.inf, 0., 0.01], [np.inf, np.inf, 12.]))
        if not result.success:
            raise ValueError(f'L_y={ly} 的 χ 外推未收敛')
        limit, amplitude, exponent = map(float, result.x)
        cylinders.append(dict(L_y=ly, S_inf=limit, p=exponent, A=amplitude * chi[0]**exponent,
                              chi=chi.astype(int).tolist(), S=ent.tolist(), residual=result.fun.tolist(),
                              exponent_at_bound=bool(result.active_mask[2])))
    if len(cylinders) < 2:
        raise ValueError('拟合 γ 至少需要两个不同的 L_y')
    width = np.asarray([row['L_y'] for row in cylinders])
    entropy = np.asarray([row['S_inf'] for row in cylinders])
    slope, intercept = np.linalg.lstsq(np.column_stack((width, np.ones_like(width))), entropy, rcond=None)[0]
    return dict(alpha=float(slope), gamma=float(-intercept), gamma_over_ln2=float(-intercept/np.log(2.)),
                cylinders=cylinders, residual=(entropy-(slope*width+intercept)).tolist(),
                require_converged=require_converged)
