"""Finite-state density and charge-sector diagnostics for research scans."""
from __future__ import annotations

from operator import index

import numpy as np

from .basis import basis_bits
from .observables import occupation_moments

__all__ = ['density_observables', 'density_structure_factor', 'adjacent_sector_energies']


def density_observables(basis, vectors, n_sites, *, weights=None, chunk_states=65536):
    """One state or a weighted orthonormal frame (columns), in sorted MSB order.

    The mixed-state density covariance is computed *after* averaging moments,
    so density differences between mixture components are included. The
    one-body convention is `rho[i, j] = <b_i† b_j>`; its trace is total
    occupation. Only one basis block is expanded into site bits at a time.
    """
    n, block = index(n_sites), index(chunk_states)
    if not 1 <= n <= 63 or block < 1:
        raise ValueError('n_sites 须在 [1,63] 且 chunk_states 须为正整数')
    codes = np.asarray(basis)
    if (codes.ndim != 1 or not len(codes) or codes.dtype.kind not in 'ui'
            or np.any(codes < 0) or int(codes.max()) >= 1 << n
            or np.any(codes[1:] <= codes[:-1])):
        raise ValueError('basis 须为非空且严格递增的 MSB 位编码')
    codes = codes.astype(np.int64, copy=False)
    vectors = np.asarray(vectors, complex)
    if vectors.ndim == 1:
        vectors = vectors[:, None]
    if vectors.ndim != 2 or vectors.shape[0] != len(codes) or not vectors.shape[1]:
        raise ValueError('vectors 的每一列须是与 basis 同长的态矢')
    rank = vectors.shape[1]
    p = np.ones(rank) if weights is None else np.asarray(weights, float)
    if p.shape != (rank,) or not np.isfinite(p).all() or np.any(p < 0) or p.max() <= 0:
        raise ValueError('weights 须为非负有限向量且至少一个权重大于零')
    p = p / p.max()
    p /= p.sum()
    gram = np.zeros((rank, rank), complex)
    mean, second, rho = np.zeros(n), np.zeros((n, n)), np.zeros((n, n), complex)
    masks = tuple(1 << i for i in reversed(range(n)))
    for start in range(0, len(codes), block):
        base, frame = codes[start:start + block], vectors[start:start + block]
        gram += frame.conj().T @ frame
        bits = basis_bits(n, base)
        a, b = occupation_moments(bits, abs(frame)**2 @ p)
        mean += a
        second += b
        for i in range(n):
            for j in range(i + 1, n):
                src = np.flatnonzero((bits[i] == 0) & (bits[j] == 1))
                dst = base[src] ^ masks[i] ^ masks[j]
                rows = np.searchsorted(codes, dst)
                in_range = rows < len(codes)
                src, rows, dst = src[in_range], rows[in_range], dst[in_range]
                keep = codes[rows] == dst
                rho[i, j] += np.einsum('ir,ir,r->', vectors[rows[keep]].conj(), frame[src[keep]], p)
    if not np.allclose(gram, np.eye(rank), rtol=1e-6, atol=1e-7):
        raise ValueError('vectors 必须是有限、归一化且正交的态矢')
    rho += rho.conj().T
    np.fill_diagonal(rho, mean)
    occupation = np.linalg.eigvalsh(rho)[::-1]
    number = float(mean.sum())
    return dict(n_atom=mean, density_connected=second - np.outer(mean, mean),
                one_body_density=rho, natural_occupations=occupation, weights=p,
                largest_occupation=float(occupation[0]), mean_particle_number=number,
                largest_fraction=float(occupation[0] / number) if number > 0 else None)


def density_structure_factor(covariance, positions, momenta, *, groups=None,
                             normalization='per_site'):
    """Reduce the connected covariance with phases exp(i k⋅r).

    `groups[i]` optionally maps site i to a row of `positions`, so each group
    contributes its *summed* density at that position. The default denominator
    is the site count; `per_group` uses the position count and `none` uses 1.
    Positions and momenta must use reciprocal units.
    """
    connected = np.asarray(covariance, float)
    pos, mom = np.asarray(positions, float), np.asarray(momenta, float)
    if (connected.ndim != 2 or not connected.shape[0] or
            connected.shape[0] != connected.shape[1] or not np.isfinite(connected).all()
            or not np.allclose(connected, connected.T)):
        raise ValueError('covariance 须为有限、非空的实对称方阵')
    n = len(connected)
    if (pos.ndim != 2 or mom.ndim != 2 or not pos.size or not mom.size
            or pos.shape[1] != mom.shape[1]
            or not np.isfinite(pos).all() or not np.isfinite(mom).all()):
        raise ValueError('positions 和 momenta 须为非空有限矩阵，列数相同')
    if groups is None:
        if len(pos) != n:
            raise ValueError('没有 groups 时每个站点须提供一个位置')
        groups = np.arange(n)
    else:
        groups = np.asarray(groups)
        if (groups.shape != (n,) or groups.dtype.kind not in 'ui'
                or not np.array_equal(np.unique(groups), np.arange(len(pos)))):
            raise ValueError('groups 须为站点到位置的索引，且每组至少含一个站点')
    denominators = {'per_site': n, 'per_group': len(pos), 'none': 1}
    if normalization not in denominators:
        raise ValueError('normalization 须为 per_site、per_group 或 none')
    denom = denominators[normalization]
    phase = np.exp(1j * mom @ pos.T)[:, groups]
    factor = np.einsum('ki,ij,kj->k', phase.conj(), connected, phase).real / denom
    return dict(structure_factor=factor, momenta=mom.copy(),
                normalization=normalization, denominator=denom)


def adjacent_sector_energies(system, number, *, geometry_id, twist, sample_id,
                             **solver_options):
    """Solve N−1/N/N+1 on the same finite model; energies use the input units.

    Keep per-sector energies for audit if the selected solver explicitly
    reports nonconvergence, but withhold the derived chemical potentials.
    """
    from .eq_route import solve_equilibrium

    n = index(number)
    n_sites = system.get('n_sites')
    if n_sites is None and 'calib' in system:
        n_sites = len(system['calib']['atoms'])
    if system.get('idmrg') is not None:
        raise ValueError('相邻有限扇区不适用于 iDMRG')
    if n_sites is None or not 0 < n < index(n_sites):
        raise ValueError('相邻扇区要求 0 < number < n_sites')
    if system.get('charge_sector') not in (None, n):
        raise ValueError('system.charge_sector 与中心扇区冲突')
    model = dict(system)
    model.pop('charge_sector', None)
    identity = dict(geometry_id=geometry_id, twist=tuple(twist), sample_id=sample_id)
    sectors = []
    for sector in (n - 1, n, n + 1):
        result = solve_equilibrium(model, want='gs', sector=sector, k=1, **solver_options)
        energy = float(result['E0'])
        if not np.isfinite(energy):
            raise ValueError('扇区 %d 未返回有限基态能量' % sector)
        diagnostics = result.get('error_report') or {}
        converged = result.get('converged', diagnostics.get('solver_converged'))
        receipt = dict(identity, sector=sector, E0=energy, backend=result['backend'],
                       converged=bool(converged) if converged is not None else None)
        if 'residuals' in result:
            receipt['ritz_residual'] = float(result['residuals'][0])
        sectors.append(receipt)
    low, center, high = (row['E0'] for row in sectors)
    usable = not any(row['converged'] is False for row in sectors)
    return dict(identity, sectors=sectors,
                addition_energy=high - center if usable else None,
                removal_energy=center - low if usable else None,
                particle_gap=high + low - 2 * center if usable else None)
