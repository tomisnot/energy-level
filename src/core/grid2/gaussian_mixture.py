"""Generic Gaussian-mixture initial state for ``grid2``.

This module implements a **capability**, not an experiment.  It accepts an
externally supplied table of pure Gaussian wavepackets and evolves them as a
classical, incoherent mixture

    rho = sum_i w_i |psi_i><psi_i|,        sum_i w_i = 1.

Component ``i`` is

    psi_i(r) = prod_a (2*pi*s_ia**2)**-0.25
               exp(-(r_a - c_ia)**2/(4*s_ia**2)) exp(i k_ia (r_a - c_0a)),

i.e. a normalised pure Gaussian with density widths ``s``, centre ``c`` and
mean momentum ``k``.  Amplitudes of different components are **never** added;
only probabilities are weighted.

No experimental numbers live in this module.  The 37-component table of a
particular experiment belongs to that experiment's configuration and is passed
in via ``external.prepare.table_file``.

Table format (JSON)
-------------------
A dict with ``columns`` (list of the ten required column names) and ``rows``
(list of rows, each ten numbers), plus an optional ``meta`` dict:

    x_um, y_um, z_um, sx_um, sy_um, sz_um,
    kx_per_um, ky_per_um, kz_per_um, weight

Lengths are µm, momenta rad/µm, weights probabilities.  Centres are measured
from the centre of the simulation box (the mean of each grid axis); this makes
the table independent of the box size.

Optional ``mirror_kz`` duplicates every row with ``kz -> -kz`` and half the
weight, preserving the antithetic-momentum sampling convention without any
assumption about a particular thermal distribution.
"""
import json

import numpy as np

COLUMNS = ('x_um', 'y_um', 'z_um', 'sx_um', 'sy_um', 'sz_um',
           'kx_per_um', 'ky_per_um', 'kz_per_um', 'weight')


def load_table(path):
    """Read and structurally validate an external Gaussian-component table.

    Only structure and units are checked; no component count, width, momentum
    or weight value is assumed.
    """
    if not path:
        raise ValueError('prepare.kind=gaussian_mixture 需要 table_file 路径')
    with open(path, encoding='utf-8') as fh:
        doc = json.load(fh)
    if not isinstance(doc, dict) or 'columns' not in doc or 'rows' not in doc:
        raise ValueError('gaussian_mixture 表须为 dict，含 columns 与 rows')
    cols = list(doc['columns'])
    if set(cols) != set(COLUMNS) or len(cols) != len(COLUMNS):
        raise ValueError('gaussian_mixture columns 须恰为 %s' % (list(COLUMNS),))
    rows = np.asarray(doc['rows'], float)
    if rows.ndim != 2 or rows.shape[1] != len(COLUMNS) or rows.shape[0] < 1:
        raise ValueError('gaussian_mixture rows 须为 (n>=1, 10) 的数值矩阵')
    units = doc.get('units') or {}
    if units:
        if str(units.get('length', 'um')) != 'um':
            raise ValueError('gaussian_mixture 长度单位须为 um')
        if str(units.get('momentum', 'rad/um')) != 'rad/um':
            raise ValueError('gaussian_mixture 动量单位须为 rad/um')
    weights = rows[:, -1]
    if not np.all(np.isfinite(rows)) or np.any(rows[:, 3:6] <= 0.0):
        raise ValueError('gaussian_mixture 分量须有限且三轴宽度为正')
    if np.any(weights <= 0.0):
        raise ValueError('gaussian_mixture 权重须为正')
    if abs(float(weights.sum()) - 1.0) > 1e-8:
        raise ValueError('gaussian_mixture 权重未归一化（sum=%.12g）'
                         % weights.sum())
    return dict(columns=cols, rows=rows, meta=dict(doc.get('meta') or {}))


def expand_mirror_kz(table, enabled=False):
    """Optional antithetic ``+-kz`` expansion; weights stay normalised."""
    rows = table['rows']
    if not enabled:
        return rows
    out = []
    for row in rows:
        kz = row[8]
        if abs(kz) < 1e-15:
            out.append(row.copy())
        else:
            a = row.copy(); a[-1] *= 0.5
            b = row.copy(); b[8] = -kz; b[-1] *= 0.5
            out.extend((a, b))
    return np.asarray(out, float)


def validate_spec(prep, ext, states, internal_initial=None, method='grid2'):
    """Run-spec / engine checks; returns ``(table, target_index, rows)``."""
    if method not in ('grid2', 'tn'):
        raise ValueError('prepare.kind=gaussian_mixture 只在 method=grid2/tn 实现')
    if not isinstance(prep, dict):
        raise ValueError('prepare.kind=gaussian_mixture 的配置须为 dict')
    weight_tol = float(prep.get('weight_tol', 1e-8))
    if not np.isfinite(weight_tol) or weight_tol <= 0.0:
        raise ValueError('gaussian_mixture 的 weight_tol 须为正数')
    if float(ext.get('thermal_K') or 0.0):
        raise ValueError('gaussian_mixture 已含每分量动量，不能再设 thermal_K')
    k0 = np.asarray(ext.get('k0_xyz_per_um',
                            [0.0, 0.0, ext.get('k0_per_um', 0.0)]), float)
    if k0.shape != (3,) or not np.all(np.isfinite(k0)) or np.any(k0 != 0.0):
        raise ValueError('gaussian_mixture 自带动量，k0_xyz_per_um 须缺省或为 0')
    for key in ('sigma_z_um', 'sigma_x_um', 'sigma_y_um'):
        if ext.get(key) is not None:
            raise ValueError('gaussian_mixture 的宽度来自分量表，不能另设 %s' % key)
    if method == 'grid2' and ext.get('recapture') is not None:
        # grid2 的加权账本没有把读出算进去，所以它自己拒绝。
        # tn 引擎的读数是逐轨迹算完再按权重平均的（账是闭合的），不在此列。
        raise ValueError('gaussian_mixture 当前不支持 recapture：读出未纳入加权账本，'
                         '拒绝静默给错概率')
    table = load_table(prep.get('table_file'))
    rows = expand_mirror_kz(table, bool(prep.get('mirror_kz', False)))
    total = float(rows[:, -1].sum())
    if abs(total - 1.0) > weight_tol:
        raise ValueError('gaussian_mixture 权重未归一化（sum=%.12g，容差 %g）'
                         % (total, weight_tol))
    labels = prep.get('state_labels')
    if labels is not None:
        targets = [i for i, st in enumerate(states) if st.get('label') in labels]
    else:
        if internal_initial is None or np.count_nonzero(internal_initial) != 1:
            raise ValueError('gaussian_mixture 需要唯一内态：给 state_labels '
                             '或让 dynamic.psi_single 只选中一个内态')
        targets = [int(np.flatnonzero(internal_initial)[0])]
    if len(targets) != 1:
        raise ValueError('gaussian_mixture 的 state_labels 须恰好匹配一个内态')
    return table, int(targets[0]), rows


def moments(rows):
    """Analytic moments of the mixture (independent of any grid)."""
    w = rows[:, -1]
    return dict(
        n_comp=int(len(rows)),
        weight_sum=float(w.sum()),
        centre=(rows[:, :3] * w[:, None]).sum(axis=0),
        position_variance=(w[:, None] * (rows[:, :3] ** 2 + rows[:, 3:6] ** 2)
                           ).sum(axis=0),
        momentum_variance=(w[:, None] * rows[:, 6:9] ** 2).sum(axis=0),
        weight_min=float(w.min()), weight_max=float(w.max()))


def packet_1d(axis, centre, width, k):
    """All-space-normalised 1-D Gaussian wavepacket (analytic prefactor)."""
    nrm = (2.0 * np.pi * width ** 2) ** -0.25
    return nrm * np.exp(-((axis - centre) ** 2) / (4.0 * width ** 2)) \
        * np.exp(1j * k * axis)
