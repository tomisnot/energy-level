# -*- coding: utf-8 -*-
"""Translation-invariant infinite MPS / iDMRG for two-level quantum models.

The input is deliberately **not** a Rydberg calib and not an array-shape enum:
it is a unit cell plus generic local terms.  A Rydberg cell can be converted by
``from_rydberg_cell``; the engine itself only knows the two-level site and the
operator names ``I/X/Y/Z/N/P/M``.

Spec (JSON-friendly)::

    {"cell": [{"site": 0, "pos": [0, 0]}, ...],
     "terms": [
       {"kind": "onsite", "site": 0, "op": "N", "coeff": 0.1},
       {"kind": "pair", "i": 0, "j": 1, "dx": 0,
        "op_i": "P", "op_j": "M", "coeff": 0.4},
       {"kind": "pair", "i": 0, "j": 0, "dx": 1,
        "op_i": "N", "op_j": "N", "coeff": 0.1}
     ]}

``dx`` is the unit-cell offset of ``j`` relative to ``i``; the infinite
direction is periodic by construction.  A circumference is encoded by the
intra-cell terms (present = periodic cylinder, absent = open strip).
"""
import hashlib
import json
import os
from time import perf_counter

import numpy as np

__all__ = ['validate_infinite_spec', 'infinite_model', 'idmrg_ground_state',
           'from_rydberg_cell', 'infinite_fingerprints', 'schmidt_cut']

_OP_NAMES = ('I', 'X', 'Y', 'Z', 'N', 'P', 'M', 'SX', 'SY', 'SZ')
_MAX_DX = 64


def _complex(value):
    try:
        c = complex(value)
    except Exception as exc:  # noqa: BLE001
        raise ValueError('iDMRG 系数 %r 不是复数（复杂耦合用 "a+bj" 字符串）'
                         % (value,)) from exc
    if not np.isfinite(c.real) or not np.isfinite(c.imag):
        raise ValueError('iDMRG 系数必须有限：%r' % (value,))
    return c


def validate_infinite_spec(spec):
    """结构校验并返回规范化副本；不改变物理约定。"""
    if not isinstance(spec, dict):
        raise ValueError('manybody.idmrg 须是映射')
    cell = spec.get('cell')
    terms = spec.get('terms')
    if not isinstance(cell, (list, tuple)) or not cell:
        raise ValueError('manybody.idmrg.cell 须是非空列表')
    out_cell = []
    for k, site in enumerate(cell):
        if not isinstance(site, dict):
            raise ValueError('manybody.idmrg.cell[%d] 须是映射' % k)
        out_cell.append(dict(site))
    n = len(out_cell)
    if n < 2:
        raise ValueError('iDMRG 的 TeNPy 两站点 DMRG 需要单胞至少 2 个 site；'
                         '一维链请给 2-site 单胞')
    if not isinstance(terms, (list, tuple)) or not terms:
        raise ValueError('manybody.idmrg.terms 须是非空列表')
    out_terms = []
    for k, term in enumerate(terms):
        if not isinstance(term, dict):
            raise ValueError('manybody.idmrg.terms[%d] 须是映射' % k)
        kind = str(term.get('kind') or '')
        coeff = _complex(term.get('coeff'))
        if kind == 'onsite':
            site = int(term.get('site', -1))
            if not 0 <= site < n:
                raise ValueError('terms[%d].site 越界（cell=%d）' % (k, n))
            op = str(term.get('op') or '')
            if op not in _OP_NAMES:
                raise ValueError('terms[%d].op 不支持：%r（可选 %s）'
                                 % (k, op, '/'.join(_OP_NAMES)))
            out_terms.append({'kind': 'onsite', 'site': site,
                              'op': op, 'coeff': coeff})
            continue
        if kind != 'pair':
            raise ValueError('terms[%d].kind 须为 onsite/pair，得到 %r'
                             % (k, kind))
        i, j = int(term.get('i', -1)), int(term.get('j', -1))
        dx = term.get('dx', 0)
        if isinstance(dx, bool) or int(dx) != dx or int(dx) < 0:
            raise ValueError('terms[%d].dx 须为非负整数' % k)
        dx = int(dx)
        if not (0 <= i < n and 0 <= j < n):
            raise ValueError('terms[%d].i/j 越界（cell=%d）' % (k, n))
        if dx > _MAX_DX:
            raise ValueError('terms[%d].dx=%d 超过上限 %d' % (k, dx, _MAX_DX))
        if dx == 0 and i == j:
            raise ValueError('terms[%d]: 同 site/dx=0 的 pair 请写 onsite' % k)
        op_i = str(term.get('op_i') or '')
        op_j = str(term.get('op_j') or '')
        if op_i not in _OP_NAMES or op_j not in _OP_NAMES:
            raise ValueError('terms[%d].op_i/op_j 不支持：%r/%r'
                             % (k, op_i, op_j))
        if dx == 0 and i > j:
            # Equal-cell operators on distinct sites commute. Reorder the
            # complete factors, without turning the term into its adjoint.
            i, j, op_i, op_j = j, i, op_j, op_i
        out_terms.append({'kind': 'pair', 'i': i, 'j': j, 'dx': dx,
                          'op_i': op_i, 'op_j': op_j, 'coeff': coeff})
    return {'cell': out_cell, 'terms': out_terms}


def _site(conserve=None):
    from .dmrg import two_level_site
    return two_level_site(conserve)


def _op_name(op):
    return {'N': 'Nhat', 'I': 'Id', 'X': 'SX', 'Y': 'SY', 'Z': 'SZ'}.get(op, op)


_PAULI_TERMS = {
    'I': ((1.0, 'Id'),),
    'Z': ((1.0, 'SZ'),),
    'X': ((1.0, 'P'), (1.0, 'M')),
    # P=|r><g|, M=|g><r|; sigma_y = i(P-M)
    'Y': ((1.0j, 'P'), (-1.0j, 'M')),
}


def _pauli_expectation(psi, specs, *, charge_sector=None):
    """Evaluate arbitrary in-cell Pauli strings on a TeNPy infinite MPS.

    X/Y are expanded into P/M (the two charge-changing halves); with a fixed
    Sz sector only combinations with net ΔN=0 contribute.  This avoids adding
    non-charge-conserving SX/SY operators to a conserved site.
    """
    from itertools import product
    from .observables import normalize_pauli_strings
    specs = normalize_pauli_strings(specs, n_atoms=psi.L) or []
    values, labels = [], []
    for spec in specs:
        choices = [_PAULI_TERMS[axis.upper()] for _site, axis in spec['terms']]
        total = 0.0j
        for combo in product(*choices):
            coeff = 1.0 + 0.0j
            ops = []
            net = 0
            for (site, _axis), (c, op) in zip(spec['terms'], combo):
                coeff *= c
                if op == 'P':
                    net += 1
                elif op == 'M':
                    net -= 1
                ops.append((op, int(site)))
            if charge_sector is not None and net != 0:
                continue
            total += coeff * psi.expectation_value_term(ops)
        values.append(total)
        labels.append(spec['label'])
    return values, labels


def infinite_model(spec, *, charge_sector=None, mps_dtype='complex', mpo_method='exact_sparse'):
    """Build a TeNPy infinite ``Lattice`` MPO from a cell + generic terms."""
    _require_tenpy()
    spec = validate_infinite_spec(spec)
    n = len(spec['cell'])
    conserve = 'Sz' if charge_sector is not None else None
    if conserve is not None:
        # Conserved-sector admissibility is a property of the **whole term**,
        # not of each operator in isolation.  P_i M_j (and M_i P_j) move one
        # excitation from j to i and therefore conserve total N even though a
        # single P or M does not.
        delta_n = {'I': 0, 'N': 0, 'Z': 0, 'SZ': 0,
                   'P': 1, 'M': -1}
        bad = []
        for t in spec['terms']:
            if t['kind'] == 'onsite':
                if delta_n.get(t['op']) != 0:
                    bad.append(t)
            else:
                di = delta_n.get(t['op_i'])
                dj = delta_n.get(t['op_j'])
                if di is None or dj is None or di + dj != 0:
                    bad.append(t)
        if bad:
            raise ValueError(
                'charge_sector 下这些项的净 ΔN≠0：%s；'
                '允许 N/Z/I 及 P_i M_j（总激发数守恒），'
                'X/Y/SX/SY 或 P_i P_j/M_i M_j 请去掉扇区'
                % [t.get('op') or (t.get('op_i'), t.get('op_j'))
                   for t in bad[:6]])
    site = _site(conserve)
    from tenpy.models.model import CouplingMPOModel, MPOModel
    from tenpy.models.lattice import Lattice
    if mpo_method == 'exact_sparse':
        from .idmrg_mpo import compile_two_body_mpo
        lat = Lattice([1], [site] * n, bc='periodic', bc_MPS='infinite')
        mpo, diagnostics = compile_two_body_mpo(spec, lat.mps_sites(),
                                               mps_unit_cell_width=lat.mps_unit_cell_width)
        model = MPOModel(lat, mpo)
        model.el_mpo_diagnostics = diagnostics
        return model
    if mpo_method != 'tenpy':
        raise ValueError("mpo_method 只允许 tenpy 或 exact_sparse")
    class _InfiniteCluster(CouplingMPOModel):
        def init_sites(self, params):
            return [site] * n

        def init_lattice(self, params):
            return Lattice([1], [site] * n, bc='periodic',
                           bc_MPS='infinite')

        def init_terms(self, params):
            for t in spec['terms']:
                if t['kind'] == 'onsite':
                    self.add_onsite(t['coeff'], t['site'], _op_name(t['op']))
                else:
                    self.add_coupling(t['coeff'], t['i'], _op_name(t['op_i']),
                                      t['j'], _op_name(t['op_j']), t['dx'])

    model = _InfiniteCluster(dict())
    return model


def _require_tenpy():
    try:
        import importlib
        importlib.import_module('tenpy')
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError('iDMRG 需要 TeNPy（pip install physics-tenpy）') from exc


def from_rydberg_cell(cell, pairs):
    """Convenience adapter: Rydberg-like cell + V/J/A/Omega/delta → generic terms.

    ``pairs`` entries use ``i,j,dx,V,J,A``; an optional integer ``winding``
    gives the exchange phase exp(+i winding phi) for a later flux path.
    Onsite uses atom ``Omega_mhz`` and ``delta_mhz``.
    """
    terms = []
    for k, atom in enumerate(cell):
        if atom.get('Omega_mhz'):
            om = complex(atom.get('Omega_mhz', 0.0)) * np.exp(
                1j * float(atom.get('Omega_phase_rad', 0.0)))
            terms.append({'kind': 'onsite', 'site': k, 'op': 'P',
                          'coeff': om / 2.0})
            terms.append({'kind': 'onsite', 'site': k, 'op': 'M',
                          'coeff': np.conj(om) / 2.0})
        de = float(atom.get('delta_mhz', 0.0))
        if de:
            terms.append({'kind': 'onsite', 'site': k, 'op': 'N',
                          'coeff': de})
    for p in pairs:
        i, j, dx = int(p['i']), int(p['j']), int(p.get('dx', 0))
        if p.get('V'):
            terms.append({'kind': 'pair', 'i': i, 'j': j, 'dx': dx,
                          'op_i': 'N', 'op_j': 'N', 'coeff': complex(p['V'])})
        if p.get('J'):
            jc = complex(p['J'])
            w = p.get('winding')
            if w is not None and (isinstance(w, (bool, np.bool_)) or int(w) != w):
                raise ValueError('交换键 winding 须为整数')
            terms.append({'kind': 'pair', 'i': i, 'j': j, 'dx': dx,
                          'op_i': 'P', 'op_j': 'M', 'coeff': jc,
                          **({'winding': int(w)} if w is not None else {})})
            terms.append({'kind': 'pair', 'i': i, 'j': j, 'dx': dx,
                          'op_i': 'M', 'op_j': 'P', 'coeff': np.conj(jc),
                          **({'winding': -int(w)} if w is not None else {})})
        if p.get('A'):
            ac = complex(p['A'])
            terms.append({'kind': 'pair', 'i': i, 'j': j, 'dx': dx,
                          'op_i': 'P', 'op_j': 'P', 'coeff': ac})
            terms.append({'kind': 'pair', 'i': i, 'j': j, 'dx': dx,
                          'op_i': 'M', 'op_j': 'M', 'coeff': np.conj(ac)})
    return {'cell': [dict(a) for a in cell], 'terms': terms}


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                     separators=(',', ':')).encode()).hexdigest()


def _space_metadata(cell, charge_sector):
    # Coordinates can change during a hot start when stable IDs are supplied.
    identities = []
    for i, site in enumerate(cell):
        identity = next((site[key] for key in ('site_id', 'id', 'site') if key in site), None)
        identities.append(['id', identity] if identity is not None else
                          ['position', list(site['pos'])] if 'pos' in site else ['index', i])
    if len({_digest(identity) for identity in identities}) != len(identities):
        raise ValueError('iDMRG 单胞的站点身份必须唯一')
    return dict(cell=identities, bc='infinite', local_basis=['g', 'r'],
                order=list(range(len(cell))), charge_sector=charge_sector,
                charge_convention='N=(1-q)/2' if charge_sector is not None else None)


def infinite_fingerprints(spec, charge_sector=None):
    """Identity of the repeated Hilbert space and of its numerical Hamiltonian."""
    spec = validate_infinite_spec(spec)
    space = _digest(_space_metadata(spec['cell'], charge_sector))
    totals = {}
    for term in spec['terms']:
        key = ((term['kind'], term['site'], term['op']) if term['kind'] == 'onsite' else
               (term['kind'], term['i'], term['j'], term['dx'], term['op_i'], term['op_j']))
        totals[key] = totals.get(key, 0j) + term['coeff']
    hamiltonian = [[*key, c.real or 0., c.imag or 0.] for key, c in sorted(totals.items()) if c]
    return space, _digest([space, hamiltonian])


def validate_infinite_state(state, *, space=None, hamiltonian=None):
    from tenpy import __version__
    from tenpy.networks.mps import MPS

    if (not isinstance(state, dict) or state.get('kind') != 'infinite_mps'
            or state.get('backend') != 'tenpy' or state.get('version') != 1):
        raise ValueError('iDMRG 需要 kind=infinite_mps 的 TeNPy v1 状态；有限 MPS 不可接续')
    if state.get('backend_version') != __version__:
        raise ValueError('无限 MPS checkpoint 的 TeNPy 版本与当前环境不一致')
    meta, psi = state.get('space'), state.get('psi')
    if (not isinstance(meta, dict) or _digest(meta) != state.get('space_id')
            or not isinstance(psi, MPS) or psi.bc != 'infinite'
            or psi.L != len(meta.get('cell', ())) or meta.get('local_basis') != ['g', 'r']
            or meta.get('order') != list(range(psi.L)) or state.get('order') != meta['order']
            or state.get('charge_sector') != meta.get('charge_sector')
            or not np.isclose(psi.norm, 1., rtol=0., atol=1e-8)):
        raise ValueError('无限 MPS 的重复胞、站点顺序或局部基元数据无效')
    if space is not None and state['space_id'] != space:
        raise ValueError('无限 MPS 的站点身份、单胞顺序、局部基或守恒荷不匹配')
    if hamiltonian is not None and state.get('hamiltonian_id') != hamiltonian:
        raise ValueError('恢复 iDMRG 时 Hamiltonian 必须一致；改系数请用热启动')
    sector = meta.get('charge_sector')
    reference = _site('Sz' if sector is not None else None)
    for site in psi.sites:
        if (site.dim != 2 or site.leg.chinfo != reference.leg.chinfo
                or not np.array_equal(site.leg.to_qflat(), reference.leg.to_qflat())
                or not np.array_equal(site.get_op('Nhat').to_ndarray(),
                                      reference.get_op('Nhat').to_ndarray())):
            raise ValueError('无限 MPS 的局部基或守恒荷约定与 EL 不匹配')
    if sector is not None and abs(float(np.sum(psi.expectation_value('Nhat'))) - sector) > 1e-8:
        raise ValueError('无限 MPS 的每胞物理激发数与 charge_sector 不符')
    return psi


def schmidt_cut(state, cut=0):
    """Left-of-site Schmidt probabilities in the native charge convention."""
    psi = state['psi'] if isinstance(state, dict) else state
    if psi.bc != 'infinite' or isinstance(cut, bool) or int(cut) != cut or not 0 <= cut < psi.L:
        raise ValueError('Schmidt 切口须为无限 MPS 单胞内站点左侧的整数编号')
    cut = int(cut)
    S = np.asarray(psi.get_SL(cut))
    if S.ndim != 1:
        raise ValueError('Schmidt 谱需要处于正则形式的无限 MPS')
    weights = np.abs(S)**2
    total = float(weights.sum())
    if not np.isfinite(total) or abs(total - 1) > 1e-8:
        raise ValueError('Schmidt 权重未归一；请先检查无限转移矩阵')
    weights /= total
    out = dict(cut=cut, side='left', values=S, weights=weights, chi=len(S),
               entropy=float(-np.dot(weights[weights > 0], np.log(weights[weights > 0]))))
    leg = psi.get_B(cut, form=None).get_leg('vL')
    if leg.chinfo.qnumber == 0:
        return out
    # Derive the physical unit from the site's operator and actual TeNPy basis.
    site = psi.sites[cut]
    q = site.leg.to_qflat()[:, 0]
    occupations = np.diag(site.get_op('Nhat').to_ndarray()).real
    g, r = np.argsort(occupations)
    if leg.chinfo.qnumber != 1 or sorted(occupations) != [0., 1.] or q[g] == q[r]:
        raise ValueError('该站点未定义 EL 的单分量物理激发荷')
    charges = leg.to_qflat()[:, 0]
    grouped = {int(label): float(weights[charges == label].sum()) for label in np.unique(charges)}
    return dict(out, charges=charges, charge_weights=grouped,
                charge_spectrum=sorted(grouped.items()), q_mean=float(charges @ weights),
                excitation_per_charge=1. / int(q[r] - q[g]), excitation_unit='excitation')


def _lowest_local_block(effective, guess):
    """Lowest vector only, in the same charge block as TeNPy's ED_block."""
    from scipy.linalg import eigh
    from tenpy.linalg import np_conserved as npc

    fused = guess.combine_legs(effective.acts_on, qconj=+1)
    hamiltonian = effective.to_matrix()
    qi = fused.legs[0].get_qindex_of_charges(fused.qtotal)
    block = hamiltonian.get_block(np.array([qi, qi], np.intp))
    if block is None:
        return 0., guess, -1, 0.
    energies, vectors = eigh(block, subset_by_index=[0, 0], check_finite=False)
    theta = fused.zeros_like()
    theta.dtype = np.promote_types(block.dtype, guess.dtype)
    theta.get_block(np.array([qi], np.intp), insert=True)[:] = vectors[:, 0]
    theta = theta.split_legs([0]).iset_leg_labels(effective.acts_on)
    change = 1. - abs(npc.inner(guess, theta, 'labels', do_conj=True))
    return float(energies[0]), theta, -1, change


def idmrg_solver_options(value):
    allowed = {'diag_method', 'mpo_method', 'check_every', 'environment_sweeps',
               'initial_environment', 'energy_tol', 'entropy_tol', 'verify_energy',
               'mixer_params', 'stationarity_frac'}
    if value is None:
        return {}
    if not isinstance(value, dict) or value.keys() - allowed:
        raise ValueError('iDMRG solver_options 的可选字段：' + ', '.join(sorted(allowed)))
    return dict(value)


def idmrg_ground_state(spec, *, charge_sector=None, chi_max=128,
                       truncerr=1e-10, max_sweeps=20, mixer=True,
                       mps_dtype='complex', progress_arr=None,
                       pauli_strings=None, psi0=None, return_state=False,
                       psi0_checkpoint=None, checkpoint_out=None, resume=False,
                       cut=None, cancel=None, min_sweeps=2, diag_method='auto',
                       mpo_method='exact_sparse', check_every=None, environment_sweeps=None,
                       initial_environment='auto', energy_tol=None, entropy_tol=None,
                       verify_energy=False, mixer_params=None, stationarity_frac=1e-2):
    """Run TeNPy infinite two-site DMRG; return bulk observables per unit cell."""
    started = perf_counter()
    _require_tenpy()
    spec = validate_infinite_spec(spec)
    n = len(spec['cell'])
    if charge_sector is not None:
        if isinstance(charge_sector, bool) or int(charge_sector) != charge_sector:
            raise ValueError('charge_sector 必须是整数')
        charge_sector = int(charge_sector)
        if not 0 <= charge_sector <= n:
            raise ValueError('charge_sector 越界（cell=%d）' % n)
    if diag_method == 'auto':
        diag_method = 'lowest_block' if charge_sector is not None and chi_max <= 16 else 'default'
    cuda_methods = ('cuda_lanczos', 'cuda_lanczos_mixed')
    if diag_method not in ('default', 'lanczos', 'ED_block', 'lowest_block', *cuda_methods):
        raise ValueError('diag_method 只允许 auto、default、lanczos、ED_block、lowest_block、'
                         'cuda_lanczos 或 cuda_lanczos_mixed')
    cuda_device = None
    mixed_cuda = diag_method == 'cuda_lanczos_mixed'
    if diag_method in cuda_methods:
        if charge_sector is None:
            raise ValueError(f'{diag_method} 需要指定 U(1) charge_sector')
        try:
            from .idmrg_cuda import cuda_local_ground_state, mixed_local_ground_state, require_cuda_device
        except ModuleNotFoundError as exc:
            if exc.name != 'torch':
                raise
            raise RuntimeError(f'{diag_method} 需要 CUDA 版 PyTorch') from exc
        cuda_device = require_cuda_device(diag_method)
    if initial_environment not in ('auto', 'iterative', 'transfer', 'finite'):
        raise ValueError("initial_environment 只允许 auto、iterative、transfer 或 finite")
    if not isinstance(mixer, bool) and mixer not in ('DensityMatrixMixer', 'SubspaceExpansion'):
        raise ValueError('mixer 须为布尔值、DensityMatrixMixer 或 SubspaceExpansion')
    for name, value, lower in (('max_sweeps', max_sweeps, 1), ('min_sweeps', min_sweeps, 0),
                               ('check_every', check_every, 1), ('environment_sweeps', environment_sweeps, 0)):
        if value is not None and (isinstance(value, bool) or int(value) != value or value < lower):
            raise ValueError(f'{name} 须为不小于 {lower} 的整数')
    if stationarity_frac is not None:
        if (isinstance(stationarity_frac, bool) or not np.isfinite(float(stationarity_frac))
                or float(stationarity_frac) < 0):
            raise ValueError('stationarity_frac 须为不小于 0 的有限数（0 = 关闭新的驻点判据）')
        stationarity_frac = float(stationarity_frac)
    max_sweeps, min_sweeps = int(max_sweeps), int(min_sweeps)
    check_every = None if check_every is None else int(check_every)
    before_model = perf_counter()
    model = infinite_model(spec, charge_sector=charge_sector, mps_dtype=mps_dtype,
                           mpo_method=mpo_method)
    model_seconds = perf_counter() - before_model
    from tenpy.networks.mps import MPS
    from tenpy.algorithms.dmrg import TwoSiteDMRGEngine
    from tenpy.tools.optimization import temporary_level
    from tenpy import __version__
    from .idmrg_local import cpu_local_ground_state
    from .runtime import blas_thread_limit, check_cancel, report_progress
    from .state import checkpoint_path, load_state_checkpoint, product_vectors, save_state_checkpoint
    check_cancel(progress_arr, cancel)
    space = _space_metadata(spec['cell'], charge_sector)
    space_id, hamiltonian_id = infinite_fingerprints(spec, charge_sector)
    if psi0 is not None and psi0_checkpoint is not None:
        raise ValueError('psi0 与 psi0_checkpoint 互斥')
    if checkpoint_out is not None:
        checkpoint_path(checkpoint_out, for_write=True)
    if psi0_checkpoint is not None:
        psi0 = load_state_checkpoint(psi0_checkpoint)
    warm = isinstance(psi0, dict) and psi0.get('kind') in ('mps', 'infinite_mps')
    if resume and not warm:
        raise ValueError('恢复 iDMRG 需要原生无限 MPS 或对应 checkpoint')
    if warm:
        psi = validate_infinite_state(psi0, space=space_id,
                                      hamiltonian=hamiltonian_id if resume else None).copy()
    else:
        if psi0 is None:
            psi0 = ('r' * charge_sector + 'g' * (n - charge_sector)
                    if charge_sector is not None else 'g' * n)
        vectors = product_vectors(psi0, n)
        if vectors is None:
            raise ValueError('iDMRG 初态用 g/r 乘积态或原生无限 MPS')
        if charge_sector is not None:
            if any(np.count_nonzero(v) != 1 for v in vectors):
                raise ValueError('守恒 iDMRG 的乘积初态必须逐站点定荷')
            if sum(int(np.argmax(abs(v))) for v in vectors) != charge_sector:
                raise ValueError('乘积初态的激发数与 charge_sector 不符')
        psi = MPS.from_product_state(model.lat.mps_sites(), vectors, bc='infinite',
                                     unit_cell_width=n, dtype=complex)

    if initial_environment == 'auto':
        # Transfer-matrix initialisation is exact for an infinite MPS and does not
        # depend on the bond dimension: measured on nc=6/96um/chi=48 it costs 24 s
        # instead of 73 s for the iterative sweep-in, with the same energy to 1e-10.
        initial_environment = ('transfer' if charge_sector is not None
                               and mpo_method == 'exact_sparse' else 'iterative')

    optimized_times, environment_times = [], []
    cuda_times = []
    mixed_accepted = 0
    stationarity = {'hits': 0}

    class CancellableDMRG(TwoSiteDMRGEngine):
        def sweep(self, optimize=True, **kwargs):
            check_cancel(progress_arr, cancel)
            before = perf_counter()
            if optimize:
                self.el_last_sweep_used_mixer = self.mixer is not None
            result = super().sweep(optimize=optimize, **kwargs)
            (optimized_times if optimize else environment_times).append(perf_counter() - before)
            if optimize:
                report_progress(progress_arr, min(.99, self.sweeps / max(1, max_sweeps)))
            return result

        def el_stationarity(self):
            """Stationarity of the energy *density* against the truncation noise floor.

            TeNPy compares ``|Delta_E|`` with ``max(|E|, 1)``.  For an energy
            density (``|E| ~ 0.3``) that makes the threshold an absolute 1e-8,
            which a truncated two-site sweep cannot reach: every SVD discards
            weight ``w``, what it discards is re-grown by the next update, and
            the sweep map therefore has a limit cycle whose energy amplitude is
            a small fraction of the truncation energy ``E_trunc`` (measured on
            nc=6/96um/chi=48: ``w = 1.8e-4``, ``E_trunc = 1.1e-3``,
            ``|Delta E| = 3e-6`` forever, fidelity per sweep 1-5e-6).
            Comparing consecutive *check windows* (whose energy is already a
            window mean) against ``E_trunc`` keeps the test meaningful and makes
            it reachable at any chi: the tolerance shrinks with the discarded
            weight, so a poorly converged state still fails.  The entropy gets
            the same treatment: a component of weight ``w`` can move the entropy
            by O(sqrt(w)).  ``stationarity_frac=0`` restores TeNPy's absolute
            test for callers that want the old verdict.
            """
            # Each entry of sweep_stats['E'] already averages one check window
            # (TeNPy divides Delta_E by N_sweeps_check), so compare neighbours.
            E = self.sweep_stats['E']
            S = self.sweep_stats['S']
            E_trunc = self.sweep_stats['max_E_trunc'][-1]
            trunc = self.sweep_stats['max_trunc_err'][-1]
            detail = dict(window=int(self.N_sweeps_check), windows=len(E),
                          energy_drift=None, energy_tol=None,
                          entropy_drift=None, entropy_tol=None,
                          trunc_err=float(trunc), trunc_energy=None)
            if len(E) < 2 or not np.isfinite(E_trunc):
                return False, detail
            now, before = float(E[-1]), float(E[-2])
            S_now, S_before = float(S[-1]), float(S[-2])
            max_E_err = self.options.get('max_E_err', 1.0e-8, 'real')
            max_S_err = self.options.get('max_S_err', 1.0e-5, 'real')
            energy_tol = max(max_E_err * abs(now), stationarity_frac * float(E_trunc))
            entropy_tol = max(max_S_err * max(abs(S_now), 1.),
                              float(np.sqrt(max(0., trunc))))
            detail.update(trunc_energy=float(E_trunc), energy_drift=now - before,
                          energy_tol=energy_tol, entropy_drift=S_now - S_before,
                          entropy_tol=entropy_tol, energy_now=now)
            ok = (abs(now - before) < energy_tol and abs(S_now - S_before) < entropy_tol)
            return ok, detail

        def is_converged(self):
            if stationarity_frac is None or stationarity_frac <= 0.:
                return super().is_converged()
            # Memoise per sweep count: the caller may ask again after the run and
            # must not get a second vote from the same window.
            key = int(self.sweeps)
            if stationarity.get('key') == key:
                return stationarity['value']
            ok, detail = self.el_stationarity()
            stationarity['hits'] = stationarity['hits'] + 1 if ok else 0
            # TeNPy's own test stays active: if it fires, the density is stationary
            # far below the truncation floor and there is nothing left to win.
            value = bool(stationarity['hits'] >= 2 or super().is_converged())
            stationarity.update(key=key, value=value, detail=detail)
            return value

        def diag(self, theta_guess):
            nonlocal mixed_accepted
            if (diag_method == 'lowest_block' or mixed_cuda) and self.eff_H.N <= 1024:
                return _lowest_local_block(self.eff_H, theta_guess)
            if cuda_device is not None and self.eff_H.N >= self.options.get('max_N_for_ED', 400, int):
                check_cancel(progress_arr, cancel)
                before = perf_counter()
                if mixed_cuda:
                    result, accepted = mixed_local_ground_state(
                        self.eff_H, theta_guess, self.lanczos_params, cuda_device)
                    mixed_accepted += int(accepted)
                else:
                    result = cuda_local_ground_state(self.eff_H, theta_guess, self.lanczos_params, cuda_device)
                cuda_times.append(perf_counter() - before)
                return result
            if (charge_sector is not None and self.eff_H.N > 1024
                    and diag_method in ('default', 'lowest_block')):
                return cpu_local_ground_state(self.eff_H, theta_guess, self.lanczos_params)
            return super().diag(theta_guess)

        def run_iteration(self):
            if check_every is None:
                return super().run_iteration()
            # TeNPy otherwise performs an entire block even at the final cap.
            interval = self.N_sweeps_check
            self.N_sweeps_check = min(interval, max_sweeps - self.sweeps)
            try:
                return super().run_iteration()
            finally:
                self.N_sweeps_check = interval

        def stopping_criterion(self, iteration_start_time):
            if check_every is not None and self.sweeps >= max_sweeps:
                return True
            return super().stopping_criterion(iteration_start_time)

    opts = dict(max_sweeps=int(max_sweeps), min_sweeps=int(min_sweeps), mixer=mixer,
                combine=True, diag_method='default' if diag_method in ('lowest_block', *cuda_methods) else diag_method,
                # EL finalizes the output MPS once after the engine's mixer cleanup.
                norm_tol=None,
                trunc_params=dict(chi_max=int(chi_max),
                                  trunc_cut=float(truncerr)))
    if mixer_params is not None:
        if (not isinstance(mixer_params, dict)
                or mixer_params.keys() - {'amplitude', 'decay', 'disable_after'}):
            raise ValueError('mixer_params 只允许 amplitude、decay、disable_after')
        if mixer:
            opts['mixer_params'] = dict(mixer_params)
    for name, value in (('N_sweeps_check', check_every), ('update_env', environment_sweeps)):
        if value is not None:
            opts[name] = int(value)
    if check_every is not None and environment_sweeps is None:
        opts['update_env'] = check_every // 2
    for name, value in (('max_E_err', energy_tol), ('max_S_err', entropy_tol)):
        if value is not None:
            if isinstance(value, bool) or not np.isfinite(float(value)) or float(value) <= 0:
                raise ValueError(f'{name} 须为有限正数')
            opts[name] = float(value)
    env_options = ({'force_init_method': 'TM'} if initial_environment == 'transfer' else
                   {'start_env_sites': max(2*n, model.H_MPO.max_range or n)}
                   if initial_environment == 'finite' else {})
    try:
        opt_level = int(os.environ.get('EL_DMRG_OPT_LEVEL', '2'))
    except ValueError:
        opt_level = 2
    blas_default = 1 if chi_max <= 32 else None
    with temporary_level(opt_level), blas_thread_limit(default=blas_default):
        before_engine = perf_counter()
        eng = CancellableDMRG(psi, model, opts, resume_data={'init_env_data': env_options})
        eng.options.touch('norm_tol')  # TeNPy skips this option when the mixer is still active.
        env_init_seconds = perf_counter() - before_engine
        before_run = perf_counter()
        E, psi = eng.run()
        dmrg_seconds = perf_counter() - before_run
        from .idmrg_measure import finalize_infinite_mps
        before_measurements = perf_counter()
        psi, canonical_error, transfer_error, xi = finalize_infinite_mps(psi)
    pauli_vals, pauli_labels = _pauli_expectation(
        psi, pauli_strings, charge_sector=charge_sector) if pauli_strings else ([], [])
    n_atom = np.asarray(psi.expectation_value('Nhat'), dtype=float).reshape(-1)
    S = np.asarray(psi.entanglement_entropy(), dtype=float).reshape(-1)
    if len(S) == 0:
        S = np.zeros(n)
    # Environment-only sweeps reset trunc_err_list, so use the saved optimizing sweep.
    terr = float(eng.sweep_stats['max_trunc_err'][-1])
    E = float(E)
    growth_energy = E
    if verify_energy or initial_environment == 'finite':
        with blas_thread_limit(default=blas_default):
            observed = complex(model.H_MPO.expectation_value(psi))
        if not np.isfinite(observed) or abs(observed.imag) > 1e-8:
            raise ValueError('iDMRG 状态的 MPO 能量密度非有限或非实数')
        E = observed.real
    energies = eng.sweep_stats.get('E', [])
    delta_E = float(abs(energies[-1] - energies[-2])) if len(energies) >= 2 else None
    converged = bool(eng.is_converged() and not eng.el_last_sweep_used_mixer)
    stationarity_detail = stationarity.get('detail')
    if stationarity_detail is not None:
        stationarity_detail = {'criterion': 'energy_density_stationary',
                               'stationarity_frac': stationarity_frac,
                               'hits_required': 2,
                               **{key: (float(value) if isinstance(value, (int, float, np.floating))
                                       else value) for key, value in stationarity_detail.items()}}
    if charge_sector is not None and abs(float(n_atom.sum()) - charge_sector) > 1e-8:
        raise ValueError('iDMRG 最终占据 %.6f 与 charge_sector=%d 不一致'
                         % (float(n_atom.sum()), charge_sector))
    result = {
        'want': 'gs', 'backend': 'tenpy-idmrg', 'infinite': True,
        'n_atoms': n, 'n_sites': None, 'unit_cell_size': n,
        'E_per_site': E, 'E_per_cell': E * n,
        'n_atom': n_atom, 'S_per_bond': float(np.mean(S)),
        'entanglement_entropy': S, 'corr_length': xi,
        'chi': int(max(psi.chi)) if len(psi.chi) else 1,
        'trunc_err': terr, 'sweeps': int(eng.sweeps),
        'solver_converged': converged,
        'charge_sector': charge_sector,
        **({'pauli_strings': np.asarray(pauli_vals, complex),
            'pauli_string_labels': pauli_labels} if pauli_strings else {}),
        'error_report': {'solver_converged': converged,
                         'sweeps': int(eng.sweeps), 'trunc_err': terr,
                         'last_energy_change_per_site': delta_E,
                         'last_energy_change_per_sweep': (float(eng.sweep_stats['Delta_E'][-1])
                                                          if len(energies) >= 2 else None),
                         'energy_estimator': 'mpo_expectation' if verify_energy or initial_environment == 'finite' else 'sweep_growth',
                         'growth_energy_per_site': growth_energy,
                         'last_entropy_change_per_sweep': float(eng.sweep_stats['Delta_S'][-1]),
                         'last_sweep_used_mixer': eng.el_last_sweep_used_mixer,
                         'convergence': stationarity_detail,
                         'canonical_error': canonical_error, 'transfer_error': transfer_error,
                         'warm_started': warm},
    }
    if cut is not None:
        result['schmidt'] = schmidt_cut(psi, cut)
    result['performance'] = dict(
        mpo_build_seconds=model_seconds, environment_init_seconds=env_init_seconds,
        dmrg_seconds=dmrg_seconds, optimized_sweep_seconds=float(sum(optimized_times)),
        median_seconds_per_sweep=float(np.median(optimized_times)) if optimized_times else None,
        environment_sweep_seconds=float(sum(environment_times)),
        environment_sweeps=len(environment_times), measurement_seconds=perf_counter()-before_measurements,
        total_seconds=perf_counter()-started,
        mpo_bond_dimension=max(map(int, model.H_MPO.chi)), diag_method=diag_method,
        mpo_method=mpo_method, initial_environment=initial_environment,
        **getattr(model, 'el_mpo_diagnostics', {}))
    if cuda_device is not None:
        result['performance'].update(cuda_device=str(cuda_device), cuda_local_updates=len(cuda_times),
                                     cuda_local_seconds=sum(cuda_times))
    if mixed_cuda:
        result['performance'].update(cuda_mixed_accepted=mixed_accepted,
                                     cuda_mixed_fallbacks=len(cuda_times) - mixed_accepted)
    if return_state or checkpoint_out is not None:
        state = dict(kind='infinite_mps', backend='tenpy', version=1,
                     backend_version=__version__, psi=psi, space=space, space_id=space_id,
                     hamiltonian_id=hamiltonian_id, order=space['order'], charge_sector=charge_sector,
                     normalization=dict(canonical_error=canonical_error, transfer_error=transfer_error))
        if return_state:
            result['state'] = state
        if checkpoint_out is not None:
            result['error_report']['checkpoint'] = save_state_checkpoint(state, checkpoint_out)
    return result
