"""Independent matrix and ARC comparisons for oriented periodic image bonds."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from checks.checklib import Checker
from src.core.manybody.assemble import build_H_sparse
from src.core.manybody.calib_build import from_positions
from src.core.manybody.dmrg import cluster_full_hamiltonian, terms_from_calib
from src.core.manybody.idmrg import from_rydberg_cell, infinite_model, validate_infinite_spec
from src.core.manybody.matrix_free import hamiltonian_linear_operator, number_sector_basis
from src.core.manybody.periodic_geometry import (
    evaluate_bonds, finite_calib, infinite_flux_spec, infinite_spec, periodic_bonds,
)
from src.core.manybody.topology import twist_pairs


C = Checker('manybody_periodic_geometry')
N = np.diag([0., 1.])
P = np.array([[0., 0.], [1., 0.]])
M = P.T
POS = np.array([(0., 0., 0.), (.75, .25, .25)])
PERIODS = np.array([(1.5, 0., 0.), (.5, 1., .5)])
ATOMS = [dict(pos=p.tolist(), label=k, delta_mhz=(k + 1) / 8)
         for k, p in enumerate(POS)]
# Hand-listed images of site 1 around site 0 within 1.5 µm.
SHIFTS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 0)]
AREA = [(0, 1, w) for w in SHIFTS]
AXIAL_SELF = [(k, k, w) for k in range(2) for w in ((1, -1), (1, 0))]


def _op(n, entries):
    result = np.array([[1.]])
    for k in range(n):
        result = np.kron(result, entries.get(k, np.eye(2)))
    return result


def _mpo_open_segment(model, cells):
    """Contract existing MPO tensors with their designated open boundary legs."""
    mpo = model.H_MPO
    partial = np.eye(mpo.get_W(0).shape[0])[mpo.get_IdL(0)].reshape(1, 1, -1)
    end = mpo.L * cells
    for k in range(end):
        w = mpo.get_W(k).transpose(['wL', 'wR', 'p', 'p*']).to_ndarray()
        dim = 2 * partial.shape[0]
        partial = np.einsum('abx,xycd->acbdy', partial, w).reshape(dim, dim, -1)
    return partial[:, :, mpo.get_IdR(end - 1)]


def _kernel(a, b, displacement):
    x, y, z = displacement
    return dict(V=(1 + a['label'] + b['label']) / 17 + x*x/13,
                J=x*x + .4*z*z + 1j * (x*y + .5*y*z))


def _dense(records, theta, cells=1, axial=False):
    n = 2 * cells
    out = np.zeros((2**n, 2**n), complex)
    for cell in range(cells):
        for k, atom in enumerate(ATOMS):
            out += atom['delta_mhz'] * _op(n, {2*cell + k: N})
        for i, j, w in records:
            j_cell = cell + (w[0] if axial else 0)
            if not 0 <= j_cell < cells:
                continue
            d = POS[j] - POS[i] + w @ PERIODS
            # Independent scalar coefficients and explicit operator products.
            x, y, z = d
            p = complex(x*x + .4*z*z, x*y + .5*y*z) * np.exp(1j*(w[0]*theta[0] + w[1]*theta[1]))
            v = (1 + i + j) / 17 + x*x/13
            left, right = cell*2 + i, j_cell*2 + j
            out += v * _op(n, {left: N, right: N})
            out += p * _op(n, {left: P, right: M}) + p.conj() * _op(n, {left: M, right: P})
    return out


def _csr(calib):
    return build_H_sparse(calib, delta=[a['delta_mhz'] for a in calib['atoms']]).toarray()


def _check_orientation():
    c = .3 + .7j
    spec = dict(cell=ATOMS, terms=[
        dict(kind='pair', i=1, j=0, dx=0, op_i='P', op_j='M', coeff=c),
        dict(kind='pair', i=0, j=1, dx=0, op_i='P', op_j='M', coeff=c.conjugate()),
    ])
    first = validate_infinite_spec(spec)['terms'][0]
    model = infinite_model(spec)
    reference = c*np.kron(M, P) + c.conjugate()*np.kron(P, M)
    # No density/delta offset for this check; isolate the adapter's additive H.c.
    automatic = from_rydberg_cell([dict(pos=p) for p in POS], [dict(i=1, j=0, J=c)])
    C.group('倒序复键交换完整 (站点, 算符)，显式与自动共轭逐元一致', [
        ('规范化保持 c', (first['i'], first['op_i'], first['j'], first['op_j'], first['coeff'])
         == (0, 'M', 1, 'P', c)),
        ('无限 MPO 的单胞投影', np.allclose(_mpo_open_segment(model, 1), reference, atol=1e-14)),
        ('自动 H.c. 只生成一次', np.allclose(_mpo_open_segment(infinite_model(automatic), 1), reference)),
        ('能区分整体共轭', not np.allclose(reference, reference.conj())),
    ])


def _check_finite():
    theta = np.array([.37, -.81])
    weighted = evaluate_bonds(ATOMS, periodic_bonds(POS, PERIODS, cutoff_um=1.5), _kernel)
    records = [(b.image.i, b.image.j, b.image.shift) for b in weighted]
    target = _dense(AREA, theta)
    calib = finite_calib(ATOMS, weighted, theta=theta)
    h = _csr(calib)
    delta = [a['delta_mhz'] for a in ATOMS]
    basis = number_sector_basis(2, 1)
    linear = hamiltonian_linear_operator(calib, delta=delta, basis_indices=basis)
    _, onsite, couplings, _ = terms_from_calib(calib, delta=delta, order=[0, 1])
    mpo, _ = cluster_full_hamiltonian(onsite, couplings)
    translated = POS.copy()
    k = np.array([2, -5])
    translated[1] += k @ PERIODS
    relocated_atoms = [dict(a, pos=p) for a, p in zip(ATOMS, translated)]
    shifted = evaluate_bonds(relocated_atoms, periodic_bonds(translated, PERIODS, cutoff_um=1.5), _kernel)
    relocated = _csr(finite_calib(relocated_atoms, shifted, theta=theta))
    u = np.diag(np.exp(1j * np.array([0., k @ theta, 0., k @ theta])))
    individual = [dict(i=b.image.i, j=b.image.j, J=b.J, twist_winding=b.image.twist_winding)
                  for b in weighted]
    old_twist = twist_pairs(individual, POS, (1.5, 1.0), theta)['pairs']
    closed = finite_calib(ATOMS, weighted, theta=theta + [0., 2*np.pi])
    later = _csr(closed)
    C.group('斜胞、一般扭转和移动原胞代表', [
        ('手列逐像表', records == AREA),
        ('稠密与 CSR', np.allclose(h, target, rtol=0., atol=2e-14)),
        ('有限 MPO', np.allclose(mpo, target, rtol=0., atol=2e-14)),
        ('固定荷矩阵自由', np.allclose(linear @ np.array([1., 2j]),
                                          target[np.ix_(basis, basis)] @ [1., 2j])),
        ('Hermitian', np.allclose(h, h.conj().T)),
        ('旧 winding = -shift', np.isclose(calib['pairs'][0]['J'], sum(p['J'] for p in old_twist))),
        ('移动原胞代表仅改规范', np.allclose(relocated, u @ target @ u.conj().T, atol=2e-14)),
        ('完整 2π 闭合', np.allclose(later, h, rtol=0., atol=2e-14)),
        ('几何指纹区分胞代表，但不随扭转变化',
         closed['geometry_fingerprint'] == calib['geometry_fingerprint']
         != finite_calib(relocated_atoms, shifted, theta=theta)['geometry_fingerprint']),
    ])


def _check_cylinder_and_boundary():
    theta = (0., .79)
    weighted = evaluate_bonds(
        ATOMS, periodic_bonds(POS, PERIODS, cutoff_um=1.5, infinite_axis=0), _kernel)
    spec = infinite_spec(ATOMS, weighted, theta=theta)
    got = _mpo_open_segment(infinite_model(spec), 3)
    want = _dense(AREA + AXIAL_SELF, theta, 3, axial=True)
    hermitian = np.allclose(got, got.T.conj(), atol=2e-14)
    gain = {(b.image.i, b.image.j, b.image.shift) for b in weighted} - set(AREA)
    C.group('跨胞和跨周斜键、相同站点非零轴向位移', [
        ('只保留轴向自像，含 R=截断半径的键', gain == set(AXIAL_SELF)),
        ('无限 MPO 三胞开放投影逐元一致', np.allclose(got, want, rtol=0., atol=2e-14)),
        ('Hermitian', hermitian),
    ])

    from src.core.manybody.pump import fluxed_spec
    base = infinite_flux_spec(ATOMS, weighted)
    fluxed = fluxed_spec(base, theta[1], add_hc=False)
    got_flux = _mpo_open_segment(infinite_model(fluxed), 3)
    exchanges = [term for term in base['terms'] if term.get('op_i') == 'P']
    spanning = {term['winding'] for term in exchanges
                if (term['i'], term['j'], term['dx']) == (1, 0, 1)}
    C.group('标量泵浦入口保留斜键绕周数与显式共轭', [
        ('负轴向翻转后三条绕周键都保留', spanning == {-1, 0, 1}),
        ('密度项不带绕周数', all('winding' not in term for term in base['terms']
                                    if term.get('op_i') == 'N')),
        ('已有共轭，逐像加相位后与直接投影相同',
         np.allclose(got_flux, want, rtol=0., atol=2e-14)),
    ])

    collapsed = [{'pos': [0., 0., 0.]}]
    included = evaluate_bonds(collapsed, periodic_bonds(
        [[0., 0., 0.]], [[1., 0., 0.]], cutoff_um=1., include_self_images=True),
        lambda a, b, d: (3., 1.+2j, .2))
    self_calib = finite_calib(collapsed, included, theta=[np.pi/2], exchange_only=True)
    try:
        finite_calib(collapsed, included, theta=[np.pi/2])
    except ValueError:
        refuses_twist = True
    else:
        refuses_twist = False

    old = from_positions(POS, lambda r: 1/r**3, periods_um=(1.5, 1.), images=1, cutoff_um=1.5)
    rect = evaluate_bonds(ATOMS, periodic_bonds(
        POS, [[1.5, 0., 0.], [0., 1., 0.]], cutoff_um=1.5),
        lambda a, b, d: 1/np.linalg.norm(d)**3)
    tilted = list(periodic_bonds([[0., 0., 0.]], [[1., 0., 0.], [1.1, .01, 0.]],
                                 cutoff_um=.102, include_self_images=True))
    C.group('旧矩形约定、折回自像和非守恒保护', [
        ('半径内所有矩形像的径向求和与旧实现相同',
         np.isclose(finite_calib(ATOMS, rect)['pairs'][0]['J'], old['pairs'][0]['J'])),
        ('折回同一站点按硬核算符投影成 onsite', not self_calib['pairs']
         and np.isclose(self_calib['atoms'][0]['delta_mhz'], -1.)),
        ('非守恒模型需明确指定扭转语义', refuses_twist),
        ('高度倾斜胞元的近邻需要大整数平移',
         (11, -10) in {image.shift for image in tilted}),
    ])


def _check_arc():
    from src.core import protocol, static_pair as sp
    from src.core.manybody.assemble import calibrate_pair, dipole_exchange_kernel, geometry

    cache = protocol.make_cache('Rubidium87')
    s = (60, 0, .5, .5)
    p_up = (60, 1, 1.5, 1.5)
    p_mid = (60, 1, 1.5, .5)
    atoms = [dict(g=s, r=p_up), dict(g=s, r=p_mid)]
    kernel = dipole_exchange_kernel(cache, atoms, B_gauss=4.3)
    groups = [dict(n=n, l=l, j=j) for n, l, j in (s[:3], p_up[:3])]
    single = sp.single_atom_basis(cache, groups, B_gauss=4.3, n_window=0)
    energies = np.array([row['E_mhz'] for row in single])
    D = {q: sp._dipole_sparse(cache, single, q) for q in [-1, 0, 1]}
    g, u, m = [sp.find_sublevel(single, *level) for level in (s, p_up, p_mid)]
    idx = [(g, g), (u, g), (g, m), (u, m)]
    from src.core.manybody.periodic_geometry import BondImage
    images, refs = [], []
    rng = np.random.default_rng(20261118)
    for d in rng.uniform(-8., 9., (10, 3)):
        radius, theta, phi = geometry([0., 0., 0.], d)
        images.append(BondImage(0, 1, (), tuple(d), radius))
        refs.append(calibrate_pair(cache, single, D, energies, idx, radius, theta, phi,
                                   second_order=False)['H4'][1, 2])
    batch = np.array([b.J for b in evaluate_bonds(atoms, images, kernel)])
    reverse = np.array([kernel(atoms[1], atoms[0], -np.array(b.displacement_um)) for b in images])
    tensors = []
    tensor = kernel.tensor(*atoms)
    for b in images:
        n = np.array(b.displacement_um) / b.distance_um
        tensors.append(np.sum(tensor * (np.eye(3) - 3*np.outer(n, n))) / b.distance_um**3)
    C.group('ARC 一阶定向交换：数值张量与独立逐对标定对拍', [
        ('随机方向含非零复相位', np.max(np.abs(batch.imag)) > 1e-5),
        ('逐方向与 calibrate_pair 一致', np.allclose(batch, refs, rtol=1e-12, atol=1e-12)),
        ('反向键取共轭', np.allclose(reverse, batch.conj(), rtol=1e-12, atol=1e-12)),
        ('张量输出可脱离 ARC 使用', np.allclose(tensors, batch, rtol=1e-12, atol=1e-12)),
    ])


if __name__ == '__main__':
    _check_orientation()
    _check_finite()
    _check_cylinder_and_boundary()
    _check_arc()
    sys.exit(0 if C.summary() else 1)
