"""Exact periodic two-body MPO: independent open-segment matrix checks."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from threadpoolctl import threadpool_limits

from checks.checklib import Checker
from src.core.manybody.dmrg import two_level_site
from src.core.manybody.idmrg import validate_infinite_spec
from src.core.manybody.idmrg_mpo import compile_two_body_mpo

C = Checker('manybody_idmrg_mpo')


def _open_mpo(mpo, cells):
    length = mpo.L * cells
    start = mpo.get_W(0).shape[0]
    value = np.eye(start)[mpo.get_IdL(0)].reshape(1, 1, -1)
    for i in range(length):
        w = mpo.get_W(i).transpose(['wL', 'wR', 'p', 'p*']).to_ndarray()
        dim = 2 * value.shape[0]
        value = np.einsum('ijx,xyab->iajby', value, w).reshape(dim, dim, -1)
    return value[:, :, mpo.get_IdR(length - 1)]


def _dense(raw, cells, *, conserve=False):
    # Work from the original orientation and no TeNPy operator registry.
    ops = {'I': np.eye(2), 'N': np.diag([0., 1.]), 'Z': np.diag([1., -1.]),
           'X': np.array([[0., 1.], [1., 0.]]), 'Y': np.array([[0., -1j], [1j, 0.]]),
           'P': np.array([[0., 0.], [1., 0.]]), 'M': np.array([[0., 1.], [0., 0.]])}
    ops.update({'S'+name: ops[name] for name in 'XYZ'})
    n = len(raw['cell'])
    d = 1 << (n * cells)
    out = np.zeros((d, d), dtype=complex)
    for cell in range(cells):
        for t in raw['terms']:
            if t['kind'] == 'pair':
                offset = t.get('dx', 0)
                if cell + offset >= cells:
                    continue
                terms = {cell*n + t['i']: ops[t['op_i']],
                         (cell + offset)*n + t['j']: ops[t['op_j']]}
            else:
                terms = {cell*n+t['site']: ops[t['op']]}
            block = np.array([[t['coeff']]])
            for k in range(n*cells):
                block = np.kron(block, terms.get(k, ops['I']))
            out += block
    if conserve:
        # SpinHalfSite('Sz') orders the two basis states by q, so r comes first.
        out = out[::-1, ::-1]
    return out


def pair(i, j, dx, oi, oj, c):
    return dict(kind='pair', i=i, j=j, dx=dx, op_i=oi, op_j=oj, coeff=c)


def test_conserved():
    # Dense enough to require some edges to hand off inside a cell, including
    # equal-cell reversed input, translated self-edges and complex exchanges.
    rng = np.random.default_rng(53)
    terms = []
    for i in range(2):
        for j in range(2):
            for dx in range(3):
                if (i == j and dx == 0) or rng.random() < .13:
                    continue
                c = complex(*rng.standard_normal(2))
                terms += [pair(i, j, dx, 'P', 'M', c), pair(i, j, dx, 'M', 'P', c.conjugate())]
    terms += [pair(0, 1, 1, 'N', 'N', -.24), pair(1, 0, 2, 'Z', 'Z', .12),
              dict(kind='onsite', site=1, op='N', coeff=.13)]
    raw = dict(cell=[{}, {}], terms=terms)
    mpo, info = compile_two_body_mpo(validate_infinite_spec(raw), [two_level_site('Sz')]*2,
                                     mps_unit_cell_width=1)
    got = _open_mpo(mpo, 4)
    target = _dense(raw, 4, conserve=True)
    compiled_graph = mpo._graph
    mpo._reset_graph()
    mpo._make_graph()
    C.group('守恒复长程 MPO 保留开端边界、方向及所有数值系数', [
        ('稠密逐元核对', np.max(np.abs(got-target)) < 2e-14),
        ('厄米性', np.max(np.abs(got-got.conj().T)) < 1e-14),
        ('不同虚荷的块连续，最多三块',
         all(mpo.get_W(k).legs[0].block_number <= 3 for k in range(mpo.L))),
        ('连接图与 TeNPy 扫描一致',
         all(expected.keys() == actual.keys() and all(
             np.array_equal(op.to_ndarray(), actual[key].to_ndarray()) for key, op in expected.items())
             for expected, actual in zip(compiled_graph, mpo._graph))),
        ('显式报告未截断系数', info['method']=='exact_sparse' and not info['coefficient_truncation']),
    ])


def test_unconserved():
    # Identity factors must not become onsite shifts: after cutting the infinite
    # MPO the original support of each term still determines the boundary.
    raw = dict(cell=[{}, {}], terms=[pair(0, 1, 0, 'SX', 'Y', .3),
                                  pair(0, 0, 2, 'Z', 'N', .74),
                                  pair(0, 1, 1, 'I', 'Y', .25),
                                  pair(1, 0, 1, 'P', 'P', -.02+.05j),
                                  pair(1, 0, 1, 'M', 'M', -.02-.05j),
                                  dict(kind='onsite', site=0, op='SX', coeff=.1)])
    mpo, _ = compile_two_body_mpo(validate_infinite_spec(raw), [two_level_site()]*2,
                                  mps_unit_cell_width=1)
    got = _open_mpo(mpo, 3)
    target = _dense(raw, 3)
    C.check('无守恒场、配对及恒等端点也保留完整有限段矩阵',
            np.max(np.abs(got-target)) < 2e-14)


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        test_conserved()
        test_unconserved()
    sys.exit(0 if C.summary() else 1)
