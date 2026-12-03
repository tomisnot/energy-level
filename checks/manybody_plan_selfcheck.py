# -*- coding: utf-8 -*-
"""HamiltonianPlan / blockade-PXP 装配层验证。"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from checks.checklib import Checker
from src.core import protocol
from src.core.manybody.hamiltonian_plan import build_plan, compile_sparse
from src.core.manybody.engine_ed import evolve_manybody

C = Checker('manybody_plan')
c = {'atoms': [dict(id=i, pos=(float(i), 0., 0.)) for i in range(4)],
     'terms': ['I1'],
     'pairs': [dict(i=0, j=1, V=10., J=0., A=0.),
               dict(i=1, j=2, V=10., J=0., A=0.),
               dict(i=2, j=3, V=10., J=0., A=0.)]}
p = build_plan(c, Om=np.full(4, -0.5), delta=np.zeros(4), terms=['I1'],
               constraint={'kind': 'pxp', 'threshold_mhz': 5.})
C.group('PXP plan', [('projected', p['projected']), ('dim', p['dim'] == 8),
                      ('full_dim', p['full_dim'] == 16),
                      ('edges', len(p['blockade_edges']) == 3),
                      ('csr', compile_sparse(p).shape == (8, 8))])
r = evolve_manybody(c, psi0='gggg', t_grid=np.linspace(0., 2., 3),
                    Om=np.full(4, -0.5), delta=np.zeros(4), terms=['I1'],
                    plan=p, want_corr=False)
C.check('reduced ED backend', r['backend'] == 'ed-plan-pxp')
C.check('reduced ED population shape', r['pops'].shape == (3, 4))
full = build_plan(c, constraint={'kind': 'none'})
C.check('full plan compact', full['states'] is None and full['dim'] == 16)

snapshot = {'dynamic.mode': 2, 'manybody.calib': c, 'manybody.want': 'gs',
            'manybody.eq_backend': 'ed', 'manybody.charge_sector': 2}
for constraint, dimension, codes in (
        (None, 6, [3, 5, 6, 9, 10, 12]),
        ({'kind': 'pxp', 'threshold_mhz': 5.}, 3, [5, 9, 10])):
    snap = {**snapshot, 'manybody.constraint': constraint}
    spec = protocol.build_run(None, snap)
    result = protocol.evolve_run(spec)
    C.check(f'fixed charge query and run agree with {dimension} states',
            protocol.preview(None, snap)['dim'] == protocol.estimate(None, snap)['dim']
            == spec['dim'] == result['dim_sub'] == dimension
            and list(result['sector_idx']) == codes)

drive = {'kind': 'linear', 'points': [[0, 2.0], [10.0, -3.0]], 'eta': [1, -1, 0, 1]}
time_snap = {**snapshot, 'manybody.want': '', 'manybody.drive_segments': drive}
C.check('compact detuning is visible while a fixed sector remains valid',
        protocol.preview(None, time_snap)['max_delta_mhz'] == 6.0)
try:
    protocol.preview(None, {**time_snap, 'manybody.drive_segments': {**drive, 'omega_mhz': .2}})
except ValueError as exc:
    C.check('compact transverse drive is refused in a fixed sector', 'Omega' in str(exc))
else:
    C.check('compact transverse drive is refused in a fixed sector', False)

sys.exit(0 if C.summary() else 1)
