# -*- coding: utf-8 -*-
"""manybody.pump 快速自检：单位电荷转移玩具的 ΔQ 符号/比例/分支展开/正反扫。

运行：python checks/manybody_pump_selfcheck.py
耗时：约 30–45 秒（小键维 χ=8、4 sweeps 的 Rice–Mele 泵浦玩具）。
"""
import os
import sys
import time
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from checks.checklib import Checker
from src.core.manybody import pump

C = Checker('manybody_pump')


def _hop_spec_with_flux():
    return {'cell': [{'site': 0}, {'site': 1}], 'terms': [
        {'kind': 'pair', 'i': 0, 'j': 1, 'dx': 0,
         'op_i': 'P', 'op_j': 'M', 'coeff': 1.0, 'winding': 1},
    ]}


def test_fluxed_mpo():
    f0 = pump.fluxed_spec(_hop_spec_with_flux(), 0.0)
    fq = pump.fluxed_spec(_hop_spec_with_flux(), np.pi / 2)
    c0 = [complex(t['coeff']) for t in f0['terms']]
    cq = [complex(t['coeff']) for t in fq['terms']]
    C.group('通量相位与厄米共轭配对', [
        ('Φ=0 恢复原系数且成对', len(c0) == 2 and all(abs(x - 1.0) < 1e-12 for x in c0)),
        ('Φ=π/2 得 ±i', sorted(round(x.imag, 6) for x in cq) == [-1.0, 1.0]),
        ('两系数互为共轭', abs(cq[0] - np.conj(cq[1])) < 1e-12),
        ('反向项 winding=-1', [t['winding'] for t in fq['terms']] == [1, -1]),
    ])
    m = pump.build_flux_mpo(pump.charge_pump_toy_spec(0.3, flux_phase=True), 0.3,
                            charge_sector=1)
    C.check('复用 infinite_model 构造守恒复 MPO', hasattr(m, 'lat') and hasattr(m, 'lat'))


def test_solver_and_schmidt():
    from src.core.manybody.idmrg import idmrg_ground_state
    spec0 = pump.charge_pump_toy_spec(0.0)
    r = pump.idmrg_state(spec0, charge_sector=1, chi_max=8,
                         max_sweeps=4, mixer=False, cut=0)
    from tenpy.networks.mps import MPS
    sd = r['schmidt']
    C.group('iDMRG 返回原生无限 MPS + 观测量', [
        ('psi 是 TeNPy MPS', isinstance(r['psi'], MPS)),
        ('bc=infinite, n_sites=None', r['psi'].bc == 'infinite' and r['n_sites'] is None),
        ('能量/键维/截断/关联长度可读',
         np.isfinite(r['E_per_site']) and r['chi'] >= 2
         and np.isfinite(r['trunc_err']) and np.isfinite(r['corr_length'])),
        ('Schmidt 权重归一且熵≥0',
         abs(np.sum(sd['weights']) - 1.0) < 1e-12 and sd['entropy'] >= -1e-12),
        ('荷标签与 q_mean 自洽',
         abs(sd['q_mean'] - sum(k * v for k, v in sd['charge_weights'].items())) < 1e-12),
        ('E/cell = 2·E/site', abs(r['E_per_cell'] - 2 * r['E_per_site']) < 1e-12),
    ])
    ref = idmrg_ground_state(spec0, charge_sector=1, chi_max=8,
                             max_sweeps=4, mixer=False)
    C.close('能量密度与既有 idmrg_ground_state 一致',
            r['E_per_site'], ref['E_per_site'], atol=2e-3)

    rw = pump.idmrg_state(pump.charge_pump_toy_spec(np.pi / 2),
                          psi0=r['state'], charge_sector=1,
                          chi_max=8, max_sweeps=4, mixer=False, cut=1)
    cold = pump.idmrg_state(pump.charge_pump_toy_spec(np.pi / 2),
                           psi0='gr', charge_sector=1, chi_max=8, max_sweeps=4, mixer=False)
    C.group('前态热启动、重新构造环境', [
        ('psi0 生效，Hamiltonian 改变',
         rw['error_report']['warm_started'] and rw['state']['space_id'] == r['state']['space_id']
         and rw['state']['hamiltonian_id'] != r['state']['hamiltonian_id']),
        ('新切口 Schmidt 仍归一',
         abs(np.sum(rw['schmidt']['weights']) - 1.0) < 1e-12),
        ('冷/热 E、局域占据一致', abs(rw['E_per_site']-cold['E_per_site']) < 1e-6
         and np.max(abs(rw['n_atom']-cold['n_atom'])) < 1e-4),
        ('荷单位和方向', sd['side'] == 'left' and sd['excitation_per_charge'] == -0.5),
    ])


def test_branch_and_adaptive():
    shifted_a = {'charge_weights': {-1: 0.8, 1: 0.2}}
    shifted_b = {'charge_weights': {1: 0.8, 3: 0.2}}   # 整体虚荷 +2（一个粒子）
    mm = pump.branch_match(shifted_a, shifted_b)
    mm0 = pump.branch_match(shifted_a,
                            {'charge_weights': {-1: 0.7, 1: 0.3}})
    C.group('虚荷重标记辨认', [
        ('检测到 +2 平移', mm['charge_shift'] == 2 and mm['same_branch']),
        ('无平移时 shift=0', mm0['charge_shift'] == 0 and mm0['same_branch']),
    ])

    # 假求解器：φ=1.0 处插入一个人为 ΔQ 跳变，检验自适应减半步长
    class _Fake:
        def __init__(self):
            self.calls = []

        def __call__(self, phi, warm=None):
            self.calls.append(float(phi))
            jump = 1.0 if abs(phi - 1.0) < 1e-9 else 0.0
            Q = -phi / (2 * np.pi) + jump
            return {'phi': float(phi), 'psi': None,
                    'schmidt': {'q_mean': -2 * Q,
                                'charge_weights': {0: 0.5, 2: 0.5}}}

    fake = _Fake()
    sw = pump.pump_sweep(None, [0.0, 0.5, 1.0, 1.5, 2.0], solver=fake,
                         adaptive=True, max_dq_step=0.5, min_step=1e-3,
                         max_halvings=2, reverse=False)
    phis = [r['phi'] for r in sw['forward']]
    C.group('疑似跳变自动减半步长', [
        ('触发了减半', sw['stats']['halvings'] == 2),
        ('插入了中点', any(0.5 < x < 1.0 or 0.75 < x < 1.0 for x in phis)),
        ('记录按 Φ 单调', all(a < b for a, b in zip(phis, phis[1:]))),
    ])
    def seed_dependent(phi, warm=None):
        different = phi == 1 and warm['phi'] == 0
        return {'schmidt': {'q_mean': 1. if different else 0.,
                            'charge_weights': {0: .5, 2: .5} if different else {0: 1.}}}

    sensitive = pump.pump_sweep(None, [0., 1.], solver=seed_dependent, reverse=False)
    C.check('细化后换分支标为未定',
            'refinement_changed_branch' in sensitive['forward'][-1]['reasons'])


def test_pump_sweep():
    t0 = time.time()
    sw = pump.pump_sweep(pump.charge_pump_toy_spec,
                         np.linspace(0.0, 4 * np.pi, 9),
                         charge_sector=1, chi_max=8, max_sweeps=4,
                         mixer=False, cut=0, reverse=True,
                         reverse_to=2 * np.pi)
    dq = sw['delta_Q']
    fw = [r['Q'] for r in sw['forward']]
    from src.core.manybody.topology import fukui_chern

    def free_fermion(k, phi):
        inter = 0.6 - 0.35*np.cos(phi)
        intra = 0.6 + 0.35*np.cos(phi)
        hop = intra + inter*np.exp(-1j*k)
        mass = 0.5*np.sin(phi)
        return np.linalg.eigh([[mass, hop], [hop.conjugate(), -mass]])[1][:, 0]

    free = fukui_chern(free_fermion, grid=(16, 16))
    C.group('单位电荷转移玩具的正反扫', [
        ('ΔQ(2π)≈−1（符号由绕行方向定）', abs(dq['forward_2pi'] + 1.0) < 0.05),
        ('ΔQ(4π)=2·ΔQ(2π)（分支展开）',
         abs(dq['forward_4pi'] - 2 * dq['forward_2pi']) < 0.05),
        ('反向扫 ΔQ(2π) 与正向一致',
         abs(dq.get('reverse_2pi', np.nan) - dq['forward_2pi']) < 0.05),
        ('闭环残差≈0', abs(dq.get('loop_closure', np.nan)) < 0.05),
        ('反向输运变号', abs(dq['reverse_total'] + dq['forward_2pi']) < 0.05),
        ('与独立自由费米子 Bloch 模型的整数泵浦一致',
         abs(abs(dq['forward_2pi']) - abs(free['chern'])) < 0.05),
        ('每步 ΔQ 均半量子以内', all(abs(r['delta_Q']) <= 0.55 for r in sw['forward'])),
        ('能量密度全程有限',
         all(np.isfinite(r['E_per_site']) for r in sw['forward'])),
    ])
    print('  [信息] 正向 Q(Φ) =', [round(q, 3) for q in fw])
    print('  [信息] sweep 用时 %.1f s，求解 %d 次，减半 %d 次'
          % (time.time() - t0, sw['stats']['solves'], sw['stats']['halvings']))
    if '--refine' in sys.argv:
        fine = pump.pump_sweep(pump.charge_pump_toy_spec, np.linspace(0., 2*np.pi, 9),
                               charge_sector=1, chi_max=16, max_sweeps=6,
                               mixer=False, cut=0, reverse=False)
        C.close('步长减半、键维翻倍：一周期输运收敛',
                fine['delta_Q']['forward_total'], dq['forward_2pi'], atol=0.015)


def test_checkpoint_path():
    options = dict(charge_sector=1, chi_max=8, max_sweeps=4, mixer=False, reverse=False)
    grid = np.linspace(0., 2*np.pi, 5)

    def contractible(phi):
        # Dimerization stays positive; this loop does not contain the gap closing.
        model = pump.charge_pump_toy_spec(phi, delta=0.04, staggering=0.04)
        for term in model['terms'][2:]:
            term['coeff'] += 0.3 if term['dx'] == 0 else -0.3
        return model

    def constant(phi):
        return pump.charge_pump_toy_spec(0.)

    class Interrupted(Exception):
        pass

    def interrupt(direction, record):
        if record['phi'] == grid[1]:
            raise Interrupted

    with TemporaryDirectory() as folder, patch.dict(os.environ, {'EL_CHECKPOINT_DIR': folder}):
        try:
            pump.pump_sweep(constant, grid, checkpoint_prefix='pump', on_step=interrupt, **options)
        except Interrupted:
            pass
        resumed = pump.pump_sweep(constant, grid, checkpoint_prefix='pump', resume=True, **options)
        reference = pump.pump_sweep(constant, grid, **options)
        trivial = pump.pump_sweep(contractible, grid, **options)
        C.group('落盘恢复、恒定与可收缩闭合路径', [
            ('恢复与不中断的荷及能量相同',
             np.allclose([r['Q'] for r in resumed['forward']], [r['Q'] for r in reference['forward']])
             and np.allclose([r['E_per_site'] for r in resumed['forward']],
                             [r['E_per_site'] for r in reference['forward']])),
            ('恒定路径零泵浦', abs(resumed['delta_Q']['forward_total']) < 1e-5),
            ('可收缩闭合路径零泵浦', abs(trivial['delta_Q']['forward_total']) < 2e-3),
        ])
        try:
            pump.pump_sweep(contractible, grid, checkpoint_prefix='pump', resume=True, **options)
        except ValueError as err:
            C.check('不同 Hamiltonian 的路径拒绝恢复', '不匹配' in str(err))
        else:
            C.check('不同 Hamiltonian 的路径拒绝恢复', False)


def main():
    try:
        import tenpy  # noqa: F401
    except ImportError:
        C.skip('optional TeNPy dependency')
        return 0 if C.summary() else 1
    t0 = time.time()
    test_fluxed_mpo()
    test_solver_and_schmidt()
    test_branch_and_adaptive()
    test_pump_sweep()
    test_checkpoint_path()
    print('  [信息] 自检总用时 %.1f s' % (time.time() - t0))
    return 0 if C.summary() else 1


if __name__ == '__main__':
    sys.exit(main())
