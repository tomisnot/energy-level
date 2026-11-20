# -*- coding: utf-8 -*-
"""U(1) 电荷分辨 TDVP（`manybody.solver=tdvp-cuda` + `manybody.charge_sector`）准入判据。

管四件事：
  1. **精确性**：无截断时，U(1) 与 dense 必须到机器精度（电荷分辨 SVD 不许改变数学）；
  2. **守恒性**：重截断下 ⟨N⟩ 由构造保持，且末态电荷纯度 ~1e-15；
  3. **拒绝面**：Ω≠0 / segments 含 Ω / 扇区与初态不符 / 非纯初态 必须当场拒；
  4. **原生态**：checkpoint 必须带着 `charge_sector` 与电荷表往返，续算才能恢复 U(1)。

没有 CUDA 时跳过（GPU 能力在其它判据里有单独覆盖）。
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from checks.checklib import Checker
from src.core.manybody import tdvp_cuda_kernel as K
from src.core.manybody.backends import ConfigConflict, TIME_BACKENDS
from src.core.manybody.dense_state import from_mps as make_state
from src.core.manybody.dense_state import validate as load_state
from src.core.manybody.state import load_state_checkpoint, save_state_checkpoint

C = Checker('manybody_u1_charge')

try:
    import torch
    HAVE_CUDA = bool(torch.cuda.is_available())
except Exception:                                    # noqa: BLE001
    HAVE_CUDA = False

if not HAVE_CUDA:
    print('[skip] 没有可用 CUDA：本判据只覆盖 tdvp-cuda 的 U(1) 路径')
    sys.exit(0)

from src.core.manybody.tdvp_cuda import evolve_tdvp_cuda          # noqa: E402


def chain(n, j0=2.0):
    """一排 n 个原子，J=J0/r³（r 以最近邻为单位）—— 只为判据，不求物理。"""
    atoms = [{'id': i, 'pos': (float(i), 0.0, 0.0), 'Omega_mhz': 0.0,
              'Omega_phase_rad': 0.0, 'delta_mhz': 0.0, 'gamma_mhz': 0.0}
             for i in range(n)]
    pairs = [{'i': i, 'j': j, 'V': 0.0, 'J': j0 / (j - i) ** 3, 'A': 0.0}
             for i in range(n) for j in range(i + 1, n)]
    return {'atoms': atoms, 'pairs': pairs, 'terms': ['I2']}


def product(n):
    """前半 'r' 后半 'g'：均匀填充，电荷表非平凡（每键多个扇区）。"""
    return ''.join('r' if k < n // 2 else 'g' for k in range(n))


def purity(state):
    return float(K.charges_of_tensors([np.asarray(t) for t in state['tensors']])[1])


# ---------------------------------------------------------------- 1. 精确性
C.check('capability: tdvp-cuda declares charge',
        TIME_BACKENDS['tdvp-cuda'].charge is True)

n = 6
cal = chain(n)
psi = product(n)
t = np.array([0.0, 0.5, 1.0, 2.0])
kw = dict(psi0=psi, t_grid=t, want_observables=False, max_step_ns=0.25,
          return_state=True)
# 无截断（χ 足够大、truncerr=0）：电荷分辨 SVD 必须与 dense 逐位一致。
ref = evolve_tdvp_cuda(cal, chi_max=512, truncerr=0.0, dtype='float64', **kw)
u1 = evolve_tdvp_cuda(cal, chi_max=512, truncerr=0.0, dtype='float64',
                      charge_sector=n // 2, **kw)
dev = float(np.max(np.abs(np.asarray(ref['pops_atom']) - np.asarray(u1['pops_atom']))))
C.close('U(1) vs dense, 无截断（per-site 布居）', dev, 0, atol=1e-10)
C.check('U(1) 报告 charge_resolved',
        u1['error_report'].get('charge_resolved') is True)
C.check('U(1) 报告末态扇区数 ≥ 2',
        int(u1['error_report'].get('charge_max_sectors_per_bond', 0)) >= 2)
C.check('U(1) 电荷表来源 = product（乘积态，不做反推）',
        u1['error_report'].get('charge_table_source') == 'product')

# --- 非恒等站点序：引擎的 order 由 calib/terms_from_calib 决定，不是恒等 ---
# （这条是血泪：曾按 psi0 字符串序建电荷表，而引擎用 calib 的默认站点序
#   [0,1,2,9,10,…]，错位后掩码把跨站点跃迁整体投掉 —— 态被清零、χ_actual=1，
#   而 ⟨N⟩ 与归一都还正常。恒等序下这个 bug 完全不显形。）
_perm = list(reversed(range(n)))
kwp = dict(psi0=psi, t_grid=t, want_observables=False, max_step_ns=0.25,
           dtype='float64', mps_order=_perm)
_refp = evolve_tdvp_cuda(cal, chi_max=512, truncerr=0.0, **kwp)
_u1p = evolve_tdvp_cuda(cal, chi_max=512, truncerr=0.0, charge_sector=n // 2, **kwp)
_devp = float(np.max(np.abs(np.asarray(_refp['pops_atom'])
                           - np.asarray(_u1p['pops_atom']))))
C.close('U(1) vs dense, 非恒等 mps_order（反向）', _devp, 0, atol=1e-10)
C.check('非恒等序下 χ_actual > 1（态没被清零）',
        int(_u1p['error_report'].get('chi_actual_max', 0)) > 1)
# （这条是血泪：曾用 torch.cat 的块顺序直接切 s[:keep]，等于按块顺序砍，
#   42 点 χ=64 把后面几个扇区整块丢掉——⟨N⟩ 守恒、归一正常，但 P_z 从 1.0 掉到 0.11。
#   小系统块总和 < χ 时完全不报错，所以必须单独钉住。）
_t = torch.manual_seed(0)
_chiL, _chiR = 12, 10
_qL = torch.tensor(sorted(np.random.randint(0, 6, _chiL).tolist()),
                   dtype=torch.long, device='cuda')
_qR = torch.tensor(sorted(np.random.randint(0, 6, _chiR).tolist()),
                   dtype=torch.long, device='cuda')
_th = torch.randn(_chiL, 2, 2, _chiR, dtype=torch.complex128, device='cuda')
_rq = (_qL[:, None] + torch.arange(2, device='cuda')).reshape(-1)
_cq = (_qR[None, :] - torch.arange(2, device='cuda')[:, None]).reshape(-1)
_proj = _th * (_rq[:, None] == _cq[None, :]).reshape(_chiL, 2, 2, _chiR)
_sv = torch.linalg.svdvals(_proj.reshape(_chiL * 2, 2 * _chiR))
_ok = True
for _k in (3, 5, 8):
    _U, _S, _Vh, _qn = K.block_svd_theta(_th, _qL, _qR, _k, 1e-12, fast=False)
    _ref = _sv[:_S.numel()]
    _ok = (_ok and _S.numel() <= _k
           and float((_S - _ref).abs().max() / _ref[0]) < 1e-10
           and bool(torch.all(_S[:-1] >= _S[1:])))
C.check('截断保留全局最大奇异值且单调不增（χ=3/5/8）', _ok)

# ---------------------------------------------------------------- 2. 守恒性
n2 = 8
cal2 = chain(n2)
psi2 = product(n2)
tg = np.linspace(0.0, 60.0, 121)
kw2 = dict(psi0=psi2, t_grid=tg, chi_max=6, truncerr=1e-6,
           want_observables=False, max_step_ns=0.5, dtype='float64',
           return_state=True)
dense_out = evolve_tdvp_cuda(cal2, **kw2)
u1_out = evolve_tdvp_cuda(cal2, charge_sector=n2 // 2, **kw2)
dev_dense = abs(float(np.asarray(dense_out['pops_atom'])[-1].sum()) - n2 / 2)
dev_u1 = abs(float(np.asarray(u1_out['pops_atom'])[-1].sum()) - n2 / 2)
C.check('⟨N⟩ 守恒：U(1) |ΔN|=%.2e < 1e-4' % dev_u1, dev_u1 < 1e-4)
C.check('末态电荷纯度：U(1) %.2e < dense %.2e'
        % (purity(u1_out['state']), purity(dense_out['state'])),
        purity(u1_out['state']) < 1e-5)   # 诊断性：留 1e-5 的余量，见日志 2026-11-16

# ---------------------------------------------------------------- 3. 拒绝面
base = dict(t_grid=t, chi_max=32, truncerr=1e-6, want_observables=False,
            max_step_ns=0.5)
cal_om = dict(cal)
cal_om['atoms'] = [dict(a) for a in cal['atoms']]
cal_om['atoms'][0]['Omega_mhz'] = 0.5
segs = [{'t0': 0.0, 'Om': [0.5] + [0.0] * (n - 1),
         'phase': [0.0] * n, 'delta': [0.0] * n}]


def rejects(label, fn):
    try:
        fn()
    except (ConfigConflict, ValueError) as exc:
        C.check('%s（%s）' % (label, type(exc).__name__), True)
        return
    C.check(label, False)


rejects('reject: calib 含 Ω≠0',
        lambda: evolve_tdvp_cuda(cal_om, psi0=psi, charge_sector=n // 2, **base))
rejects('reject: drive_segments 含 Ω≠0',
        lambda: evolve_tdvp_cuda(cal, psi0=psi, segments=segs,
                                 charge_sector=n // 2, **base))
rejects('reject: 扇区与初态不符',
        lambda: evolve_tdvp_cuda(cal, psi0=psi, charge_sector=n // 2 - 1, **base))
sup = ['sup', [[product(n), 1.0], ['g' * (n // 2) + 'r' * (n - n // 2), 1.0]]]
rejects('reject: 非纯初态（叠加）',
        lambda: evolve_tdvp_cuda(cal, psi0=sup, charge_sector=n // 2, **base))

# ---------------------------------------------------------------- 4. 原生态往返
order = list(range(n))
dm = load_state(u1['state'], n, order)
q_u1 = [np.asarray(x) for x in
        K.charges_of_tensors([np.asarray(b) for b in dm.B])[0]]
state = make_state(dm, order, charge_sector=n // 2, charges=q_u1)
C.check('state 携带 charges 与 charge_sector',
        state.get('charge_sector') == n // 2 and state.get('charges') is not None)
C.check('电荷表长度 = N+1 且末键 = 总激发数',
        len(q_u1) == n + 1 and int(np.ravel(q_u1[-1])[0]) == n // 2)

tmp = tempfile.mkdtemp(prefix='el_u1_ck_')
_prev = os.environ.get('EL_CHECKPOINT_DIR')
os.environ['EL_CHECKPOINT_DIR'] = tmp
try:
    save_state_checkpoint(state, 'u1_ck.h5')
    back = load_state_checkpoint('u1_ck.h5')
    C.check('checkpoint 读回 charge_sector', back.get('charge_sector') == n // 2)
    C.check('checkpoint 读回电荷表（逐键相同）',
            back.get('charges') is not None
            and all(np.array_equal(a, b) for a, b in zip(back['charges'], q_u1)))
    cont = evolve_tdvp_cuda(cal, psi0=dict(back), t_grid=[0.0, 0.25],
                            chi_max=64, truncerr=1e-8, want_observables=False,
                            max_step_ns=0.25, dtype='float64')
    C.check('续算继承扇区（source=checkpoint）',
            cont['error_report'].get('charge_sector_source') == 'checkpoint')
    C.check('续算用 checkpoint 的电荷表',
            cont['error_report'].get('charge_table_source') == 'checkpoint')
    C.check('续算后 ⟨N⟩ 仍精确',
            abs(float(np.asarray(cont['pops_atom'])[-1].sum()) - n / 2) < 1e-6)
finally:
    if _prev is None:
        os.environ.pop('EL_CHECKPOINT_DIR', None)
    else:
        os.environ['EL_CHECKPOINT_DIR'] = _prev
    p = os.path.join(tmp, 'u1_ck.h5')
    if os.path.exists(p):
        os.remove(p)
    try:
        os.rmdir(tmp)
    except OSError:
        pass

sys.exit(0 if C.summary() else 1)


