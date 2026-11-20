# -*- coding: utf-8 -*-
"""Dense finite-MPS native state: live -> dict, validation, HDF5 round-trip.

Single home for the S/bond invariants and the on-disk layout.  The TDVP engine,
the generic checkpoint writer and the loader all call this module, so a change
to the S rule or the HDF5 keys cannot drift between them.
"""
import numpy as np

__all__ = ['from_mps', 'validate', 'to_h5', 'from_h5']


def from_mps(mps, order, *, charge_sector=None, charges=None):
    """Serialize the live dense MPS (raw tensors/forms/S, no 2^N materialization).

    Tensors are copied **as the engine holds them**: re-canonicalising here would
    change the mixed-canonical gauge mid-run and break bit-exact continuation.
    S entries are cropped to their bond (a rank-deficient bond legitimately has
    trailing zeros) and validated by validate().

    ``charge_sector`` / ``charges``：固定总激发数（U(1)）时把扇区身份**和数据一起**
    落盘。为什么必须写电荷表：从张量反推要用 A 形（除以奇异值），键上有零奇异值时
    会除零得 nan；存下来既精确又免掉这次反推。两者缺省 None 时**不写这些键**，
    保持与改动前的字典形状逐位一致。
    """
    tensors, S = [], []
    for i, B in enumerate(mps.B):
        bond = int(B.shape[2]) if i + 1 < len(mps.B) else 1
        s = np.asarray(mps.S[i + 1] if i + 1 < len(mps.S) else [1.0], float)
        if s.size > bond:
            if np.any(s[bond:] != 0):
                raise ValueError('S[%d] 比 bond %d 长且尾部非零；拒绝写出不一致的原生态'
                                 % (i + 1, bond))
            s = s[:bond]
        tensors.append(np.array(B, copy=True))
        S.append(s)
    head = np.asarray(mps.S[0] if mps.S else [1.0], float)
    out = dict(
        kind='mps', backend='tdvp-dense', version=1,
        order=list(map(int, order)), local_basis=['g', 'r'],
        n_atoms=len(order), norm=float(mps.norm),
        tensors=tensors, S=[head] + S,
        forms=[tuple(f) for f in mps.form])
    if charge_sector is not None:
        out['charge_sector'] = int(charge_sector)
    if charges is not None:
        q = [np.asarray(x, np.int64) for x in charges]
        if len(q) != len(order) + 1:
            raise ValueError('电荷表长度 %d ≠ N+1（N=%d）' % (len(q), len(order)))
        for i, x in enumerate(q):
            bond = (out['tensors'][i].shape[0] if i < len(order) else 1)
            if x.ndim != 1 or x.size != bond:
                raise ValueError('电荷表 q[%d] 长度 %d ≠ 该键 bond %d'
                                 % (i, x.size, bond))
        out['charges'] = [x.copy() for x in q]
    return out


def validate(state, n, order):
    """Structural validation -> a DenseMPS (the only reader of the S rule)."""
    if state.get('backend') != 'tdvp-dense' or state.get('version') != 1:
        raise ValueError('tdvp-dense 原生态需要 backend=tdvp-dense, version=1')
    if state.get('local_basis') != ['g', 'r']:
        raise ValueError('tdvp-dense 原生态的局部基必须是 g/r')
    if list(map(int, state.get('order') or [])) != list(map(int, order)):
        raise ValueError('tdvp-dense 原生态的 order 必须与本次 mps_order 一致')
    tensors = [np.asarray(B, complex) for B in (state.get('tensors') or [])]
    S = [np.asarray(x, float) for x in (state.get('S') or [])]
    forms = [tuple(f) for f in (state.get('forms') or [])]
    if len(tensors) != n or len(S) != n + 1 or len(forms) != n:
        raise ValueError('tdvp-dense 原生态的张量/S/form 长度与 N 不匹配')
    for i, B in enumerate(tensors):
        if B.ndim != 3 or B.shape[1] != 2:
            raise ValueError('tdvp-dense 原生态 B[%d] 形状必须是 (chi,2,chi)' % i)
        if i == 0 and B.shape[0] != 1 or i == n - 1 and B.shape[2] != 1:
            raise ValueError('tdvp-dense 原生态必须开链（两端 bond=1）')
        if i + 1 < n and B.shape[2] != tensors[i + 1].shape[0]:
            raise ValueError('tdvp-dense 原生态相邻 bond 不连续')
    for i, s in enumerate(S):
        bond = tensors[i].shape[0] if i < n else 1
        if s.ndim != 1 or len(s) != bond:
            raise ValueError('tdvp-dense 原生态 S[%d] 长度 %d ≠ 该键 bond %d'
                             % (i, len(s), bond))
        if not np.isfinite(s).all() or np.any(s < 0.0):
            raise ValueError('tdvp-dense 原生态 S[%d] 必须是有限的非负值' % i)
    norm = float(state.get('norm', 0.0))
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError('tdvp-dense 原生态 norm 必须为有限正数')
    from .tdvp_dense import DenseMPS           # lazy: avoids an import cycle
    mps = DenseMPS(tensors, S, forms)
    mps.norm = norm
    return mps


def to_h5(state, path):
    import h5py
    n = len(state['order'])
    with h5py.File(str(path), 'w') as handle:
        handle.attrs['backend'] = 'tdvp-dense'
        handle.attrs['version'] = 1
        handle.attrs['local_basis'] = 'g,r'      # h5py 属性不支持 <U 字符串数组
        handle.attrs['order'] = np.asarray(state['order'], int)
        handle.attrs['n_atoms'] = int(n)
        handle.attrs['norm'] = float(state.get('norm') or 0.0)
        if state.get('charge_sector') is not None:
            handle.attrs['charge_sector'] = int(state['charge_sector'])
        charges = state.get('charges')
        if charges is not None:
            handle.attrs['n_charge_bonds'] = len(charges)
            for i, x in enumerate(charges):
                handle.create_dataset('q%d' % i, data=np.asarray(x, np.int64))
        for i, tensor in enumerate(state['tensors']):
            handle.create_dataset('B%d' % i, data=np.asarray(tensor, complex))
        for i, values in enumerate(state['S']):
            handle.create_dataset('S%d' % i, data=np.asarray(values, float))
        for i, form in enumerate(state['forms']):
            handle.create_dataset('form%d' % i, data=np.asarray(form, float))


def from_h5(path):
    import h5py
    with h5py.File(str(path), 'r') as handle:
        order = [int(x) for x in np.asarray(handle.attrs['order']).reshape(-1)]
        n = len(order)
        state = dict(kind='mps', backend='tdvp-dense', version=1,
                     order=order, local_basis=['g', 'r'], n_atoms=int(n),
                     norm=float(handle.attrs['norm']),
                     tensors=[np.asarray(handle['B%d' % i], complex) for i in range(n)],
                     S=[np.asarray(handle['S%d' % i], float) for i in range(n + 1)],
                     forms=[tuple(float(x) for x in
                                  np.asarray(handle['form%d' % i], float).reshape(-1))
                            for i in range(n)])
        if 'charge_sector' in handle.attrs:
            state['charge_sector'] = int(handle.attrs['charge_sector'])
        if 'n_charge_bonds' in handle.attrs:
            nb = int(handle.attrs['n_charge_bonds'])
            state['charges'] = [np.asarray(handle['q%d' % i], np.int64)
                                for i in range(nb)]
    validate(state, n, order)          # structure has exactly one implementation
    return state
