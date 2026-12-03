"""Sparse lifts of one-atom field operators to the two-atom basis."""
import scipy.sparse as sp

from .field_build import coupling_matrix, fixed_position_fields, group_by_freq


def lift_side_operator(matrix, n, side):
    """Lift a complex one-atom term to A⊗I or I⊗B without a dense pair array."""
    operator = sp.csr_matrix(matrix, dtype=complex)
    if operator.shape != (n, n):
        raise ValueError('场耦合矩阵维度与单原子基组不一致')
    identity = sp.eye(n, format='csr')
    operands = (operator, identity) if side == 'A' else (identity, operator)
    return sp.kron(*operands, format='csr')


def lift_pair_fields(fields_A, fields_B, n):
    """Lift the two sets of point-atom fields, retaining each waveform."""
    lifted = []
    for side, fields in (('A', fields_A), ('B', fields_B)):
        for field in fixed_position_fields(fields or []):
            matrix = lift_side_operator(coupling_matrix(field), n, side)
            if matrix.nnz:
                lifted.append(dict(field, A_plus=matrix))
    return lifted


def _pair_groups(fields_A, fields_B):
    fields = [*(fields_A or []), *(fields_B or [])]
    if not fields:
        return [], None
    if any(field.get('kind') != 'exact' for field in fields):
        raise ValueError('Sambe 两体只支持固定载频场')
    n = coupling_matrix(fields[0]).shape[0]
    groups = group_by_freq(lift_pair_fields(fields_A, fields_B, n))
    return [dict(omega_mhz=g['omega_mhz'], K2_w=g['As'], envs_w=g['envs']) for g in groups], n
