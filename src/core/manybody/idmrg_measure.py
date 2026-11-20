"""Shared infinite-state normalization and transfer measurements."""
from __future__ import annotations

import numpy as np

_CANONICAL_TARGET = 1e-10  # TeNPy's default final canonical error threshold.
_VALIDATION_TOL = 1e-7     # EL's maximum canonical/transfer error.


def _canonical_error(psi):
    # An active density-matrix mixer may leave a non-vector Schmidt matrix.
    # Such a state must be put in canonical form before exposing its spectrum.
    if any(not isinstance(psi.get_SL(i), np.ndarray) or psi.get_SL(i).ndim != 1
           for i in range(psi.L)):
        return float('inf')
    try:
        return float(np.max(psi.norm_test()))
    except ValueError:
        # get_theta cannot supply canonical forms if the output is still in
        # an unconstrained gauge; canonicalize to obtain those forms.
        return float('inf')


def _transfer_diagnostics(psi):
    from tenpy.networks.mps import TransferMatrix

    transfer = TransferMatrix(psi, psi, charge_sector=0, form='B')
    is_product_cut = min(psi.chi, default=1) == 1
    if is_product_cut:
        values, _ = transfer.eigenvectors(num_ev=1, which='LM')
        return float(abs(values[0] - 1.)), 0.
    # Use the same neutral sector, ordering and units as MPS.correlation_length:
    # transfer eigenvalues cover a whole unit cell; xi is in MPS site units.
    try:
        values, _ = transfer.eigenvectors(num_ev=2, which='LM')
    except Exception:  # noqa: BLE001 - correlation length is optional.
        values, _ = transfer.eigenvectors(num_ev=1, which='LM')
    error = float(abs(values[0] - 1.))
    xi = None
    if len(values) >= 2 and abs(values[0]) > 0:
        with np.errstate(divide='ignore', invalid='ignore'):
            xi = float(-psi.L / np.log(abs(values[1] / values[0])))
    return error, xi


def finalize_infinite_mps(psi):
    """Return a canonical copy, canonical error, transfer error, and optional xi.

    The engine normally returns a canonical MPS already. Preserve it if its
    Schmidt values, local norm checks, and neutral transfer normalization pass.
    Otherwise run TeNPy's full canonicalization and apply EL's original guard.
    """
    if psi.finite:
        raise ValueError('无限 MPS 诊断不接受有限态')
    psi = psi.copy()
    psi.norm = 1.
    canonical = _canonical_error(psi)
    verified = np.isfinite(canonical) and canonical <= _CANONICAL_TARGET
    if verified:
        transfer, xi = _transfer_diagnostics(psi)
        if np.isfinite(transfer) and transfer <= _VALIDATION_TOL:
            return psi, canonical, transfer, xi
    psi.canonical_form(renormalize=False)
    psi.norm = 1.
    canonical = _canonical_error(psi)
    transfer, xi = _transfer_diagnostics(psi)
    if (not np.isfinite(canonical + transfer)
            or max(canonical, transfer) > _VALIDATION_TOL):
        raise ValueError('无限 MPS 正则形式或转移矩阵未归一：%.3g / %.3g'
                         % (canonical, transfer))
    return psi, canonical, transfer, xi
