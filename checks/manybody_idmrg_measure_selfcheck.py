"""Infinite-state normalization and one-pass transfer diagnostics vs TeNPy."""
from pathlib import Path
import sys
from unittest.mock import patch
import warnings

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    from tenpy.algorithms.dmrg import TwoSiteDMRGEngine
    from tenpy.networks.mps import MPS, TransferMatrix
except ImportError:
    print('SKIP infinite transfer diagnostics: no TeNPy')
    raise SystemExit(0)

from src.core.manybody.idmrg import infinite_model
from src.core.manybody.idmrg_measure import finalize_infinite_mps


def run():
    from threadpoolctl import threadpool_limits

    spec = dict(cell=[{}, {}], terms=[
        dict(kind='pair', i=0, j=1, dx=0, op_i='P', op_j='M', coeff=1.),
        dict(kind='pair', i=0, j=1, dx=0, op_i='M', op_j='P', coeff=1.),
        dict(kind='pair', i=1, j=0, dx=1, op_i='P', op_j='M', coeff=0.3+.1j),
        dict(kind='pair', i=1, j=0, dx=1, op_i='M', op_j='P', coeff=0.3-.1j),
    ])
    model = infinite_model(spec, charge_sector=1)
    sites = model.lat.mps_sites()
    g, r = np.argsort(np.diag(sites[0].get_op('Nhat').to_ndarray()).real)
    initial = MPS.from_product_state(sites, [int(g), int(r)], bc='infinite',
                                     unit_cell_width=2, dtype=complex)
    with threadpool_limits(limits=1, user_api='blas'):
        _, ready = TwoSiteDMRGEngine(initial.copy(), model, dict(
            max_sweeps=10, min_sweeps=2, N_sweeps_check=2, mixer=False, combine=True,
            trunc_params=dict(chi_max=12, trunc_cut=1e-11))).run()
        assert min(ready.chi) > 1
        old = ready.copy()
        old.canonical_form(renormalize=False)
        old.norm = 1.
        old_error = abs(old.overlap(old, understood_infinite=True, charge_sector=0) - 1)
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', category=DeprecationWarning)
            old_xi = old.correlation_length()
        original = TransferMatrix.eigenvectors
        calls = []

        def count(transfer, *args, **kwargs):
            calls.append(kwargs.get('num_ev'))
            return original(transfer, *args, **kwargs)

        with patch.object(TransferMatrix, 'eigenvectors', count):
            new, canonical, transfer_error, xi = finalize_infinite_mps(old)
        assert calls == [2], calls
        assert canonical < 1e-10 and transfer_error < 1e-10 and old_error < 1e-10
        np.testing.assert_allclose(xi, old_xi, atol=1e-10)
        np.testing.assert_allclose(new.expectation_value('Nhat'), old.expectation_value('Nhat'))
        np.testing.assert_allclose(new.entanglement_entropy(), old.entanglement_entropy())

        def fail_second(transfer, *args, **kwargs):
            if kwargs.get('num_ev') == 2:
                raise RuntimeError('fixture: no second eigenvalue')
            return original(transfer, *args, **kwargs)

        with patch.object(TransferMatrix, 'eigenvectors', fail_second):
            _, canonical, trace, xi = finalize_infinite_mps(old)
            assert canonical < 1e-10 and trace < 1e-10 and xi is None

        initial.set_B(0, 1.13 * initial.get_B(0, form='B'), form='B')
        assert np.max(initial.norm_test()) > 1e-3
        _, canonical, trace, xi = finalize_infinite_mps(initial)
        assert canonical < 1e-7 and trace < 1e-7 and xi == 0
    print('PASS iDMRG transfer reuse, canonical repair, product and optional xi')


if __name__ == '__main__':
    run()
