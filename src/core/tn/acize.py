"""Optional far-detuned approximation used when compiling the TN Hamiltonian."""
import numpy as np

from src.core.evolve_util import CONV


def _optical_window(field, duration):
    waveform = field.get('waveform')
    owner = getattr(waveform, '__self__', None)
    envelope = getattr(owner, 'envelope', waveform)
    start = getattr(envelope, 'start_ns', None)
    fall = getattr(envelope, 'fall_start_ns', None)
    if start is not None and fall is not None:
        width = abs(float(fall) - float(start))
        return min(duration, width)
    sigma = getattr(envelope, 'sigma_ns', None)
    return min(duration, 6. * abs(float(sigma))) if sigma is not None else duration


def _pair_shift(amplitude, gap, carrier, order=10):
    """Signed shift of the first state's central mode in a two-level Floquet matrix."""
    sidebands = np.arange(-order, order + 1)
    energies = sidebands[:, None] * carrier + np.array([0., abs(gap)])
    matrix = np.diag(energies.ravel())
    ground = 2 * np.arange(len(sidebands) - 1)
    excited = ground + 1
    for i, j in ((ground, excited + 2), (ground + 2, excited)):
        matrix[i, j] = matrix[j, i] = 0.5 * amplitude
    eigvals, eigvecs = np.linalg.eigh(matrix)
    mode = np.abs(eigvecs[2 * order]).argmax()
    return float(eigvals[mode]) if gap > 0. else -float(eigvals[mode])


def acize(energies, fields, *, T_ns, eps):
    """Fold far off-resonant pairs into shifts at unit field amplitude."""
    gap = energies[None, :] - energies[:, None]
    compiled, shifts, reports = [], [], []
    for field in fields:
        coupling = np.asarray(field['A']).copy()
        analytic = np.asarray(field.get('A_plus', coupling), complex).copy()
        amplitude = np.abs(coupling)
        carrier = float(field['omega_L_mhz'])
        window = _optical_window(field, T_ns)
        detuning = np.minimum(np.abs(gap - carrier), np.abs(gap + carrier))
        ratio = amplitude / np.maximum(detuning, 1e-300)
        phase = CONV * window * amplitude**2 / np.maximum(np.maximum(amplitude, detuning), 1e-300)
        live = phase > 1e-4
        far = (detuning > 10. * amplitude) & (ratio < eps)
        pair = np.triu(amplitude > 1e-9, 1)
        folded = pair & live & far
        dropped = pair & ~live
        retained = pair & live & ~far
        shift = np.zeros_like(energies)
        for i, j in zip(*np.nonzero(folded)):
            delta = _pair_shift(amplitude[i, j], gap[i, j], carrier)
            shift[i] += delta
            shift[j] -= delta
        removed = folded | dropped
        removed = removed | removed.T
        coupling[removed] = analytic[removed] = 0.
        compiled.append(dict(field, A=coupling, A_plus=analytic))
        shifts.append(shift)
        reports.append(dict(label=field.get('label') or field.get('name'),
                            omega_mhz=carrier, window_ns=float(window),
                            n_ac=int(folded.sum()), n_drop=int(dropped.sum()),
                            n_keep=int(retained.sum()),
                            max_lambda=float(np.max(ratio, where=folded, initial=0.)),
                            max_kept_mhz=float(np.max(amplitude, where=retained, initial=0.)),
                            shift_min_mhz=float(shift.min()), shift_max_mhz=float(shift.max())))
    return compiled, shifts, reports
