"""Optional second-order reduction of isolated, off-resonant driven pairs."""
import numpy as np

from .field_build import coupling_matrix, env_span


def fold_detuned_pairs(energies, fields, *, max_mixing, duration=None, decaying=None):
    """Return reduced fields, light shifts and diagnostics for a solver.

    An isolated pair can be dressed by one constant beam only. Connected pairs
    and modulated fields stay explicit to retain Raman paths and sidebands.
    Pairs with radiative rates also stay explicit to retain their scattering.
    The eliminated micromotion is of order |Ω/(2δ)|.
    """
    mixing = float(max_mixing)
    if not np.isfinite(mixing) or not 0. <= mixing < 1.:
        raise ValueError('AC 混合阈值须在 [0, 1)')
    n = len(energies)
    if mixing == 0.:
        return fields, [np.zeros(n) for _ in fields], []
    decaying = np.zeros(n, dtype=bool) if decaying is None else np.asarray(decaying, dtype=bool)
    matrices = [coupling_matrix(field) for field in fields]
    degree = np.zeros(n, int)
    for matrix in matrices:
        degree += ((matrix != 0.) | (matrix.T != 0.)).sum(axis=1)
    energies = np.asarray(energies, float)
    out, shifts, report = [], [], []
    for field, original in zip(fields, matrices):
        matrix = original.copy()
        shift = np.zeros(n)
        n_folded = 0
        max_ratio = 0.
        frequency = float(field.get('omega_L_mhz', 0.))
        waveform = field.get('waveform')
        span = ((1., 1.) if waveform is None else
                env_span(waveform, 0., duration, fallback=False) if duration else None)
        if frequency > 0. and span is not None and span[0] == span[1]:
            peak = abs(span[0])
            edge = (matrix != 0.) | (matrix.T != 0.)
            for i, j in zip(*np.nonzero(np.triu(edge, 1))):
                if degree[i] != 1 or degree[j] != 1 or decaying[i] or decaying[j]:
                    continue
                # Each entry raises the photon index. Its adjoint lowers it.
                rabi = 0.5 * np.abs(matrix[[j, i], [i, j]])
                gap = energies[j] - energies[i]
                detuning = np.array([gap - frequency, -gap - frequency])
                active = rabi > 0.
                detuning = detuning[active]
                rabi = rabi[active]
                if np.any(detuning == 0.):
                    continue
                ratio = float(np.max(peak * rabi / np.abs(detuning)))
                if ratio > mixing:
                    continue
                # The second entry dresses j as source rather than i.
                delta = float(np.sum((np.array([-1., 1.])[active] * rabi**2) / detuning))
                shift[i] += delta
                shift[j] -= delta
                matrix[i, j] = matrix[j, i] = 0.
                n_folded += 1
                max_ratio = max(max_ratio, ratio)
        out.append(dict(field, A_plus=matrix) if n_folded else field)
        shifts.append(shift)
        report.append(dict(label=field.get('label'), omega_mhz=frequency, n_ac=n_folded,
                           max_mixing=max_ratio, shift_min_mhz=float(shift.min()),
                           shift_max_mhz=float(shift.max())))
    return out, shifts, report
