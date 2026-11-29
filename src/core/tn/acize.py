"""Optional far-detuned approximation used when compiling the TN Hamiltonian.

判据与位移公式与 mixed 引擎的 acize_physical（evolve_mixed.py）同源：

  * 分类只用无量纲 r = |Ω| / ω（不看失谐），r > r_crit 的远强对剔除；
  * 每一对被剔除的对都补 far-SOS 二阶位移 −A²·ν/[2(ν²−ω²)]，一个不漏；
  * 位移随 env(t)² 时变（由 tte._terms 的 power=2 承载）。

早期版本用 detuning/phase 混合判据，把"远失谐但相位小"的对直接 drop 且
不补位移 —— 静默丢了物理（绿线 6P↔60S 折叠后 STIRAP 失效）。这里改正。
"""
import numpy as np

from src.core.coupling import R_CRIT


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


def far_pair_shift(amplitude, gap, omega):
    """far-SOS 二阶 AC 位移（MHz）：−A²·ν/[2(ν²−ω²)]，ν=E_upper−E_lower。

    与 evolve_mixed.far_sos_pair_shift 同一公式；ω→0 的静态极限为 −A²/(2ν)，
    符号与二阶微扰一致。ν²≈ω²（近共振）时不该走这里（分类会保留它）。
    """
    nu = float(gap)
    return -(float(amplitude) ** 2) * nu / (nu ** 2 - omega ** 2) / 2.0


def acize(energies, fields, *, T_ns, eps=None, r_crit=None):
    """远强对 AC 化（与 mixed.acize_physical 同判据）。

    返回 (compiled_fields, shifts, reports)：
      compiled_fields[f]：剔除远强对后的光场（A / A_plus 同步置零）
      shifts[f]：第 f 个光场的 N 维位移向量（配 tte 的 env² 时变对角）
    """
    crit = float(R_CRIT) if r_crit is None else float(r_crit)
    energies = np.asarray(energies, float)
    N = len(energies)
    compiled, shifts, reports = [], [], []
    for field in fields:
        coupling = np.asarray(field['A']).copy()
        analytic = np.asarray(field.get('A_plus', coupling), complex).copy()
        amplitude = np.abs(coupling)
        omega = float(field['omega_L_mhz'])
        window = _optical_window(field, T_ns)

        # 分类：r=|Ω|/ω，与失谐无关；只有远强对才折叠。
        ratio = np.divide(amplitude, omega, out=np.zeros_like(amplitude),
                          where=omega != 0)
        far = (ratio > crit) & (amplitude > 1e-9)
        pair = np.triu(far, 1)

        shift = np.zeros(N)
        for i, j in zip(*np.nonzero(pair)):
            delta = far_pair_shift(amplitude[i, j], energies[j] - energies[i], omega)
            shift[i] += delta
            shift[j] -= delta
        removed = pair | pair.T
        coupling[removed] = analytic[removed] = 0.

        compiled.append(dict(field, A=coupling, A_plus=analytic))
        shifts.append(shift)
        reports.append(dict(label=field.get('label') or field.get('name'),
                            omega_mhz=omega, window_ns=float(window),
                            n_ac=int(pair.sum()), n_drop=0,
                            n_keep=int(np.triu(amplitude > 1e-9, 1).sum() - pair.sum()),
                            max_lambda=float(np.max(ratio, where=pair, initial=0.)),
                            max_kept_mhz=float(np.max(amplitude, where=~pair, initial=0.)),
                            shift_min_mhz=float(shift.min()), shift_max_mhz=float(shift.max())))
    return compiled, shifts, reports
