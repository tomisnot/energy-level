"""Phase-space recapture from the TN laboratory state."""
import numpy as np
import torch
from scipy.constants import c, h, k as kb
from scipy.special import erf

from src.core.grid_fields import _assemble_grid_fields
from src.core.grid_phase_space import PhaseSpaceReadout

from . import tn


def _trap_field(states, fields, spec):
    trap = spec.get('trap')
    if trap is None:
        matches = [f for f in fields if f.get('label') == spec.get('field')]
        if len(matches) != 1 or (matches[0].get('space') or {}).get('kind') != 'gaussian':
            raise ValueError('tn recapture.field 须唯一指向一束高斯阱光')
        return matches[0]
    from src.core import protocol, waveforms
    from src.core.field_build import build_fields_exact

    intensity = trap.get('intensity_mwcm2', trap.get('intensity'))
    wavelength = trap.get('wavelength_nm')
    if intensity is None or wavelength is None:
        raise ValueError('tn recapture.trap 需要 intensity_mwcm2 与 wavelength_nm')
    wave = dict(name='trap', freq_mhz=c * 1e3 / float(wavelength),
                intensity=float(intensity), pol=trap.get('pol', '椭圆偏'),
                elliptical=trap.get('elliptical', dict(alpha_deg=0, theta_deg=0, eps_deg=0)),
                env=['square', -1e12, 0, 1, 1e12],
                space=dict(kind='gaussian', w0_um=float(trap.get('waist_um', 1.)),
                           direction=trap.get('direction', [0., 0., 1.])))
    cache = protocol.make_cache('Rubidium87')
    return build_fields_exact(cache, states, waveforms.restore_waves([wave]), spatial=True)[0]


class Recapture:
    def __init__(self, states, fields, model, spec, temperature):
        options = spec['phase_space']
        options = options if isinstance(options, dict) else {}
        self.criterion = options.get('criterion', 'sharp')
        if self.criterion not in ('sharp', 'acceptance'):
            raise ValueError('tn recapture.phase_space.criterion 须为 sharp 或 acceptance')
        trap = _trap_field(states, fields, spec)
        labels = spec.get('state_labels')
        wanted = [i for i, s in enumerate(states) if labels is None or s.get('label') in labels]
        if not wanted:
            raise ValueError('tn recapture.state_labels 未匹配任何态')
        geometry, _, ops = _assemble_grid_fields(
            [trap], model.energies, dict(M=model.order_for([trap])), model.g)
        targets = geometry['p_center'] * len(states) + np.asarray(wanted)
        _, raising, profile = ops[0]
        profile = np.broadcast_to(profile, model.shape)
        # The shared object's precomputed acceptance divides by sigma_v at T=0.
        # The TN response below handles that limit directly from its depth table.
        with np.errstate(divide='ignore', invalid='ignore'):
            rd = PhaseSpaceReadout(
                model.g, geometry['diag'], raising, targets, profile,
                temperature_K=options.get('temperature_K', temperature),
                mass_kg=model.g['mass_kg'], samples=int(options.get('samples', 96)))
        depth = rd.depth_per_point_mhz
        response = depth
        if self.criterion == 'acceptance':
            # Thermal acceptance uses the same componentwise erf rule at each
            # point. Construct it with the trailing state axis of the depth table.
            kt = kb * rd.temperature_K / (h * 1e6)
            response = erf(np.sqrt(depth / kt))**3 if kt > 0. else (depth > 0.).astype(float)
        self.response = torch.as_tensor(np.ascontiguousarray(response), device=model.device)
        self.columns = torch.as_tensor(wanted, dtype=torch.long, device=model.device)
        self.coeff = model.coeff
        self.k = model.k
        self.report = dict(stage='recapture', kind='phase_space', criterion=self.criterion,
                           field=spec.get('field', trap.get('label')), depth_mhz=rd.depth_mhz.tolist(),
                           temperature_K=float(rd.temperature_K),
                           sigma_v_m_per_s=float(rd.sigma_v),
                           states=[states[i].get('label', str(i)) for i in wanted])
        if self.criterion == 'sharp':
            self.report['momentum_statistic'] = 'squared_trajectory_mean'

    def estimate(self, laboratory, norm):
        """One z slice at a time, with the internal projection applied once."""
        x, y, z, internal = laboratory
        b, _, nx, rx = x.shape
        ny = y.shape[2]
        xy = x[:, 0] @ y.reshape(b, rx, -1)
        xy = xy.reshape(b, nx * ny, y.shape[-1])
        selected = internal.index_select(2, self.columns)[..., 0]
        total = x.real.new_zeros(b)
        if self.criterion == 'sharp':
            momentum = tn.fft(laboratory)
            safe_norm = torch.where(norm > 0., norm, 1.)
            kinetic = self.coeff * sum(
                ((tn.marginal(momentum, axis) * k).sum(1) / safe_norm).square()
                for axis, k in enumerate(self.k))
        for i in range(z.shape[2]):
            amplitudes = xy @ (z[:, :, i] @ selected)
            density = amplitudes.abs().square().reshape(b, nx, ny, -1)
            response = self.response[:, :, i]
            if self.criterion == 'sharp':
                response = response[None] > kinetic[:, None, None, None]
            total += (density * response).sum(dim=(1, 2, 3))
        return total
