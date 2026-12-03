"""Configuration shared by RunSpec and the direct TN entry point."""
import numpy as np


EXTERNAL_KEYS = {
    'mass_kg', 'bbr_temperature_K', 'gravity_m_s2', 'initial_mI', 'thermal_K',
    'prepare', 'recapture', 'sigma_um', 'center_um', 'k0_xyz_per_um',
    'box_um', 'absorber', 'n_traj', 'seed', 'traj_batch', 'gpu', 'nyquist_sigma', 'subspace',
}
PREPARE_KEYS = {'depth_uk', 'waist_um', 'wavelength_nm', 'direction', 'tol', 'halton_offset'}
RECAPTURE_KEYS = {'trap', 'field', 'photon_order', 'phase_space', 'bound_modes'}
TRAP_KEYS = {'wavelength_nm', 'intensity_mwcm2', 'waist_um', 'direction', 'origin_um',
             'phase_rad', 'pol', 'elliptical'}
PHASE_SPACE_KEYS = {'criterion', 'temperature_K', 'potential_samples', 'population_coverage'}
BOUND_SOLVER_KEYS = {'fft_workers', 'inverse_mode', 'inverse_rtol', 'spectral_backend'}
BOUND_KEYS = BOUND_SOLVER_KEYS | {
    'anchor', 'amplitude', 'edge_tolerance', 'max_modes', 'state_labels', 'reduction',
    'probability_tolerance',
}


def _check_keys(spec, keys, path):
    if not isinstance(spec, dict):
        raise ValueError('%s 须为对象' % path)
    unknown = spec.keys() - keys
    if unknown:
        raise ValueError('%s 不认识这些配置：%s' % (path, ', '.join(sorted(unknown))))


def integer(value, name, *, minimum):
    if not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_)) or value < minimum:
        raise ValueError('%s 须为大于等于 %d 的整数' % (name, minimum))
    return int(value)


def validate_external(external, *, compiled=False):
    _check_keys(external, EXTERNAL_KEYS, 'TN external')
    if external.get('subspace', 'exact') not in ('exact', 'off'):
        raise ValueError("TN external.subspace 须为 'exact' 或 'off'")
    if external.get('gpu') is not None and not isinstance(external['gpu'], (bool, np.bool_)):
        raise ValueError('TN external.gpu 须为布尔值')
    for key, minimum in (('n_traj', 1), ('traj_batch', 1), ('seed', 0)):
        if key in external:
            integer(external[key], 'external.' + key, minimum=minimum)

    prep = external.get('prepare')
    if prep is not None:
        _check_keys(prep, PREPARE_KEYS, 'TN prepare')
        if 'depth_uk' not in prep:
            raise ValueError('TN prepare 需要 depth_uk')
        if any(external.get(key) is not None for key in ('sigma_um', 'center_um', 'k0_xyz_per_um')):
            raise ValueError('TN 自由高斯波包参数与阱热制备互斥')
        if 'halton_offset' in prep:
            integer(prep['halton_offset'], 'prepare.halton_offset', minimum=0)

    capture = external.get('recapture')
    if capture is None:
        return
    _check_keys(capture, RECAPTURE_KEYS | ({'_compiled_trap'} if compiled else set()), 'TN recapture')
    trap, field = capture.get('trap'), capture.get('field')
    if (trap is not None and field is not None
            or trap is None and field is None and '_compiled_trap' not in capture):
        raise ValueError('TN recapture 须选择独立的 trap 或已定义场的 field')
    if trap is not None:
        _check_keys(trap, TRAP_KEYS, 'TN recapture.trap')
    if 'photon_order' in capture:
        integer(capture['photon_order'], 'recapture.photon_order', minimum=1)
    phase, bound = capture.get('phase_space'), capture.get('bound_modes')
    if (phase is None) == (bound is None):
        raise ValueError('TN recapture 须选择 phase_space 或 bound_modes')
    if phase is not None:
        _check_keys(phase, PHASE_SPACE_KEYS, 'TN recapture.phase_space')
        criterion = phase.get('criterion', 'sharp')
        if criterion not in ('sharp', 'acceptance'):
            raise ValueError('TN recapture.phase_space.criterion 须为 sharp 或 acceptance')
        if 'temperature_K' in phase and criterion != 'acceptance':
            raise ValueError('recapture.phase_space.temperature_K 只适用于 acceptance 判据')
        if not 0. < float(phase.get('population_coverage', .999)) <= 1.:
            raise ValueError('recapture.phase_space.population_coverage 须在 (0,1] 内')
        if 'potential_samples' in phase:
            integer(phase['potential_samples'], 'recapture.phase_space.potential_samples', minimum=8)
    else:
        _check_keys(bound, BOUND_KEYS, 'TN recapture.bound_modes')
        if 'amplitude' in bound and trap is not None:
            raise ValueError('独立的读出阱请用 trap.intensity_mwcm2 设置光强')
        if 'probability_tolerance' in bound:
            tolerance = bound['probability_tolerance']
            if isinstance(tolerance, (bool, np.bool_)) or not 0. < float(tolerance) < .5:
                raise ValueError('recapture.bound_modes.probability_tolerance 须在 (0,0.5) 内')
            unused = bound.keys() & ((BOUND_SOLVER_KEYS - {'fft_workers'})
                                     | {'edge_tolerance', 'max_modes', 'reduction'})
            if unused:
                raise ValueError('TN 直接谱投影不使用这些求模选项：%s' % ', '.join(sorted(unused)))
            return
        inverse = bound.get('inverse_mode', 'schur')
        if inverse not in ('schur', 'krylov'):
            raise ValueError('recapture.bound_modes.inverse_mode 须为 schur 或 krylov')
        if 'inverse_rtol' in bound:
            if inverse != 'krylov' or not 0. < float(bound['inverse_rtol']) < 1.:
                raise ValueError('recapture.bound_modes.inverse_rtol 只用于 krylov，取值须在 (0,1)')
        spectral = bound.get('spectral_backend', 'scipy')
        if spectral not in ('scipy', 'torch'):
            raise ValueError('recapture.bound_modes.spectral_backend 须为 scipy 或 torch')
        if 'fft_workers' in bound and spectral != 'scipy':
            raise ValueError('recapture.bound_modes.fft_workers 只用于 scipy')
        if 'max_modes' in bound:
            integer(bound['max_modes'], 'recapture.bound_modes.max_modes', minimum=1)
        if bound.get('reduction') is not None:
            _check_keys(bound['reduction'], {'window_ns', 'tolerance', 'fallback_exact'},
                        'TN recapture.bound_modes.reduction')
