"""Quantum release and bound projection in one static Floquet dressed band."""
import numpy as np
from scipy.constants import c, h, hbar, k
from scipy.sparse import diags, kronsum
from scipy.sparse.linalg import expm_multiply
from scipy.special import eval_genlaguerre, gammaln

from . import static_atom as atom
from .calibrated_readout import CalibratedReadout
from .spectral_projector import estimate_projector as _estimate_projector


def capture_band(cache, field, ground, magnetic_field, *, photons=1):
    """Obtain the capture band from EL's multi-level static Floquet solver."""
    space = field.space or {}
    if space.get('kind') != 'gaussian' or field.pol != 'π':
        raise ValueError('thermal_rr 需要高斯 π 偏振阱光')
    group = dict(n=5, l=0, j=.5, Fs=[[ground['F'], ground['mF']]])
    key = (5, 0, .5, 'F=%.1f, m_F=%+.1f' % (ground['F'], ground['mF']), 0)
    intensity = float(field.intensity_mwcm2) * np.linspace(0., 1., 9)
    address = dict(enabled=True, polarization=field.pol, frequency_hz=field.freq_mhz * 1e6)
    _, shifts = atom.direct_ac_stark_sweep(cache, [group], address, magnetic_field,
                                          intensity, n_photon=photons, sos_n_window=0)
    shift = np.asarray(shifts[key]) - shifts[key][0]
    if not np.all(np.diff(shift) < 0.):
        raise ValueError('thermal_rr 目标 Floquet 支须具有单调吸引势')
    waist = float(space['w0_um'])
    return dict(fraction=np.linspace(0., 1., len(shift)), shift_mhz=shift,
                waist_um=waist, rayleigh_um=np.pi * waist**2 * field.freq_mhz / c,
                intensity_mwcm2=float(field.intensity_mwcm2))


def _free_scale(omega, t):
    phase = np.arctan(omega * t)
    return np.hypot(1., omega * t), phase


def _free_basis(r, z, dr, dz, t, omega, mass, radial, axial, m):
    wr, wz = omega
    br, pr = _free_scale(wr, t)
    bz, pz = _free_scale(wz, t)
    ar = np.sqrt(hbar / (mass * wr)) * 1e6 * br
    az = np.sqrt(hbar / (mass * wz)) * 1e6 * bz
    rr = (r / ar)**2
    zz = z / az
    rp = np.exp((-.5+.5j*wr*t) * rr) * rr**(.5*m) * np.sqrt(r*dr)/ar
    nr = np.arange(radial)
    nz = np.arange(axial)
    rnorm = np.exp(.5*(np.log(2.)+gammaln(nr+1.)-gammaln(nr+m+1.))
                   -1j*(2*nr+m+1)*pr)
    rm = rp[:,None]*eval_genlaguerre(nr[None,:],m,rr[:,None])*rnorm
    zm = np.empty((len(z),axial))
    zm[:,0] = np.pi**(-.25)*np.exp(-.5*zz**2)*np.sqrt(dz/az)
    if axial > 1:
        zm[:,1] = np.sqrt(2.)*zz*zm[:,0]
    for n in range(2,axial):
        zm[:,n] = np.sqrt(2./n)*zz*zm[:,n-1]-np.sqrt((n-1.)/n)*zm[:,n-2]
    zm = zm*np.exp(.5j*wz*t*zz[:,None]**2-1j*(nz+.5)*pz)
    return rm, zm


def _radial_kinetic(r, dr, coefficient, m, order):
    diag = np.full(len(r), 2*coefficient/dr**2)
    off = -coefficient/dr**2 * (r[:-1]+.5*dr)/np.sqrt(r[:-1]*r[1:])
    radial = diags([off, diag, off], [-1,0,1], format='csr')
    if order == 4:
        radial += (radial @ radial)*(dr**2/(12*coefficient))
    return radial + diags(coefficient*m*m/r**2,format='csr')


def _raise_capture_field(vectors, kinetic, spatial_intensity, band, rise_ns, max_step_ns,
                         check_cancel):
    """Evolve while optical power rises with a half-cosine envelope."""
    if rise_ns == 0.:
        return vectors
    steps = int(np.ceil(rise_ns/max_step_ns))
    dt = rise_ns/steps
    phase = -2j*np.pi*1e-3*dt
    propagator = phase*kinetic
    trace = propagator.diagonal().sum()
    trace_half = .5*trace
    vectors = expm_multiply(.5*propagator,vectors,traceA=trace_half)
    for step in range(steps):
        check_cancel()
        power = np.sin(.5*np.pi*(step+.5)/steps)**2
        shift = np.interp(power*spatial_intensity,band['fraction'],band['shift_mhz'])
        vectors *= np.exp(phase*shift)[:,None]
        if step+1 < steps:
            vectors = expm_multiply(propagator,vectors,traceA=trace)
    return expm_multiply(.5*propagator,vectors,traceA=trace_half)


def quantum_recapture(times_ns, mass, band, spec, *, check_cancel=lambda: None,
                      log=lambda *args: None):
    """Harmonic Gibbs state, exact free flight, sudden capture spectral readout."""
    omega = 2*np.pi*np.asarray(spec['frequencies_hz'],float)
    temp = float(spec['temperature_K'])
    times_ns = np.asarray(times_ns,float)
    if (times_ns.ndim != 1 or not len(times_ns)
            or np.any(~np.isfinite(times_ns)) or np.any(times_ns < 0.)):
        raise ValueError('thermal_rr 关阱时间须为有限非负数')
    if (omega.shape != (2,) or not np.all(np.isfinite(omega))
            or np.any(omega<=0) or not np.isfinite(temp) or temp<=0):
        raise ValueError('thermal_rr 需要正的温度和径向/轴向阱频')
    q_r, q_z = np.exp(-hbar*omega/(k*temp))
    radial = int(np.ceil(7*np.log(10)*k*temp/(2*hbar*omega[0])))
    axial = int(np.ceil(8*np.log(10)*k*temp/(hbar*omega[1])))
    radial_weights = q_r**np.arange(radial)
    axial_weights = q_z**(.5*np.arange(axial))
    radial_weights /= np.linalg.norm(radial_weights)
    axial_weights /= np.linalg.norm(axial_weights)
    level = np.arange(int(np.ceil(6*np.log(10)*k*temp/(hbar*omega[0])))+1)
    weight = (2-(level==0))*q_r**level
    weight /= weight.sum()
    samples = int(spec.get('samples',32))
    repeats = int(spec.get('repeats',2))
    orders = tuple(sorted(set(int(x) for x in spec.get('orders',[128,256]))))
    projector_backend = spec.get('projector_backend', 'cpu')
    dr = float(spec.get('spacing_um',.075))
    box = float(spec.get('box_um',11.))
    rise = float(spec.get('rise_ns',0.))
    ramp_step = float(spec.get('ramp_step_ns',25.))
    if not np.all(np.isfinite([rise,ramp_step])) or rise < 0 or ramp_step <= 0:
        raise ValueError('thermal_rr 的光镊上升时间必须非负且步长必须为正')
    if (samples < 1 or repeats < 2 or not orders or min(orders) < 2
            or not np.isfinite(dr) or not np.isfinite(box) or dr <= 0 or box <= dr):
        raise ValueError('thermal_rr 的采样或空间网格设置无效')
    fd_order = int(spec.get('fd_order',4))
    if fd_order not in (2,4):
        raise ValueError('thermal_rr 动能差分阶数须为 2 或 4')
    kinetic = (hbar*1e6)**2/(2*mass*h*1e6)
    sigma0 = np.sqrt(hbar/(2*mass*omega)*((1+np.array([q_r,q_z]))/
                     (1-np.array([q_r,q_z]))))*1e6
    rng = np.random.default_rng(int(spec.get('seed',71)))
    m_samples = np.stack([np.searchsorted(weight.cumsum(), (np.arange(samples)+rng.random(samples))/samples)
                          for _ in range(repeats)]).ravel()
    phases = np.exp(2j*np.pi*rng.random((len(m_samples),radial,axial)))
    phases *= radial_weights[None,:,None]*axial_weights[None,None,:]
    thresholds = np.array([-.05,0.,.05])
    probabilities = np.empty((len(times_ns),len(orders),len(thresholds),len(m_samples)))
    box_norm = np.empty((len(times_ns),len(m_samples)))
    angular_sectors = np.unique(m_samples)
    for i, tv in enumerate(times_ns*1e-9):
        nr, nz = np.ceil(np.minimum(box,np.maximum(1.5,5.2*sigma0*np.hypot(1.,omega*tv)))/dr).astype(int)
        r = (np.arange(nr)+.5)*dr
        z = (np.arange(2*nz)-nz+.5)*dr
        z2 = 1+(z/band['rayleigh_um'])**2
        fraction = np.exp(-2*r[:,None]**2/(band['waist_um']**2*z2))/z2
        potential = diags(np.interp(fraction,band['fraction'],band['shift_mhz']).ravel(),format='csr')
        axial_op = diags([-kinetic/dr**2,2*kinetic/dr**2,-kinetic/dr**2],
                        [-1,0,1],shape=(len(z),len(z)),format='csr')
        if fd_order == 4:
            axial_op += (axial_op @ axial_op)*(dr**2/(12*kinetic))
        for m in angular_sectors:
            motion = kronsum(axial_op,_radial_kinetic(r,dr,kinetic,m,fd_order),format='csr')
            op = motion+potential
            idx = np.flatnonzero(m_samples==m)
            rb, zb = _free_basis(r,z,dr,dr,tv,omega,mass,radial,axial,m)
            vectors = (rb@phases[idx]@zb.T).reshape(len(idx),-1).T.copy()
            vectors = _raise_capture_field(vectors,motion,fraction.ravel(),band,rise,
                                           ramp_step,check_cancel)
            estimates, norms = _estimate_projector(
                op, vectors, orders, thresholds, check_cancel, backend=projector_backend)
            for n, order in enumerate(orders):
                probabilities[i,n][:,idx] = estimates[order]
            box_norm[i,idx] = norms
        latest = probabilities[i,-1,1].mean()
        log('[quantum RR] %.3f µs capture %.7f norm %.7f' %
            (tv*1e6,latest,box_norm[i].mean()))
    averages = probabilities.mean(axis=3)
    final = probabilities[:,-1,1].reshape(len(times_ns),repeats,samples).mean(axis=2)
    return dict(bound=final.mean(axis=1), sem=final.std(axis=1,ddof=1)/np.sqrt(repeats),
                box_norm=box_norm.mean(axis=1), threshold_scan=averages[:,-1],
                order_scan=averages[:,:,1], orders=orders, rise_ns=rise,
                replicate_bound=final)


def evolve_thermal_rr(states, initial, times, external, *, progress_arr=None,
                      log=None, cancel=None):
    spec = external['thermal_rr']
    calibrated_readout = CalibratedReadout.from_external(external, thermal_rr=True)
    if external.get('gpu') and 'projector_backend' not in spec:
        spec = dict(spec, projector_backend='auto')
    scale = float(spec.get('detection_survival',1.))
    if not 0. <= scale <= 1.:
        raise ValueError('thermal_rr 探测存活因子须在 [0,1]')

    def check_cancel():
        if ((cancel is not None and cancel.is_set())
                or (progress_arr is not None and len(progress_arr)>1 and progress_arr[1])):
            raise RuntimeError('cancelled')

    completed = 0
    def report(message):
        nonlocal completed
        completed += 1
        if progress_arr is not None and len(progress_arr):
            progress_arr[0] = completed/len(times)
        if log:
            log(message)

    band = external['thermal_rr_band']
    result = quantum_recapture(times, external['mass_kg'], band, spec,
                               check_cancel=check_cancel, log=report)
    readout = {}
    if calibrated_readout is not None:
        readout['calibrated_readout'] = calibrated_readout.evaluate(result['bound'], result['sem'])
    result['probability'] = scale*result['bound']
    result['sem'] *= scale
    pops = np.zeros((len(times),len(states)))
    pops[:,initial] = 1.
    return dict(t=times,pops=pops,states=states,method='grid',
                backend='grid-thermal-rr',loss=np.zeros(len(times)),thermal_rr=result,
                warnings=['量子外态使用轴对称单一静态 Floquet 缀饰支'],
                error_report=dict(capture_shift_mhz=float(band['shift_mhz'][-1])), **readout)
