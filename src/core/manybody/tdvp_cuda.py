"""Finite two-site CUDA TDVP with an explicit CPU/GPU SVD choice.

The benchmarked hybrid uses dtype=float32 (complex64 tensors), svd_device=cpu.
Native checkpoints share the existing tdvp-dense representation.
"""
import time

import numpy as np

from . import tdvp_dense as dense
from .backends import validate_time_capabilities
from .couplings import active_terms
from .dmrg import terms_from_calib
from .observables import normalize_pauli_strings, pauli_specs_to_mps_order
from .results import time_result
from .runtime import (RunCancelled, check_cancel, guard_local_norms,
                      reject_options, segment_drive, time_steps)
from .gpu_memory import (gpu_memory, release_all, release_if_fragmented,
                        reset_peak)


@time_result(approximation='two-site CUDA TDVP, Taylor/Lanczos local propagation')
def evolve_tdvp_cuda(calib, psi0=None, t_grid=None, Om=None, delta=None,
                     gamma=None, terms=None, segments=None, progress_arr=None,
                     log=None, chi_max=200, truncerr=1e-10, max_step_ns=0.1,
                     device='cuda', dtype='float32', svd_device='cuda',
                     svd_driver=None, taylor_tol=None, taylor_order=24,
                     krylov_dim=20, mps_order=None, return_state=False,
                     want_observables=True,
                     want_entropy=True, want_corr=False, link_pairs=None,
                     loops=None, pauli_strings=None, plan=None,
                     charge_sector=None, drive_interp='left', checkpoint_out=None,
                     checkpoint_every_ns=None, probe_steps=0, cancel=None,
                     memory_budget_mb=None, eta=None,
                     **kwargs):
    reject_options(kwargs)
    validate_time_capabilities('tdvp-cuda', segments=segments, plan=plan,
                              gamma=gamma, psi0=psi0, return_state=return_state,
                              charge_sector=charge_sector, mps_order=mps_order,
                              pauli_strings=pauli_strings)
    if want_corr or link_pairs or loops:
        raise ValueError('tdvp-cuda supports explicit Pauli strings, not corr/link_pairs/loops')
    import torch
    from . import tdvp_cuda_kernel as kernel
    target=torch.device(device)
    if target.type!='cuda' or not torch.cuda.is_available():
        raise RuntimeError('tdvp-cuda requires an available CUDA device')
    # 峰值从本次运行重新计：进程级峰值只增不减，会把上一次的峰值当成
    # 这一次还在涨。
    reset_peak(torch, target)

    dtypes={'float32':torch.complex64, 'complex64':torch.complex64,
            'float64':torch.complex128, 'complex128':torch.complex128}
    if dtype not in dtypes:
        raise ValueError('tdvp-cuda dtype must be float32/float64/complex64/complex128')
    if svd_device not in ('cpu','cuda'):
        raise ValueError('svd_device must be cpu or cuda')
    if svd_driver not in (None,'gesvd','gesvdj') or (svd_device=='cpu' and svd_driver is not None):
        raise ValueError('svd_driver applies only to CUDA SVD and must be gesvd/gesvdj')
    if isinstance(chi_max,bool) or int(chi_max)!=chi_max or chi_max<1:
        raise ValueError('chi_max must be a positive integer')
    if not np.isfinite(truncerr) or not 0<=truncerr<1:
        raise ValueError('truncerr must be a finite relative singular-value cutoff in [0,1)')
    if isinstance(taylor_order,bool) or int(taylor_order)!=taylor_order or taylor_order<1:
        raise ValueError('taylor_order must be a positive integer')
    if isinstance(krylov_dim,bool) or int(krylov_dim)!=krylov_dim or krylov_dim<1:
        raise ValueError('krylov_dim must be a positive integer')
    tdtype=dtypes[dtype]
    tolerance=(2e-7 if tdtype==torch.complex64 else 1e-10) if taylor_tol is None else float(taylor_tol)
    if not np.isfinite(tolerance) or tolerance<=0:
        raise ValueError('taylor_tol must be finite and positive')
    if max_step_ns is not None and (not np.isfinite(max_step_ns) or max_step_ns<=0):
        raise ValueError('max_step_ns must be finite and positive')
    # 把 manybody.memory_budget_mb 真正兑现成**分配器上限**。
    # 为什么必须做：缓存分配器的 reserved 会远大于 allocated 的峰值——实测 χ=256
    # 时 allocated 峰值 1.85 GB、reserved 却涨到 6.47 GB（超过 6 GB 显存），
    # 于是溢出到共享显存，每步 14.7 s；给上限后 reserved 3.93 GB、每步 7.6 s。
    # 注意：这是**进程级**设置，EL 同一时刻只跑一个 GPU 作业，所以可以接受；
    # 不给 budget 时（None）恢复成 1.0，保证"不设键 = 与改动前逐位一致"。
    budget_mb=None if memory_budget_mb is None else float(memory_budget_mb)
    if budget_mb is not None and (not np.isfinite(budget_mb) or budget_mb<=0):
        raise ValueError('memory_budget_mb 必须是正的有限数（MiB）')
    device_mb=torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory/2**20
    memory_fraction=1.0 if budget_mb is None else min(1.0,budget_mb/device_mb)
    torch.cuda.set_per_process_memory_fraction(memory_fraction)
    memory_info=(dict(memory_budget_mb=budget_mb, fraction=memory_fraction,
                      device_total_mb=device_mb) if budget_mb is not None else None)
    n=len(calib.get('atoms') or [])
    t=np.asarray(t_grid,float)
    if n<2 or t.ndim!=1 or len(t)<2 or not np.isfinite(t).all() or np.any(np.diff(t)<0):
        raise ValueError('tdvp-cuda requires N>=2 and a finite nondecreasing time grid')
    Om=np.zeros(n,complex) if Om is None else np.asarray(Om,complex)
    delta=np.zeros(n) if delta is None else np.asarray(delta,float)
    if drive_interp not in ('left','midpoint'):
        raise ValueError('drive_interp must be left or midpoint')
    if gamma is not None and (np.asarray(gamma).shape!=(n,) or not np.isfinite(gamma).all()):
        raise ValueError('gamma must be a finite array of length N')
    if Om.shape!=(n,) or delta.shape!=(n,) or not np.isfinite(Om).all() or not np.isfinite(delta).all():
        raise ValueError('Om/delta must be finite arrays of length N')
    selected=dict(calib,terms=list(active_terms(calib) if terms is None else terms))
    order,onsite,couplings,_=terms_from_calib(selected,Om,delta,np.zeros(n),order=mps_order)
    order=list(map(int,order))
    if isinstance(psi0,dict) and psi0.get('kind')=='mps':
        initial=dense._load_dense_state(psi0,n,order)
        if abs(initial.norm-1.)>1e-8:
            raise ValueError('tdvp-cuda requires a normalized native checkpoint')
        if any(not np.isfinite(b).all() for b in initial.B):
            raise ValueError('Native MPS tensors must be finite')
        if any(len(f)!=2 or not np.isfinite(f).all() for f in initial.form):
            raise ValueError('Native MPS forms must be finite pairs')
        psi0_conversion=dict(mode='native',n_terms=1,
                             max_bond=int(max(len(s) for s in initial.S)),
                             trunc_err=0.0,exact=True,order=list(order))
    else:
        initial,psi0_conversion=dense.dense_state_from_spec(
            psi0,n,order,chi_max=int(chi_max),truncerr=truncerr)
    real_dtype=torch.float32 if tdtype==torch.complex64 else torch.float64
    mps=kernel.TorchMPS([torch.tensor(b,dtype=tdtype,device=target) for b in initial.B],
                        [torch.tensor(s,dtype=real_dtype,device=target) for s in initial.S],initial.form)
    use_segments=bool(segments)
    # 两体 MPO 固定；时间依赖的单体项每步现加（控制点再密也不重建/重算环境）。
    matrices=dense.build_mpo([(0.0,0j)]*n if use_segments else onsite,couplings,n)
    mpo=[torch.as_tensor(w,dtype=tdtype,device=target) for w in matrices]
    lp,rp=kernel.init_env(mps,mpo)
    from .observables import eta_pattern
    eta_eff=eta_pattern(calib,n,eta) if want_observables else None
    W_xy=(dense.exchange_mpo(calib,n,order=order) if want_observables else None)

    def _local_at(mid):
        om_k,de_k=segment_drive(mid,segments,n,interp=drive_interp)
        if not np.any(np.asarray(om_k)):
            # 纯对角（Ω=0，只有光移位）：只把两个对角元交下去，matvec 里退化成一次
            # 广播乘。旧的 2×2 写法每个 Taylor 阶要多 4 次算子派发（reshape/einsum/
            # reshape/add），161 次局域传播 × 约 4 阶就是每步上千次多余调用。
            # ⚠ 对角元必须由 NMAT 自己取（n = |r><r| ⟹ diag = [0, 1]），不能写死 [de, 0]。
            de=np.asarray(de_k,float)[order]
            diag_n=np.diag(dense.NMAT).real
            return torch.as_tensor(np.stack([de*diag_n[0],de*diag_n[1]],axis=1),
                                   dtype=torch.float32 if tdtype==torch.complex64 else torch.float64,
                                   device=target)
        return torch.as_tensor(
            np.array([complex(de_k[order[i]])*dense.NMAT
                      +0.5*om_k[order[i]]*dense.PMAT
                      +0.5*np.conj(om_k[order[i]])*dense.MMAT for i in range(n)]),
            dtype=tdtype,device=target)
    specs=normalize_pauli_strings(pauli_strings,n_atoms=n) or []
    mapped=pauli_specs_to_mps_order(specs,order) if specs else []
    pops=np.zeros((len(t),n))
    entropy=np.zeros(len(t))
    norm_errors=[]
    observations={key:np.zeros((len(t),n),complex) for key in ('sx','sy','sz','sp','sm')} if want_observables else None
    if observations is not None:
        observations['phase']=np.full((len(t),n),np.nan)
    pauli=np.zeros((len(t),len(specs)),complex) if specs else None
    e_xy=np.zeros(len(t))
    snapshot=None
    releases=0

    def record(k):
        nonlocal snapshot, releases
        snapshot=dense.DenseMPS([b.detach().cpu().numpy().copy() for b in mps.B],
                                [s.detach().cpu().numpy().copy() for s in mps.S],list(mps.form))
        pops[k,order]=dense.expectation_pops(snapshot)
        if not np.isfinite(pops[k]).all():
            raise RuntimeError('Nonfinite CUDA TDVP state, reduce the step or increase precision')
        entropy[k]=dense.entropy_mid(snapshot) if want_entropy else 0.
        norm_errors.append(float(np.max(np.abs(dense.expectation_pops(snapshot,op=dense.I2)-1.))))
        if W_xy is not None:
            e_xy[k]=float(np.real(dense.expect_mpo(snapshot,W_xy)))
        if observations is not None:
            values=dense._observables_local(snapshot,n)
            for key in observations:
                observations[key][k,order]=values[key]
        if pauli is not None:
            pauli[k]=dense._pauli_expectation_dense(snapshot,mapped)
        if progress_arr is not None:
            from src.core.progress import set_progress
            set_progress(progress_arr, 1, (k+1)/len(t), '记录')
        # 帧边界是天然的清理点：这一帧的 sweep 都已结束，没有半成品张量。
        if release_if_fragmented(torch, target):
            releases += 1

    def _host_mps():
        return dense.DenseMPS([b.detach().cpu().numpy().copy() for b in mps.B],
                              [s.detach().cpu().numpy().copy() for s in mps.S],
                              list(mps.form))

    probe_steps=int(probe_steps or 0)
    if probe_steps<0:
        raise ValueError('probe_steps 必须 >= 0')
    checkpoint_every=(None if checkpoint_every_ns is None else float(checkpoint_every_ns))
    if checkpoint_every is not None and checkpoint_every<=0:
        raise ValueError('checkpoint_every_ns 必须 > 0')
    if checkpoint_every is not None and not checkpoint_out:
        raise ValueError('checkpoint_every_ns 需要同时给 checkpoint_out（周期文件以它为基名）')
    next_ckpt=checkpoint_every if checkpoint_out else None
    periodic=[]
    stopped=False
    frames=len(t)
    last_t=0.0
    steps=0
    n_segment_local_steps=0
    chi_series=[]
    t_start=time.perf_counter()
    norm_tol=1e-3 if tdtype==torch.complex64 else 1e-7
    eye=torch.eye(2,dtype=tdtype,device=target)

    def _periodic(t_ns):
        from .state import save_periodic_checkpoint
        meta=save_periodic_checkpoint(dense.make_dense_state(_host_mps(),order),
                                      checkpoint_out,t_ns)
        periodic.append(meta['file'])
        return meta

    check_cancel(progress_arr,cancel)
    try:
        with dense._blas_thread_limit():
            record(0)
            chi_series.append(int(max(len(s) for s in mps.S)))
            for k in range(1,len(t)):
                # 先取成列表：子步数已知才能把**帧内**进度也报出来（否则 npts 小时
                # 整条进度只有几个点）。
                bounds=list(time_steps(t[k-1],t[k],segments,max_step_ns))
                for sub,(a,b) in enumerate(bounds):
                    check_cancel(progress_arr,cancel)
                    if progress_arr is not None:
                        from src.core.progress import set_progress
                        set_progress(progress_arr, 1,
                                     ((k-1) + (sub+1)/max(1,len(bounds)))/(len(t)-1),
                                     '传播')
                    local=_local_at(0.5*(a+b)) if use_segments else None
                    if local is not None:
                        n_segment_local_steps+=1
                    kernel.sweep(mps,mpo,lp,rp,float(b-a),chi_max=int(chi_max),truncerr=truncerr,
                                 taylor_tol=tolerance,taylor_order=int(taylor_order),
                                 svd_device=svd_device,svd_driver=svd_driver,
                                 krylov_dim=int(krylov_dim),local=local,cancel=cancel)
                    steps+=1
                    last_t=float(b)
                    chi=int(max(len(s) for s in mps.S))
                    chi_series.append(chi)
                    guard_local_norms(kernel.expectation_pops(mps,op=eye),
                                      backend='tdvp-cuda',t_ns=last_t,chi=chi,
                                      tol=norm_tol)
                    if next_ckpt is not None and last_t>=next_ckpt-1e-12:
                        _periodic(last_t)
                        next_ckpt=last_t+checkpoint_every
                    check_cancel(progress_arr,cancel)
                    if probe_steps and steps>=probe_steps:
                        stopped=True
                        break
                if stopped:
                    frames=k
                    break
                record(k)
                if log is not None:
                    log('[tdvp-cuda] t=%.6g chi=%d'%(t[k],max(len(s) for s in mps.S)))
    except RunCancelled:
        if checkpoint_out and steps:
            _periodic(last_t)
        torch.cuda.synchronize(target)
        release_all(torch,target)
        raise
    torch.cuda.synchronize(target)
    if stopped:
        t=t[:frames]
        pops=pops[:frames]
        entropy=entropy[:frames]
        if observations is not None:
            observations={key:value[:frames] for key,value in observations.items()}
        if pauli is not None:
            pauli=pauli[:frames]
    if progress_arr is not None:
        from src.core.progress import set_progress
        set_progress(progress_arr, 2, 1.0)      # 余下是 summary/存档
    # 结果里只留 host 数组；GPU 上的 MPS/MPO/环境张量到这里已无人引用。
    memory = gpu_memory(torch, target)
    release_all(torch, target)
    if observations is not None:
        observations['n_exc']=pops.sum(axis=1)
        if W_xy is not None:
            observations['E_xy']=e_xy
        if eta_eff is not None:
            observations['P_z']=(observations['sz']@eta_eff)/float(n)
        if want_entropy:
            observations['S_ent']=entropy
    if pauli is not None:
        if observations is None:
            observations={}
        observations.update(pauli_strings=pauli,pauli_string_labels=[s['label'] for s in specs])
    elapsed=time.perf_counter()-t_start
    errors=dict(backend='tdvp-cuda',algorithm='two-site-tdvp',n_atoms=n,
                n_internal_steps=steps,max_chi=max(len(s) for s in mps.S),chi_max=int(chi_max),
                chi_actual_max=int(max(chi_series) if chi_series else 0),
                chi_series=chi_series,internal_steps=steps,
                seconds_per_step=(elapsed/steps if steps else None),seconds_total=elapsed,
                dtype=str(tdtype).split('.')[-1],device=str(target),svd_device=svd_device,
                svd_driver=svd_driver,taylor_tol=tolerance,taylor_order=int(taylor_order),
                krylov_dim=int(krylov_dim),
                local_expm='Taylor, Lanczos fallback',max_step_ns=max_step_ns,
                gpu_memory=memory,gpu_cache_releases=releases,
                memory_budget_mb=budget_mb,memory_fraction=memory_fraction,
                device_total_mb=device_mb,
                tf32_matmul_allowed=bool(torch.backends.cuda.matmul.allow_tf32),
                truncerr=truncerr,truncation_semantics='relative singular-value amplitude cutoff',
                max_local_norm_deviation=max(norm_errors) if norm_errors else 0.0,
                mps_order=order,segment_model_builds=0,drive_interp=drive_interp,
                n_segments=len(segments or []),pauli_count=len(specs),
                **({'partial':True,'probe':dict(requested=probe_steps,done_steps=steps,
                                                t_reached=last_t,chi_series=chi_series,
                                                seconds_per_step=(elapsed/steps if steps else None))}
                   if stopped else {}))
    if use_segments:
        errors['segment_local_steps']=n_segment_local_steps
    if periodic:
        errors['checkpoint_periodic']=list(periodic)
    if memory_info is not None:
        errors.update(memory_info)
    errors['psi0_conversion']=psi0_conversion
    state_obj=(dense.make_dense_state(_host_mps(),order)
               if (return_state or (checkpoint_out and not stopped)) else None)
    if checkpoint_out and not stopped:
        from .state import save_state_checkpoint
        errors['checkpoint']=save_state_checkpoint(state_obj,checkpoint_out)
    elif checkpoint_out and stopped:
        errors['checkpoint_note']=('probe_steps 提前结束：不写最终 checkpoint_out，'
                                   '只保留周期 checkpoint')
    states=[dict(label='atom%d'%a['id'],atom_id=a['id']) for a in calib['atoms']]
    return dict(t=t,pops=pops,pops_atom=pops,states=states,method='manybody',backend='tdvp-cuda',
                S=entropy if want_entropy else None,corr=None,loss=None,diag=None,
                observables=observations,error_report=errors,
                **({'state':state_obj} if return_state and state_obj is not None else {}))
