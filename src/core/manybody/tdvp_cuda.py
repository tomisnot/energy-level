"""Finite two-site CUDA TDVP with an explicit CPU/GPU SVD choice.

The benchmarked hybrid uses dtype=float32 (complex64 tensors), svd_device=cpu.
Native checkpoints share the existing tdvp-dense representation.
"""
import time

import numpy as np

from . import tdvp_dense as dense
from .backends import ConfigConflict, validate_time_capabilities
from .couplings import active_terms
from .dmrg import terms_from_calib
def _product_charges(initial_B, n):
    """从**引擎实际建出的**乘积态张量读每键电荷；不是乘积态就返回 None。

    为什么不按 `psi0` 字符串直接数：`terms_from_calib(order=None)` 会用 calib 自己的
    默认站点序（实测 3432 是 ``[0,1,2,9,10,…]``，既不是恒等也不是 snake），
    字符串序与 MPS 站点序因此会错位 —— 错位后电荷表的扇区标签与哈密顿量的跳跃对不上，
    掩码会把合法的跨站点跃迁整体投影掉（症状：态被清零、χ_actual=1）。
    乘积态每个站点只有一个非零分量，直接读张量既精确又自动跟随 order。
    """
    q = [np.zeros(1, np.int64)]
    c = 0
    for b in initial_B:
        v = np.asarray(b, complex).reshape(-1)
        if v.size != 2:
            return None
        ag, ar = abs(v[0]), abs(v[1])
        if min(ag, ar) > 1e-12:          # 该站点是 |g> 与 |r> 的叠加 ⟹ 不是乘积基矢
            return None
        c += 1 if ar > ag else 0
        q.append(np.array([c], np.int64))
    if len(q) != n + 1:
        return None
    return q

from .observables import normalize_pauli_strings, pauli_specs_to_mps_order
from .results import time_result
from .run_policy import Timeline
from .observables import attach_standard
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
                     env_every=1,
                     checkpoint_every_ns=None, probe_steps=0, cancel=None,
                     memory_budget_mb=None, eta=None,
                     **kwargs):
    reject_options(kwargs)
    # 续算时 checkpoint 自己记着扇区身份：配置没写就沿用它，并写进 error_report
    # （不静默）。显式配置优先；两者对不上会在下面按"初态总激发数"当场拒。
    cs_source = 'config' if charge_sector is not None else None
    if (charge_sector is None and isinstance(psi0, dict)
            and psi0.get('kind') == 'mps' and psi0.get('charge_sector') is not None):
        charge_sector = int(psi0['charge_sector'])
        cs_source = 'checkpoint'
    validate_time_capabilities('tdvp-cuda', segments=segments, plan=plan,
                              gamma=gamma, psi0=psi0, return_state=return_state,
                              charge_sector=charge_sector, mps_order=mps_order,
                              pauli_strings=pauli_strings)
    if want_corr or link_pairs or loops:
        raise ValueError('tdvp-cuda supports explicit Pauli strings, not corr/link_pairs/loops')
    import torch
    from . import tdvp_cuda_kernel as kernel
    from .resources import resolve_cuda_device
    target=resolve_cuda_device(torch,device)
    if target is None:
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
    # 分配器上限是进程级的，后台作业各有自己的进程。
    budget_mb=None if memory_budget_mb is None else float(memory_budget_mb)
    if budget_mb is not None and (not np.isfinite(budget_mb) or budget_mb<=0):
        raise ValueError('memory_budget_mb 必须是正的有限数（MiB）')
    device_mb=torch.cuda.get_device_properties(target).total_memory/2**20
    memory_fraction=1.0 if budget_mb is None else min(1.0,budget_mb/device_mb)
    torch.cuda.set_per_process_memory_fraction(memory_fraction, target)
    memory_info=(dict(memory_budget_mb=budget_mb, fraction=memory_fraction,
                      device_total_mb=device_mb) if budget_mb is not None else None)
    # 两站点算符的临时量预算按设备显存的 6% 给（6 GB 卡 ≈ 368 MiB）。
    # χ 小时算出的分块 >= D ⟹ 完全走改动前的老代码路径（逐位一致）；
    # χ 大时才真正把 LW2/RW2 分块流式生成，避免 χ=1024 时 ~3 GB 的临时量。
    kernel.set_ops_budget(int(0.01*device_mb*2**20))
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
    mps=kernel.FormTorchMPS([torch.tensor(b,dtype=tdtype,device=target) for b in initial.B],
                        [torch.tensor(s,dtype=real_dtype,device=target) for s in initial.S],initial.form)
    use_segments=bool(segments)
    # 两体 MPO 固定；时间依赖的单体项每步现加（控制点再密也不重建/重算环境）。
    matrices=dense.build_mpo([(0.0,0j)]*n if use_segments else onsite,couplings,n)
    mpo=[torch.as_tensor(w,dtype=tdtype,device=target) for w in matrices]
    # env_every>1 时**不要**把 2(N+1) 个环境全建出来（χ=400 时就是 5 GB），
    # 只按档物化，其余交给 sweep 惰性重推。
    lp,rp=(kernel.init_env_strided(mps,mpo,int(env_every))
           if int(env_every)>1 else kernel.init_env(mps,mpo))

    # ---------------- U(1) 电荷分辨（manybody.charge_sector） ----------------
    # 只做三件事：确认守恒前提、从初态导出电荷表、校验纯度与总数。
    # 真正的作用在 kernel.sweep(q=…)：结构零掩码 + 电荷分辨 SVD ⟹ 截断不跨扇区，
    # 于是 ⟨N⟩ 由构造保持，而不是靠精度。
    q_charge=None
    charge_info=None
    if charge_sector is not None:
        active=[str(x).upper() for x in (selected.get('terms') or [])]
        if any(x=='I3' for x in active):
            raise ConfigConflict('charge_sector 要求总激发数守恒，但 calib 含 I3（A≠0 成对产生）',
                                 keys=('manybody.charge_sector','manybody.calib'))
        # Ω 有两条入口：引擎参数 Om（runspec_mb 从 calib 折出来）与 calib.atoms 本身。
        # 两条都查，避免"直接调引擎却不折 Om"时静默算错。
        om_calib=np.array([float(a.get('Omega_mhz',0.0)) for a in calib['atoms']])
        if np.any(np.asarray(Om)!=0) or np.any(om_calib!=0):
            raise ConfigConflict('charge_sector 要求总激发数守恒，但存在 Ω≠0（σˣ 会改变 N）',
                                 keys=('manybody.charge_sector','manybody.calib'))
        # ⚠ drive_segments 有两种形态：旧整表（list[dict]）与**紧凑规格（dict）**。
        # 直接 `for seg in segments` 在 dict 上迭代拿到的是**键名（str）**，
        # 于是 seg.get('Om') 会抛 AttributeError: 'str' object has no attribute 'get'
        # （踩过：只测了整表就以为覆盖了）。两种形态分开处理。
        if isinstance(segments, dict):
            om_compact=segments.get('omega_mhz')
            if om_compact is not None and float(om_compact)!=0.0:
                raise ConfigConflict('charge_sector 要求总激发数守恒，但紧凑驱动含 Ω≠0',
                                     keys=('manybody.charge_sector','manybody.drive_segments'))
        else:
            for seg in (segments or []):
                om_seg=seg.get('Om')
                if om_seg is not None and np.any(np.asarray(om_seg)!=0):
                    raise ConfigConflict('charge_sector 要求总激发数守恒，但 drive_segments 含 Ω≠0',
                                         keys=('manybody.charge_sector','manybody.drive_segments'))
        # 电荷表来源：**只认两种确定性来源**，不做任何反推。
        #   ① 乘积态初态 → 逐键累计激发数（精确且唯一）；
        #   ② 带电荷表的 checkpoint → 直接读（扇区身份是原生态的一部分）。
        # 叠加态/态矢/"ground"/一般 product 振幅的每个键不落在单一电荷扇区，
        # 一律明确拒绝——比起"反推纯度"再判，宁可少支持一种写法也不能静默算错。
        stored=(psi0.get('charges') if isinstance(psi0,dict) and psi0.get('kind')=='mps'
                else None)
        if stored is not None:
            q_raw=[np.asarray(x,np.int64) for x in stored]
            resid=0.0
            if len(q_raw)!=len(initial.B)+1:
                raise ConfigConflict('checkpoint 的电荷表长度 %d ≠ N+1（N=%d）'
                                     %(len(q_raw),len(initial.B)),
                                     keys=('manybody.charge_sector','manybody.psi0_checkpoint'))
            for i,x in enumerate(q_raw):
                bond=initial.B[i].shape[0] if i<len(initial.B) else 1
                if x.size!=bond:
                    raise ConfigConflict('checkpoint 电荷表 q[%d] 长度 %d ≠ 该键 bond %d'
                                         %(i,x.size,bond),
                                         keys=('manybody.charge_sector','manybody.psi0_checkpoint'))
            table_src='checkpoint'
        else:
            q_raw=_product_charges(initial.B,n)
            if q_raw is None:
                raise ConfigConflict(
                    'charge_sector 只接受乘积态初态（"grg…" / None / 产物态索引）'
                    '或带电荷表的 checkpoint；叠加态、态矢、"ground"、一般 product 振幅'
                    '的每个键不落在单一电荷扇区', keys=('manybody.charge_sector','manybody.psi0'))
            resid=0.0
            table_src='product'
        total=int(np.ravel(q_raw[-1])[0])
        if total!=int(charge_sector):
            raise ConfigConflict(
                'charge_sector=%d 与初态总激发数 %d 不一致（不静默换扇区）'
                % (int(charge_sector),total),
                keys=('manybody.charge_sector','manybody.psi0'))
        q_charge=[torch.as_tensor(np.asarray(x,np.int64),dtype=torch.long,device=target)
                  for x in q_raw]
        charge_info=dict(charge_sector=int(charge_sector),
                         charge_sector_source=(cs_source or 'config'),
                         charge_total=total,
                         charge_table_source=table_src,
                         charge_purity_residual=float(resid),
                         charge_resolved=True)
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

    def _state_now():
        """原生态（落盘/返回用）：把扇区身份连电荷表一起写进去，续算才能恢复 U(1)。"""
        return dense.make_dense_state(_host_mps(),order,
                                      charge_sector=charge_sector,
                                      charges=_charges_now())

    def _charges_now():
        if q_charge is None:
            return None
        return [x.detach().cpu().numpy().astype(np.int64) for x in q_charge]

    timeline=Timeline(probe_steps,checkpoint_every_ns,checkpoint_out)
    stopped=False
    frames=len(t)
    last_t=0.0
    steps=0
    n_segment_local_steps=0
    chi_series=[]
    t_start=time.perf_counter()
    norm_tol=1e-3 if tdtype==torch.complex64 else 1e-7
    eye=torch.eye(2,dtype=tdtype,device=target)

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
                                 krylov_dim=int(krylov_dim),local=local,cancel=cancel,
                                 q=q_charge,env_every=int(env_every))
                    steps+=1
                    last_t=float(b)
                    chi=int(max(len(s) for s in mps.S))
                    chi_series.append(chi)
                    # χ 每步都在变 ⟹ 每步都会留下新的、尺寸各异的 segment，而缓存分配器
                    # 只能按 **segment** 归还：一段里只要还剩一个活张量，其余空闲都拿不回来。
                    # 于是 reserved 会一路涨到预算上限、活张量却只有一半（实测 S5：
                    # allocated 3.45 GiB / 未分配 1.85 GiB，就差 284 MiB 报 OOM）。
                    #
                    # 引擎原有的做法是"设 fraction 上限 + 在帧边界 release"；上限本身
                    # **不会**清理任何东西，它是靠"快撞上限时逼着释放"来工作的。
                    # npts=2 时帧边界极少（496 步只有 2 个点），这条链就断了。
                    # 所以这里改成**每个内部步都检查一次**：release_if_fragmented 内部
                    # 只在空闲量真的够大时才 empty_cache，检查本身是两次 host 查询、极便宜。
                    if release_if_fragmented(torch, target):
                        releases += 1
                    guard_local_norms(kernel.expectation_pops(mps,op=eye),
                                      backend='tdvp-cuda',t_ns=last_t,chi=chi,
                                      tol=norm_tol)
                    if timeline.due(last_t):
                        timeline.save_periodic(
                            lambda: _state_now(),last_t)
                    check_cancel(progress_arr,cancel)
                    if timeline.should_stop(steps):
                        timeline.stopped=stopped=True
                        break
                if stopped:
                    frames=k
                    break
                record(k)
                if log is not None:
                    log('[tdvp-cuda] t=%.6g chi=%d'%(t[k],max(len(s) for s in mps.S)))
    except RunCancelled:
        if timeline.out and steps:
            timeline.save_periodic(
                lambda: _state_now(),last_t)
        torch.cuda.synchronize(target)
        release_all(torch,target)
        raise
    torch.cuda.synchronize(target)
    if stopped:
        t,pops,entropy=timeline.cut(frames,t,pops,entropy)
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
    observations=attach_standard(
        observations,pops=pops,
        sz=(observations['sz'] if observations is not None else None),
        eta=eta_eff,entropy=(entropy if want_entropy else None),
        e_xy=(e_xy if W_xy is not None else None))
    if pauli is not None:
        if observations is None:
            observations={}
        observations.update(pauli_strings=pauli,pauli_string_labels=[s['label'] for s in specs])
    elapsed=time.perf_counter()-t_start
    seconds=(elapsed/steps if steps else None)
    errors=dict(backend='tdvp-cuda',algorithm='two-site-tdvp',n_atoms=n,
                n_internal_steps=steps,max_chi=max(len(s) for s in mps.S),chi_max=int(chi_max),
                chi_actual_max=int(max(chi_series) if chi_series else 0),
                chi_series=chi_series,internal_steps=steps,
                seconds_per_step=seconds,seconds_total=elapsed,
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
                env_every=int(env_every),
                ops_budget_mb=round(kernel.ops_budget()/2**20,1) if kernel.ops_budget() else None,
                **(charge_info or {}),
                **({'partial':True,
                    'probe':timeline.probe_report(steps,last_t,chi_series,seconds)}
                   if stopped else {}))
    if use_segments:
        errors['segment_local_steps']=n_segment_local_steps
    if timeline.periodic:
        errors['checkpoint_periodic']=list(timeline.periodic)
    if charge_info is not None:
        # 扇区数报**末态**（报初始乘积态的 1 没有信息量）；errors 已建好，直接补。
        q_now=_charges_now()
        errors['charge_max_sectors_per_bond']=int(max(len(np.unique(x)) for x in q_now))
        errors['charge_n_bonds']=len(q_now)
    if memory_info is not None:
        errors.update(memory_info)
    errors['psi0_conversion']=psi0_conversion
    state_obj=(_state_now()
               if (return_state or (timeline.out and not stopped)) else None)
    timeline.finalize(errors,state_obj)
    states=[dict(label='atom%d'%a['id'],atom_id=a['id']) for a in calib['atoms']]
    return dict(t=t,pops=pops,pops_atom=pops,states=states,method='manybody',backend='tdvp-cuda',
                S=entropy if want_entropy else None,corr=None,loss=None,diag=None,
                observables=observations,error_report=errors,
                **({'state':state_obj} if return_state and state_obj is not None else {}))






