"""Bounded, data-driven projection of engine results for the read-only Web UI.

Numerical results stay in artifacts. This projection keeps true coordinates,
site identities, complex components, missing values and explicit sampling notes.
"""
from __future__ import annotations

import numpy as np

FRAMES = 160
MAX_CELLS = 240_000
MAX_LINKS = 700

LABELS = {
    'pops':'态 / 构型概率',
    'pops_atom': '激发占据 ⟨nᵢ⟩', 'n_atom': '激发占据 ⟨nᵢ⟩',
    'occupations': '激发占据 ⟨nᵢ⟩', 'S': '纠缠熵 S', 'energy': '能量',
    'E': '内能 E', 'C': '热容 C', 'F': '自由能 F', 'rho': '态密度 ρ(E)',
    'corr': '连通占据关联 Cᵢⱼ', 'observables.xy_corr': '横向关联 ⟨σ⁺ᵢσ⁻ⱼ⟩',
    'observables.sx': '局部 σˣ', 'observables.sy': '局部 σʸ',
    'observables.sz': '局部 σᶻ', 'observables.sp': '局部 ⟨σ⁺⟩',
    'observables.sm': '局部 ⟨σ⁻⟩', 'observables.phase': '局部相干相位',
    'observables.link_corr': '链路关联 ⟨σ⁺ᵢσ⁻ⱼ⟩',
    'observables.loop_phase': '闭环关联相位', 'observables.loop_winding': '闭环绕数',
    'observables.loop_phase_series': '闭环关联相位',
    'observables.loop_winding_series': '闭环绕数',
    'observables.pauli_strings': 'Pauli 串期望',
    'observables.E_xy': '交换能 ⟨H_XY⟩', 'observables.P_z': '交错极化 P_z',
    'observables.n_exc': '激发数 Σ⟨nᵢ⟩', 'observables.S_ent': '中点纠缠熵 S',
    'physical_loss': '物理损失', 'norm_drift': '数值范数漂移',
    'no_jump_weight_deficit': '无跳跃权重亏损', 'survival_weight': '无跳跃存活权重',
    'spins': '局部自旋向量', 'gaps': '能隙', 'ns': '平均激发密度',
    'Om_t': '驱动 Ω', 'de_t': '失谐 δ', 'evals': '本征能谱',
    'one_particle_energies': '单粒子能谱', 'jump_counts': '跳跃次数分布',
    'E0':'基态能量 E₀','gap':'能隙 Δ',
    'average_sign':'平均符号','samples':'统计样本数',
    'spectral':'源态谱 S(ω)','spectrum_weights':'谱权重','source_norm':'源态权重',
}


def at(data, path):
    for key in path.split('.'):
        if not isinstance(data, dict):
            return None
        data = data.get(key)
    return data


def sampled_indices(length, limit=FRAMES):
    return np.unique(np.linspace(0, length-1, min(length, max(2,limit)), dtype=int)) if length else np.array([],int)


def numbers(array):
    """Strict JSON numbers; complex arrays are encoded explicitly elsewhere."""
    a = np.asarray(array, float)
    return np.where(np.isfinite(a), a, None).tolist()


def project_drives(run, config):
    """Sample authoritative input envelopes, never inventing missing waves."""
    end=run.get('t_max')
    if end is None or end<=0:
        return []
    t=np.linspace(0,float(end),160)
    traces=[]
    if run.get('nbody')=='many':
        from src.core.manybody.runtime import describe_drive
        interp = (config or {}).get('manybody.drive_interp') or 'left'
        return describe_drive(run.get('segments'), run.get('Om'), run.get('delta'),
                              run.get('n_atoms', 0), run.get('t_max'),
                              interp=interp)['traces']
    from src.core.waveforms import restore_waves
    for channel in ('single','A','B'):
        for wave in restore_waves(config.get('dynamic.waves_'+channel) or []):
            traces.append(dict(label=channel+' · '+wave.name,x=numbers(t),
                values=numbers(wave.intensity_mwcm2*np.asarray(wave.waveform(t))),unit='mW/cm²'))
    return traces


#: Per-algorithm card fields: (label, source, key, unit).  Declarations live
#: here, not in the frontend, so a new backend only adds one row.
_ALGORITHM_CARD = {
    'tdvp-dense': (('步长', 'ek', 'max_step_ns', 'ns'),
                   ('χ', 'ek', 'chi_max', None),
                   ('截断', 'ek', 'truncerr', None),
                   ('Krylov', 'ek', 'krylov_dim', None)),
    'tdvp-cuda': (('步长', 'ek', 'max_step_ns', 'ns'),
                  ('χ', 'ek', 'chi_max', None),
                  ('截断', 'ek', 'truncerr', None),
                  ('dtype', 'ek', 'dtype', None),
                  ('SVD', 'ek', 'svd_device', None),
                  ('Krylov', 'ek', 'krylov_dim', None)),
    'tebd': (('步长', 'ek', 'max_step_ns', 'ns'),
             ('χ', 'ek', 'chi_max', None),
             ('截断', 'ek', 'truncerr', None),
             ('sweeps', 'ek', 'max_sweeps', None)),
    'tdvp': (('步长', 'ek', 'max_step_ns', 'ns'),
             ('χ', 'ek', 'chi_max', None),
             ('截断', 'ek', 'truncerr', None),
             ('Krylov', 'ek', 'krylov_dim', None)),
    'tdvp-single': (('步长', 'ek', 'max_step_ns', 'ns'),
                    ('χ', 'ek', 'chi_max', None),
                    ('截断', 'ek', 'truncerr', None)),
    'tdvp-adaptive': (('步长', 'ek', 'max_step_ns', 'ns'),
                      ('χ', 'ek', 'chi_max', None),
                      ('切单站点 χ', 'ek', 'adaptive_switch_chi', None),
                      ('截断', 'ek', 'truncerr', None)),
    'tdvp-mpo': (('步长', 'ek', 'max_step_ns', 'ns'),
                 ('χ', 'ek', 'chi_max', None),
                 ('截断', 'ek', 'truncerr', None),
                 ('Krylov', 'ek', 'krylov_dim', None)),
    'tdvp-trajectories': (('步长', 'ek', 'max_step_ns', 'ns'),
                          ('χ', 'ek', 'chi_max', None),
                          ('截断', 'ek', 'truncerr', None),
                          ('轨迹数', 'ek', 'n_trajectories', None)),
    'peps-real-time': (('步长', 'ek', 'max_step_ns', 'ns'),
                       ('χ', 'ek', 'chi_max', None),
                       ('截断', 'ek', 'truncerr', None)),
    'ed': (('ED 维度上限', 'ek', 'max_dim', None),
           ('记录态矢', 'ek', 'record_psi', None)),
    'classical-spin': (('步长', 'ek', 'max_step_ns', 'ns'),
                       ('阻尼', 'ek', 'damping', None)),
    'dmrg': (('χ', 'dmrg', 'chi_max', None),
             ('sweeps', 'dmrg', 'max_sweeps', None),
             ('截断', 'dmrg', 'truncerr', None),
             ('dtype', 'run', 'mps_dtype', None),
             ('激发态', 'dmrg', 'n_excited', None),
             ('χ 对照', 'dmrg', 'chi_sweep', None)),
    'idmrg': (('χ', 'run', 'chi_max', None),
              ('sweeps', 'run', 'max_sweeps', None),
              ('截断', 'run', 'truncerr', None),
              ('dtype', 'run', 'mps_dtype', None)),
}

_ALGORITHM_NAME = {
    'tdvp-dense': 'TDVP · CPU 稠密', 'tdvp-cuda': 'TDVP · CUDA',
    'tdvp': 'TDVP · TeNPy', 'tebd': 'TEBD · TeNPy',
    'tdvp-single': '单站点 TDVP', 'tdvp-adaptive': '自适应 TDVP',
    'tdvp-mpo': 'MPO-TDVP', 'tdvp-trajectories': '量子轨迹',
    'peps-real-time': 'PEPS 实时演化', 'ed': 'ED 精确传播',
    'dmrg': '有限 DMRG', 'idmrg': '无限 iDMRG',
    'classical-spin': '经典自旋',
}


def _card_number(value):
    if isinstance(value, bool):
        return '开' if value else '关'
    if isinstance(value, (list, tuple)):
        return '[' + ', '.join(_card_number(x) for x in value) + ']'
    if isinstance(value, float):
        if value != 0.0 and (abs(value) < 1e-3 or abs(value) >= 1e5):
            return '%.2e' % value
        return '%g' % value
    return str(value)


def algorithm_view(run, config):
    """Declared key parameters of the algorithm that actually ran (card)."""
    run = run or {}
    method = str(run.get('method') or '')
    table = _ALGORITHM_CARD.get(method)
    if table is None and run.get('nbody') == 'many' and not run.get('equilibrium'):
        table = _ALGORITHM_CARD['tdvp']
    if not table:
        return None
    ek = dict(run.get('engine_kwargs') or {})
    for key, value in (config or {}).items():
        if key.startswith('manybody.'):
            suffix = key.split('.', 1)[1]
            if suffix not in ek:
                ek[suffix] = value
    sources = {'ek': ek, 'dmrg': run.get('dmrg') or {}, 'run': run}
    from src.core.manybody.schema_mb import mb_get
    params = []
    for label, source, key, unit in table:
        value = (sources.get(source) or {}).get(key)
        if value is None:
            value = mb_get(config, 'manybody.' + key)
        if value is None:
            continue
        params.append(dict(label=label, value=_card_number(value), unit=unit))
    return dict(name=method, label=_ALGORITHM_NAME.get(method, method),
                params=params) if params else None


def project_input_view(run, config):
    """Declared input view shared by the run card and MCP-side summaries.

    The effective drive comes from ``describe_drive`` (one definition for
    static/segments); the requested observables are counted, not dumped.
    """
    n = int((run or {}).get('n_atoms') or 0)
    from src.core.manybody.runtime import describe_drive
    if (run or {}).get('nbody') == 'many' and n:
        interp = ((run or {}).get('engine_kwargs') or {}).get('drive_interp')
        if interp is None:
            interp = (config or {}).get('manybody.drive_interp') or 'left'
        drive = describe_drive((run or {}).get('segments'),
                               (run or {}).get('Om'), (run or {}).get('delta'),
                               n, (run or {}).get('t_max'), interp=interp)
    else:
        drive = None
    ek = (run or {}).get('engine_kwargs') or {}
    pauli = ek.get('pauli_strings')
    if pauli is None:
        pauli = (config or {}).get('manybody.pauli_strings')
    links = ek.get('link_pairs')
    loops = ek.get('loops')
    return {
        'drive': ({k: drive[k] for k in ('kind', 'n_segments', 'segments', 'interp')}
                  if drive is not None else None),
        'observables': {
            'pauli_count': len(pauli) if isinstance(pauli, (list, tuple)) else 0,
            'link_count': len(links) if isinstance(links, (list, tuple)) else 0,
            'loop_count': len(loops) if isinstance(loops, (list, tuple)) else 0,
        },
        'drives_preview': (drive['traces'] if drive is not None
                           else project_drives(run or {}, config or {})),
        'algorithm': algorithm_view(run, config),
    }


def model_view(calib):
    """模型本体 → 卡片可视化需要的三个数组（耦合/δ/Ω）。不做展示加工。"""
    if not isinstance(calib, dict) or not (calib.get('atoms') or []):
        return None
    atoms = calib.get('atoms') or []
    pairs = calib.get('pairs') or []
    return dict(
        n_atoms=len(atoms),
        delta=numbers(np.array([float(a.get('delta_mhz') or 0.0) for a in atoms])),
        omega=numbers(np.abs(np.array([complex(a.get('Omega_mhz') or 0.0)
                                       * np.exp(1j * float(a.get('Omega_phase_rad') or 0.0))
                                       for a in atoms]))),
        pairs=[[int(p['i']), int(p['j']),
                float(np.real(p.get('J') or 0.0)),
                float(np.real(p.get('V') or 0.0))]
               for p in pairs],
        terms=list(calib.get('terms') or []))


def project_result(run, result):
    result = result or {}
    sites = result.get('sites') or run.get('atoms') or (run.get('calib') or {}).get('atoms') or []
    sites = [dict(site_id=s.get('site_id',s.get('id',i)),
                  pos=numbers(s['pos']) if s.get('pos') is not None else None)
             for i,s in enumerate(sites)]
    schema = result.get('data_schema') or {}
    descriptors = dict(schema.get('quantities') or {})
    n = len(sites)
    # Compatibility for single/pair results and results produced before v1.
    if not descriptors:
        for key in ('pops_atom','n_atom','S','energy','E','C','F','rho','corr','spins'):
            value = result.get(key)
            if value is None:
                continue
            a = np.asarray(value)
            axes = (['time','site'] if key in ('pops_atom','n_atom') and a.ndim==2 else
                    ['site'] if key=='n_atom' else ['site','site'] if key=='corr' else
                    ['time','site','component'] if key=='spins' else
                    ['beta'] if key in ('E','C','F') else ['energy'] if key=='rho' else
                    ['time'] if a.ndim else [])
            descriptors[key] = dict(axes=axes, unit='MHz' if key in ('E','F','energy') else '1')
    if result.get('pops') is not None and 'pops' not in descriptors:
        descriptors['pops'] = dict(axes=['time','basis'],unit='1')
    if result.get('one_particle_energies') is not None:
        descriptors['one_particle_energies'] = dict(axes=['eigenstate'],unit='MHz')
    for key in ('average_sign','samples'):
        if result.get(key) is not None and np.asarray(result[key]).ndim==1:
            descriptors[key]=dict(axes=['beta'],unit='1')
    axes = {'time': result.get('t'), 'beta': result.get('betas'),
            'energy': result.get('energies'), 'tau': result.get('taus')}
    datasets, scalars, notes, represented = [], [], [], set()
    remaining = MAX_CELLS

    def encode(a):
        nonlocal remaining
        if a.size * (2 if np.iscomplexobj(a) else 1) > remaining:
            return None
        remaining -= a.size * (2 if np.iscomplexobj(a) else 1)
        if np.iscomplexobj(a):
            return dict(values=numbers(a.real), imaginary=numbers(a.imag))
        return dict(values=numbers(a))

    # Prefer physical site data; compatibility aliases never create duplicate views.
    ordered = sorted(descriptors, key=lambda p: (0 if p in ('pops_atom','n_atom') else 1,p))
    for path in ordered:
        meta = descriptors[path]
        value = at(result,path)
        if value is None or meta.get('alias_of') or path in ('stderr','E_err'):
            continue
        try:
            a = np.asarray(value)
            if a.size == 0 or a.dtype.kind not in 'fciu':
                continue
            axis_names = meta.get('axes',[])
            label = LABELS.get(path,path)
            if a.ndim == 0:
                scalars.append(dict(id=path,label=label,value=numbers(a),unit=meta.get('unit','1')))
                represented.add(path)
                continue
            if path=='pops' and result.get('pops_kind')=='site_occupation' and 'pops_atom' in represented:
                represented.add(path)
                continue
            if path=='basis_probabilities' and result.get('pops_kind')=='basis_probability':
                represented.add(path)
                continue
            ds = dict(id=path,label=label,unit=meta.get('unit','1'),shape=list(a.shape))
            axis = axis_names[0] if axis_names and axis_names[0] in axes else None
            ids = None
            if axis:
                coordinate = np.asarray(axes.get(axis))
                if coordinate.ndim != 1 or len(coordinate)!=len(a) or not np.isfinite(coordinate).all():
                    notes.append(label+'：缺少匹配的真实坐标轴，未绘制')
                    continue
                per_frame = max(1,int(a.size/len(a)))
                ids = sampled_indices(len(a),min(FRAMES,max(2,remaining//max(1,per_frame*2))))
                ids=ids[np.argsort(coordinate[ids],kind='stable')]
                ds.update(axis=axis,x=numbers(coordinate[ids]),indices=ids.tolist(),original_frames=len(a))
                # 轴单位由**数据**声明（data_schema.axes[axis].unit）；前端的常量表只作兜底
                ds['axis_unit'] = ((schema.get('axes') or {}).get(axis) or {}).get('unit')
                if len(ids)<len(a):
                    ds['sampling'] = f'{len(a)} → {len(ids)} 个实际采样点，包含首尾'
                a = a[ids]
            else:
                ds['axis'] = None
            items_meta = (schema.get('quantities', {}).get(path) or {}).get('items')
            if items_meta and a.ndim == 2:
                labels = at(result, items_meta.get('labels')) or []
                if not isinstance(labels, (list, tuple)):
                    labels = list(labels)
                for q in range(a.shape[1]):
                    enc = encode(a[:, q])
                    if enc is None:
                        notes.append(label + '：逐项数据超出卡片预算，未绘制')
                        break
                    ds_q = dict(id='%s.%d' % (path, q),
                                label='%s · %s' % (label,
                                                   labels[q] if q < len(labels) else q),
                                unit=ds['unit'], shape=[len(a)], kind='curve',
                                axis=axis_names[0], x=ds.get('x'),
                                axis_unit=ds.get('axis_unit'), complex=True)
                    ds_q.update(enc)
                    datasets.append(ds_q)
                represented.add(path)
                continue
            if items_meta and a.ndim != 2:
                notes.append(label + '：逐项数据维度不匹配，未绘制')
                continue
            if axis_names == ['site','site']:
                if a.ndim!=2 or a.shape!=(n,n):
                    notes.append(label+'：矩阵与原子身份不匹配')
                    continue
                diagonal=encode(np.diag(a))
                if diagonal:
                    datasets.append(dict(id=path+'.diagonal',label='局部占据涨落 Cᵢᵢ' if path=='corr' else label+' · 对角元',
                        kind='sites',axis=None,unit=ds['unit'],complex=np.iscomplexobj(a),**diagonal))
                i,j=np.triu_indices(n,1)
                z=a[i,j]
                keep=np.flatnonzero(np.isfinite(z) & (abs(z)>1e-14))
                if len(keep)>MAX_LINKS:
                    keep=keep[np.argpartition(abs(z[keep]),-MAX_LINKS)[-MAX_LINKS:]]
                    ds['sampling']=f'显示 |值| 最强的 {MAX_LINKS} 条关联；其余边未显示'
                ds.update(kind='links',edges=np.column_stack([i[keep],j[keep]]).tolist(),
                          temporal=False,scope='末态关联',total_edges=int(len(z)))
                a=z[keep]
            elif path=='observables.link_corr':
                pairs=np.asarray((result.get('observables') or {}).get('link_pairs',[]),int)
                if pairs.shape!=(a.shape[-1],2):
                    notes.append(label+'：缺少匹配的链路身份，未绘制')
                    continue
                if len(pairs)>MAX_LINKS:
                    strength=np.max(np.where(np.isfinite(a),abs(a),0),axis=0)
                    keep=np.argsort(-strength,kind='stable')[:MAX_LINKS]
                    pairs=pairs[keep];a=a[:,keep]
                    ds['sampling']=f'显示全序列中 |值| 最强的 {MAX_LINKS} 条链路'
                ds.update(kind='links',edges=pairs.tolist(),temporal=bool(axis))
            elif 'loop' in axis_names:
                ds.update(kind='loops',loops=result.get('loops') or [])
                ds['label'] += ' · 含时' if axis else ' · 末态'
            elif path=='spins':
                ds['kind']='spins'
            elif 'site' in axis_names:
                if a.shape[-1]!=n or not n:
                    notes.append(label+'：缺少原子坐标或身份不匹配')
                    continue
                ds['kind']='sites'
                err=result.get('stderr') if path=='pops_atom' else None
                if err is not None and ids is not None and np.asarray(err).shape==np.asarray(value).shape:
                    ds['stderr']=numbers(np.asarray(err)[ids])
            elif 'basis' in axis_names:
                if a.ndim!=2:
                    continue
                ranking=np.nanmax(np.abs(a),axis=0)
                chosen=np.argsort(-ranking,kind='stable')[:16]
                a=a[:,chosen]
                basis=result.get('basis_states')
                labels=result.get('states') or []
                ds.update(kind='basis',codes=[str(int(basis[i])) if basis is not None else str(int(i)) for i in chosen],
                    labels=[str(labels[i].get('label',i)) if i<len(labels) and isinstance(labels[i],dict) else str(i) for i in chosen],
                    sampling=(f'主要 {len(chosen)} / {len(ranking)} 个构型；不是完整分布'
                              if len(chosen)<len(ranking) else f'完整 {len(chosen)} 个构型'))
            elif path=='jump_counts':
                unique,counts=np.unique(a[np.isfinite(a)],return_counts=True)
                if len(unique)<=40:
                    x=unique
                else:
                    counts,bins=np.histogram(a[np.isfinite(a)],bins=40)
                    x=(bins[:-1]+bins[1:])/2
                    ds['sampling']='合并为 40 个计数区间'
                a=counts; ds.update(kind='histogram',x=numbers(x))
            elif axis:
                ds['kind']='curve'
                if path=='E' and result.get('E_err') is not None:
                    ds['stderr']=numbers(np.asarray(result['E_err'])[ids])
            elif path in ('evals','one_particle_energies'):
                ds['kind']='spectrum'
                if len(a)>256:
                    ds['sampling']=f'显示前 256 / {len(a)} 个能级'
                a=a[:256]
                if path=='one_particle_energies':
                    ds['occupied']=[int(i) for i in result.get('occupied',[])]
            else:
                notes.append(label+'：未支持此数据形状；数值保留在完整运行存档')
                continue
            encoded=encode(a)
            if encoded is None:
                notes.append(label+'：超出浏览器数据预算；完整结果保留在运行存档')
                continue
            if 'stderr' in ds:
                uncertainty=encode(np.asarray(ds['stderr'],float))
                if uncertainty is None:
                    ds.pop('stderr')
                    notes.append(label+'：误差带超出浏览器预算，完整误差保留在运行存档')
                else:
                    ds['stderr']=uncertainty['values']
            ds.update(encoded)
            if np.iscomplexobj(a):
                ds['complex']=True
            datasets.append(ds); represented.add(path)
        except (ValueError,TypeError,IndexError) as exc:
            notes.append(path+'：无法映射（'+str(exc)[:120]+'）')

    # Entropy belongs to a bipartition, never to individual atoms. Only show
    # groups when the solver supplies the actual cut and site ordering.
    entropy=next((d for d in datasets if d['id']=='S'),None)
    if entropy is None:
        scalar=next((s for s in scalars if s['id']=='S'),None)
        if scalar:
            entropy=dict(scalar,values=scalar['value'],axis=None)
    err=result.get('error_report') or {}
    cut=result.get('entropy_cut',err.get('entropy_cut'))
    order=result.get('order',err.get('mps_order',list(range(n))))
    if entropy and n and cut is not None and sorted(order)==list(range(n)) and 0<int(cut)<n and np.asarray(entropy['values']).size<=remaining:
        datasets.append(dict(entropy,id='entropy_partition',kind='partition',
            label='纠缠熵 · 子系统划分',part_a=list(order[:int(cut)]),
            sampling='两色仅表示实际 A/B 子系统；S 是整体二分纠缠熵'))
        remaining-=np.asarray(entropy['values']).size

    # Local quantum spin arrows combine actual expectation values; this is
    # not a classical approximation or a pure-state reconstruction.
    components=[next((d for d in datasets if d['id']=='observables.'+key),None)
                for key in ('sx','sy','sz')]
    if all(components):
        shared=sorted(set(components[0]['x']).intersection(components[1]['x'],components[2]['x']))
        if shared and len(shared)*n*3<=remaining:
            values=[np.stack([np.asarray(d['values'])[d['x'].index(x)] for d in components],axis=-1)
                    for x in shared]
            datasets.insert(1,dict(id='local_bloch',kind='spins',label='局部自旋 ⟨σ⟩',
                axis=components[0]['axis'],x=shared,values=numbers(values),unit='1',
                sampling='箭头来自 ⟨σˣ⟩、⟨σʸ⟩，节点颜色为 ⟨σᶻ⟩'))
            remaining-=len(shared)*n*3
    for key in ('chi','average_sign','samples'):
        value=result.get(key)
        if value is not None and np.asarray(value).ndim==0:
            diagnostics_value=numbers(value)
            scalars.append(dict(id=key,label={'chi':'键维 χ','average_sign':'平均符号','samples':'统计样本'}[key],value=diagnostics_value,unit='1'))
    # Optional native states are never serialized as opaque strings or huge tensors.
    state=result.get('state')
    state_info=None
    if isinstance(state,dict):
        state_info=dict(kind=state.get('kind'),backend=state.get('backend'),
                        order=state.get('order'),charge_sector=state.get('charge_sector'),
                        note='原生张量态保留在运行存档；此处仅展示元信息')
    for path in ('vec','psi_amp'):
        vec=result.get(path)
        if vec is None:
            continue
        vec=np.asarray(vec).reshape(-1)
        if remaining<48:
            notes.append('态振幅预览超出浏览器预算；原态保留在运行存档')
            continue
        chosen=np.argsort(-abs(vec)**2,kind='stable')[:16]
        basis=result.get('sector_idx')
        if basis is None:
            basis=result.get('basis_states')
        if basis is None:
            basis=(result.get('basis') or {}).get('indices')
        datasets.append(dict(id=path,kind='basis',label='末态振幅' if path=='psi_amp' else '基态振幅',
            axis=None,unit='1',values=numbers(abs(vec[chosen])**2),
            phases=numbers(np.angle(vec[chosen])),codes=[str(int(basis[i])) if basis is not None else str(int(i)) for i in chosen],
            labels=[],sampling=f'主要 {len(chosen)} / {len(vec)} 个构型；概率为 |振幅|²'))
        remaining-=len(chosen)*2
    diagnostics={k:v for k,v in (result.get('error_report') or {}).items()
                 if isinstance(v,(str,int,float,bool,type(None)))}
    # 模型本身（哈密顿量）随结果一起下发：卡片要能**看见**它在算什么，
    # 而不只是"N 原子 · P 对"。只给渲染用得到的三个数组，不做展示加工。
    model = model_view(run.get('calib') if isinstance(run, dict) else None)
    return dict(version=1,sites=sites,datasets=datasets,scalars=scalars,notes=notes,
                state=state_info,diagnostics=diagnostics,playback_seconds=8,
                model=model,
                backend=result.get('backend') or result.get('method'),
                approximation=schema.get('approximation'),artifact_id=None)
