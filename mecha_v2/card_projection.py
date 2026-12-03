"""Pure projection of the submitted physical input."""
import math

from .visualization import project_input_view
from src.core import run_model as _run_model


def jsonable(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if hasattr(value, "tolist"):
        try:
            return jsonable(value.tolist())
        except Exception:
            pass
    return str(value)


#: 平衡态/源态谱的请求动词 → 人话（``want`` 是引擎字段，卡片不该直接摆 `gs`）。
WANT_LABELS = {
    'gs': '基态',
    'thermal': '有限温热力学',
    'dos': '态密度',
    'ramp': 'ramp 扫描',
    'spectrum': '源态谱',
}


def _want_label(run):
    """请求动词的人话；含时演化没有 ``want``，明确说成“含时演化”。"""
    run = run or {}
    want = str(run.get('want') or '').strip()
    if want:
        return WANT_LABELS.get(want, want)
    if run.get('equilibrium'):
        return '平衡态'
    return '含时演化'


def _psi0_role(run):
    """初态在本 RunSpec 里到底扮演什么角色。

    - ``physical``：真正作为物理初态（含时演化、源态谱的 |0⟩、制备态）；
    - ``warm_start``：只作为 DMRG 的初始猜测（结果与它无关）；
    - ``none``：本请求不吃初态（基态/热力学/态密度/ramp）。
    """
    run = run or {}
    psi0 = run.get('psi0')
    prepared = run.get('quench') or {}
    want = str(run.get('want') or '').strip()
    if prepared.get('kind'):
        return 'physical'                       # 制备态是真正的物理初态
    if want == 'spectrum':
        return 'physical'                       # |0⟩ 就是源态
    if run.get('equilibrium'):
        if psi0 is not None and str(run.get('method') or '') in ('dmrg', 'idmrg'):
            return 'warm_start'                 # DMRG 的初始 MPS 猜测
        return 'none'
    return 'physical'                           # 含时演化总有初态（缺省 |g…g⟩）


def _psi0_label(run):
    """初态的人话描述（优先用 RunSpec 的 quench 元数据，而不是落地后的 kind）。"""
    run = run or {}
    prepared = run.get('quench') or {}
    psi0 = run.get('psi0')
    kind = prepared.get('kind')
    landed = 'MPS' if (isinstance(psi0, dict) and psi0.get('kind') == 'mps') else '态矢'
    if kind == 'permutation_sector':
        weight = prepared.get('projection_weight')
        return '置换扇区 sign=%+d（投影权重 %s）→ %s' % (
            int(prepared.get('sign') or 0),
            '—' if weight is None else ('%.4g' % float(weight)), landed)
    if kind == 'ground_of':
        e0 = prepared.get('E0')
        return '另一模型基态%s → %s' % (
            '' if e0 is None else '（E₀=%.6g）' % float(e0), landed)
    if isinstance(psi0, dict):
        if psi0.get('kind') == 'mps':
            return '原生 MPS（%s）' % (psi0.get('backend') or '—')
        if psi0.get('kind'):
            return str(psi0['kind'])
    if run.get('two_body') and psi0 is None:
        # 两体 RunSpec **没有** psi0（只有 psi0_A / psi0_B / psi0_pair）。
        # 旧写法在这里直接落到 |g…g⟩，而实际初态可能是任意逐原子态——那是
        # 错误陈述，不是缺失。按身份键索引换成基组态名。
        st = run.get('states') or []
        names = []
        for key in ('psi0_A', 'psi0_B'):
            v = run.get(key)
            if isinstance(v, int) and 0 <= v < len(st):
                names.append(str(st[v].get('label', v))
                             if isinstance(st[v], dict) else str(v))
            elif (isinstance(v, (list, tuple)) and len(v) == 2
                    and v[0] == 'sup'):
                names.append('叠加 %d 项' % len(v[1] or []))
            else:
                names.append('未指定')
        pair = run.get('psi0_pair')
        if isinstance(pair, (list, tuple)) and len(pair) == 2:
            return '纠缠初态（%d 分量）｜ A: %s · B: %s' % (
                len(pair[1] or []), names[0], names[1])
        return 'A: %s · B: %s' % (names[0], names[1])
    if psi0 is None:
        return '|g…g⟩'
    if isinstance(psi0, str):
        return psi0
    if hasattr(psi0, 'shape'):
        return '态矢（shape=%s）' % (list(psi0.shape),)
    return str(psi0)


def _initial_sigma_z(run):
    """逐格点初态 ⟨σᶻ⟩；不可物化（ground/大 MPS/非态矢）时返回 ``None``。"""
    run = run or {}
    if not isinstance(run, dict):
        return None
    if _psi0_role(run) != 'physical':
        return None                      # 不吃初态 / 只是 DMRG 猜测：都不给 σᶻ 视图
    n = int(run.get('n_atoms') or ((run.get('calib') or {}).get('atoms') or []).__len__() or 0)
    if n <= 0:
        return None
    try:
        from src.core.manybody.state import initial_sigma_z
        out = initial_sigma_z(run.get('psi0'), n)
    except Exception:                               # noqa: BLE001 - 展示层绝不拖垮运行
        return None
    return None if out is None else [float(x) for x in out]


def input_view(run, config):
    config = config or {}
    keys = ('version','nbody','two_body','method','method_in',
            'n_atoms','dim','full_dim','equilibrium','want','betas','states',
            'labels','n_waves','pair','engine_kwargs','warnings','psi0_A',
            'psi0_B','psi0_pair','terms','plan_summary','decays','decays_A','decays_B',
            'quench', 'template', 'calib_summary', 'build', 'build_receipt', 'label', 'notes',
            'n_eig', 'twist', 'twist_grid', 'cylinder', 'cylinder_receipt', 'chi_sweep', 'density_scan',
            'dmrg_diag_method')
    view = {key:jsonable(run[key]) for key in keys if key in run}
    times = run.get('t')
    if times is not None and len(times):
        view.update(t_max=float(times[-1]), npts=len(times))
    # 运行层统一：kind 是唯一判别子；模型槽对**每种**运行都给一句摘要
    # （多体 = calib 摘要；单/两体 = 能级数/波数/几何 + 同一套指纹算法）。
    kind = _run_model.kind_of_run(run)
    view['kind'] = kind
    model = run.get('model') if isinstance(run.get('model'), dict) else None
    if model is not None:
        try:
            view['model_summary'] = jsonable(_run_model.model_summary(model))
        except (TypeError, ValueError, KeyError):
            view['model_summary'] = None
    # 几何取本次 RunSpec 的 calib（多体唯一模型）；单/两体没有 calib 时留空。
    view['atoms'] = jsonable((run.get('calib') or {}).get('atoms') or [])
    # Only the small, JSON-facing configuration is exposed. Native state
    # tensors and vectors belong in artifacts, not a polling response.
    view['config'] = {key:jsonable(value) for key,value in config.items()
                      if isinstance(value,(str,int,float,bool,type(None)))}
    if isinstance(run.get('psi0'),dict):
        view['psi0'] = {key:jsonable(run['psi0'].get(key))
                        for key in ('kind','backend','order','charge_sector')}
    elif hasattr(run.get('psi0'),'shape'):
        view['psi0'] = {'kind':'vector','shape':list(run['psi0'].shape)}
    else:
        view['psi0'] = jsonable(run.get('psi0'))
    # 磁场只属于单/两体的物理设置；多体模型里没有"场"这个概念（场已被标定进 calib）。
    view['field'] = (None if _run_model.is_many_kind(kind) else
                     {'B_gauss': config.get('field.B_gauss', 0),
                      'E_vpcm': config.get('field.E_vpcm', 0)})
    # 白名单投影会**静默**丢字段（实测 absorbed_fraction / mean_k 根本不进卡片）。
    # 不猜它们该怎么画，但至少要说出来：缺键好过假值，说出来好过假装没有。
    projected = set(keys) | {'kind', 'model_summary', 'atoms', 'config', 'psi0',
                             'field', 'want_label', 'psi0_role', 'psi0_label',
                             'drive', 'observables', 'drives_preview', 'algorithm'}
    dropped = sorted(str(k) for k in run
                     if k not in projected and not str(k).startswith('_'))
    if dropped:
        view['dropped_fields'] = dropped[:24]
    role = _psi0_role(run)
    view['want_label'] = _want_label(run)
    # 不用初态的请求（基态/热力学/态密度/ramp）不该在卡片上摆一行“初态”。
    view['psi0_role'] = role
    view['psi0_label'] = _psi0_label(run) if role != 'none' else None
    try:
        view.update(project_input_view(run, config))
    except (ValueError, TypeError, KeyError, AssertionError) as exc:
        view['drive'] = None
        view['observables'] = {'pauli_count': 0, 'link_count': 0, 'loop_count': 0}
        view['drives_preview'] = []
        view['drive_preview_note'] = str(exc)
    return view


def capture_input(run, config):
    return dict(view=input_view(run, config), calib=run.get("calib"),
                model=run.get("model"), idmrg=run.get('idmrg'),
                initial_sigma_z=_initial_sigma_z(run), labels=run.get("labels"),
                method=str(run.get("method", "")))
