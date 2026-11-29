"""EL 的 AI 工具面：把能力包装成 dsh 原生形态的工具（Phase 4 判据的落地）。

命名守 Phase 4 守卫（动词_宾语、无视图名、无前缀）；每个 description 只含
任务概念（L4），不含框架/实现词汇；output.schema 显式声明 required 键。

工具经 Gate 写、经 Surface 跑——**没有一条路径绕过写入门**（洞1/洞2 的
Phase 5 侧证：AI 拿到的就是这些工具，物理演化只有 run_sim→Surface.run 一条）。

## `default` 声明是**必填项**（R5 三分法，2026-09-25 第 3 段）

框架的 null 垫片**只读声明里的 `default` 键**，**不读**闭包签名——写工具体常被
`def wrapped(**kwargs)` 包一层，签名侧恒为空集（EL 的 `hub.py` 注释记过 P1-8 同款）。
三分规则：

- 声明有 `default` 且**非 None** ⇒ 客户端送显式 `null` 时**丢键**，让闭包真默认生效；
- 声明有 `default` 且**为 None** ⇒ 保留 `null`（那是"清空"语义的唯一表达）；
- 声明**没有** `default` 键 ⇒ 视同真默认 `None` ⇒ 同样保留 `null`。

⇒ 凡闭包真默认**非 None** 的参数，**必须**在声明里写出该默认值（共 **10 个**：
`set_config.reason`、`set_drive.{pol,pulse,detuning_mhz,mode,atom,name,reason}`、
`read_waves.atom`、`reset_config.reason`）；真默认就是 `None` 的参数（8 个）
**一律不声明**——声明成 `null` 会落进第二格，语义不同。
判据 `checks/mcp_defaults_selfcheck.py` 守这条（**完备 + 唯一**），并断言
"显式 null ⇒ 到达工具体的是真默认"。

## Known Limitations and Deferred Work

- 工具函数是纯闭包工厂（build_tools 返回注册进宿主 ctx.tools 的形状）；真
  dsh defineTool 适配在部署接线时做，这里形状已对齐（ToolRegistry.register 可直挂）。
- run_sim 同步返回摘要（不含大数组 pops）；要完整演化数据走 artifact 指针，
  等 Jobs/Spill 的 dsh Provider 接线后再开（避免现在塞一个没人消费的大回执）。
"""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from dataclasses import replace
from mecha.execution import ExecutionBoundary
from mecha.operations import operation

from collections.abc import Mapping

from mecha.authority import Authority, Mode
from mecha.errors import MechaError, UnknownOp
from mecha.gate import Channel, Gate
from mecha.providers.codeact import Action, CodeAct
from mecha.providers.jobs import JobRegistry
from mecha.surface import EntryKind, ExecutionContext, Surface
from mecha.tools import CURRENT_CALL_ID, ToolRegistry

from .engine import ElEngine

# —— 任务概念词汇（description 只准用这些，禁框架内部词）——
# 每个工具的 execute 闭包捕获 (gate, surface, engine, channel)。

#: run_actions 声明的只读查询名（**单一来源**：description 由它生成、Surface
#: QUERY 注册由它驱动、判据按它逐个验真——审查②a：声明与能力面不许两套账）。
#: CodeAct 内置 op（estimate/summary/run/schema）不在此列，见 providers/codeact。
#: read_waves 既是顶层工具（实测报告 P1-7：常见查询该一步问到），也保留为
#: 查询项复用同一份 execute（一份实现两处用，不造第二真值）。
DOMAIN_QUERY_OPS = ("read_config", "query_params", "preview_run", "query_levels",
                    "read_waves")

#: set_drive 的 atom 参数 → 写回的配置键（②b，ADR 2026-09-23-EL驱动手感）。
_WAVE_KEY = {"single": "dynamic.waves_single",
             "A": "dynamic.waves_A", "B": "dynamic.waves_B"}


def build_tool_registry(engine: ElEngine, gate: Gate, surface: Surface,
                        authority: Authority, channel: Channel,
                        jobs: JobRegistry) -> ToolRegistry:
    """Declare EL capabilities once and project them to AI tools.

    The domain handlers stay here; lifecycle, operation identity, run records,
    job mode, result references and execution checks are mecha's.
    """
    from mecha.commands import CommandSpec
    from mecha.projection import ProjectionOverrides, project
    from mecha.surface import ExecutionContext

    execution = getattr(engine, "execution", None) or ExecutionBoundary(gate)
    engine.execution = execution
    commands = surface.commands
    commands.execution = execution
    commands.runs = getattr(engine, "runs", None)
    commands.jobs = jobs

    reg = ToolRegistry()
    schema = engine.schema()
    settable = list(schema["settable_keys"])

    def _coerce(rec: dict, value):
        tname = (rec or {}).get("type")
        if isinstance(value, str) and tname in ("int", "float"):
            s = value.strip()
            try:
                return int(s) if tname == "int" else float(s)
            except ValueError:
                return value
        return value

    def _set(key: str, value, reason: str = "ai tool"):
        rec = dict(schema["config"]).get(key) or dict(schema["solve"]).get(key) or {}
        before = gate.snapshot.get(key)
        ev = gate.set(channel, key, _coerce(rec, value), reason=reason,
                      call_id=CURRENT_CALL_ID.get())
        return {"ok": True, "key": key, "applied": True,
                "before": before, "resolved": ev.after,
                "readback": gate.snapshot.get(key)}

    def _build_calib(build=None, file=None, atoms=None, arc=None,
                     reason="ai build_calib"):
        if not build and not (file or atoms or arc):
            build = dict(gate.snapshot.get('manybody.build') or {})
        out = engine.build_calib({'build': build, 'file': file,
                                  'atoms': atoms, 'arc': arc})
        with gate.history.transaction():
            gate.set_batch(channel, {'manybody.build': out['build'],
                                     'manybody.calib': out['calib']}, reason=reason,
                           call_id=CURRENT_CALL_ID.get())
        return {'ok': True, 'calib_summary': out['summary'],
                'build_receipt': out['receipt'], 'build': out['build']}

    def _input_ref(snapshot=None):
        payload = json.dumps(gate.snapshot if snapshot is None else snapshot,
                             sort_keys=True, default=str).encode()
        return {"kind": "el_config", "namespace": "el", "id": "current",
                "revision": hashlib.sha256(payload).hexdigest()[:16]}

    def _add(name, description, properties, required, output_required, handler,
             *, side_effect, execution="inline", overrides=None):
        spec = CommandSpec(
            name=name, description=description,
            parameters={"type": "object", "properties": properties,
                        "required": list(required)},
            output_schema={"type": "object", "required": list(output_required)},
            side_effect=side_effect, execution=execution,
            recording="minimal")
        commands.register(spec, handler)

        def tool_execute(**kwargs):
            out = commands.invoke(name, kwargs, context=ExecutionContext(),
                                  gate=gate, channel=channel,
                                  input_ref=_input_ref() if side_effect else None)
            if out.get("is_error"):
                error = out.get("error") or {}
                info = error.get("info") or {}
                raise MechaError(error.get("message", f"{name} failed"),
                                 kind=info.get("kind", "tool_error"))
            value = dict(out.get("value") or {})
            if out.get("operation_id"):
                value.setdefault("operation_id", out["operation_id"])
            return value

        reg.register(project(spec, execute=tool_execute, overrides=overrides))

    def _call(fn):
        def handler(*, context, **kwargs):
            return fn(**kwargs)
        return handler

    def _add_run():
        from remote_compute.device import device_names
        devices = device_names(engine._el_root)
        spec = CommandSpec(
            name="run",
            description=(
                "按当前配置真正跑一次演化，返回终态布居摘要（top 态 + 平均布居）。"
                "同步用 run_sim；长任务用 submit_job 提交，立即返回 run_id。"),
            parameters={"type": "object", "properties": {
                "device": {"type": "string", "enum": devices, "default": "local",
                           "description": "本次运行设备，默认 local（本机）"},
                "cancel_after_sec": {"type": "number",
                                     "description": "可选：超过此秒数自动请求取消"}},
                        "required": []},
            output_schema={"type": "object", "required": ["ok"]},
            side_effect=True, execution="inline", recording="minimal", run_record=True)
        # mecha captures the command arguments in each job's closure. Keep the
        # frozen snapshot there, while projecting only public inputs to AI.
        internal = replace(spec, parameters={
            **spec.parameters, "properties": {
                **spec.parameters["properties"], "_submission": {"type": "object"},
            },
        })

        def run(*, context, cancel_after_sec=None, device="local", _submission=None):
            submission = _submission or {}
            return _run_sim(engine, gate, context, cancel_after_sec,
                            spec=submission.get("snapshot"), device=device,
                            isolated=submission.get("isolated", False))

        commands.register(internal, run)

        def make_execute(mode):
            def tool_execute(**kwargs):
                snapshot = deepcopy(dict(gate.snapshot))
                args = {**kwargs, "_submission": {"snapshot": snapshot, "isolated": mode == "job"}}
                out = commands.invoke("run", args, context=ExecutionContext(),
                                      gate=gate, channel=channel, execution=mode,
                                      input_ref=_input_ref(snapshot))
                if out.get("is_error"):
                    error = out.get("error") or {}
                    info = error.get("info") or {}
                    raise MechaError(error.get("message", "run failed"),
                                     kind=info.get("kind", "tool_error"),
                                     hint=info.get("hint", ""), suggest=info.get("suggest", ""))
                value = dict(out.get("value") or {})
                value.setdefault("device", kwargs.get("device", "local"))
                if out.get("operation_id"):
                    value.setdefault("operation_id", out["operation_id"])
                return value
            return tool_execute

        for name, mode, desc in (
                ("run_sim", "inline",
                 "按当前配置真正跑一次演化，返回终态布居摘要。"),
                ("submit_job", "job",
                 "把当前配置提交为后台演化，立即返回 accepted + run_id；用 read_job 查。")):
            reg.register(project(
                spec, execute=make_execute(mode),
                overrides=ProjectionOverrides(
                    rename={spec.name: name}, description=desc)))

    def _submit_group(name=None, axis=None, points=None, metric=None, plan=None,
                      group_id=None, reason='AI 编排', device='local', note=None):
        """一次提交一组参数扫描，跑完把组清单写回每条成员卡片。"""
        from mecha.surface import ExecutionContext
        from mecha_v2.groups import PLANS, manifest, metric_value
        ctx = ExecutionContext()
        pts = list(points or [])
        if not pts:
            raise MechaError('points 为空：至少给一个点', kind='bad_group',
                             hint='每点 {label, x, spec_patch}；spec_patch 覆盖当前配置')
        preset = dict(PLANS.get(str(plan or '')) or {})
        axis = dict(axis or preset.get('axis') or {})
        metric = dict(metric or preset.get('metric') or
                      dict(path='final_top_pop', key=None, label='末态布居', unit='1'))
        name = str(name or preset.get('label') or '参数扫描')
        gid = str(group_id or '') or None
        base = deepcopy(dict(gate.snapshot))
        results = []
        from mecha_v2.groups import new_id
        gid = gid or new_id()
        for i, raw in enumerate(pts):
            p = dict(raw or {})
            patch = dict(p.get('spec_patch') or p.get('spec') or {})
            snap = {**base, **patch}
            label = str(p.get('label') or ('点 %d' % (i + 1)))
            meta = dict(id=gid, label=name, plan=plan, index=i,
                        axis=dict(axis), value=p.get('x'),
                        n_points=len(pts), point_label=label)
            row = dict(x=p.get('x'), label=label, run_id=None, status='failed',
                       y=None, error=None)
            try:
                out = engine.run(snap, context=ctx, device=device, reason=reason,
                                 group=meta)
            except Exception as exc:                                # noqa: BLE001
                row['error'] = str(exc)[:200]
                results.append(row)
                continue
            row['run_id'] = out.get('run_id')
            row['status'] = 'completed' if out.get('ok') else 'failed'
            if not out.get('ok'):
                row['error'] = str(out.get('hint') or out.get('msg') or '运行无有效结果')[:200]
            row['y'] = metric_value(out, metric)
            results.append(row)
        group = manifest(name, axis, metric, results, plan=plan, group_id=gid, note=note)
        el = getattr(engine, 'el_results', None)
        if el is not None:
            for row in results:
                if row.get('run_id'):
                    try:
                        el.cards.set_group(row['run_id'], group)
                    except (OSError, ValueError):
                        pass
        return dict(ok=all(r['status'] == 'completed' for r in results),
                    group_id=group['id'], label=name, plan=plan,
                    n_points=len(results), counts=group['counts'],
                    points=[{k: r[k] for k in ('x', 'label', 'run_id', 'status', 'y', 'error')}
                            for r in results],
                    axis=group['axis'], metric=group['metric'])

    _add('submit_group',
         '一次提交一组参数扫描（编排）：points 里每点给 {label, x, spec_patch}，'
         'EL 顺序跑完并把组清单写回每条成员卡片，供组卡片折叠展示。'
         '适合固定形态的扫描（超参数网格）；需要按中间结果自适应补点，'
         '就在自己的沙箱里循环调用本工具，用同一个 group_id 追加。',
         {'name': {'type': 'string', 'description': '组名（显示在组卡片上）'},
          'axis': {'type': 'object', 'description': '参数轴 {name, unit}'},
          'points': {'type': 'array', 'description':
                     '[{label, x, spec_patch}]；spec_patch 覆盖当前配置的键'},
          'metric': {'type': 'object', 'description':
                     '取哪个标量 {path, key?, label?, unit?}；缺省取 final_top_pop 最大值'},
          'plan': {'type': 'string', 'enum': sorted(['rr_curve', 'stirab']),
                   'description': '已知形态的预设（可省：再传 metric/axis 覆盖）'},
          'group_id': {'type': 'string', 'description': '追加到已有组时传它'},
          'note': {'type': 'string', 'description': '一句话备注（写在组卡片上）'},
          'device': {'type': 'string', 'default': 'local'}},
         ['points'],
         ['ok', 'group_id', 'points'],
         _call(_submit_group), side_effect=True)
    _add("build_calib",
         "把外部模型**转换成 calib**：写出 manybody.calib，并把这次真正用掉的入参写进 "
         "manybody.build（同一份数据，不存副本）。两种来源："
         "build={source:\"file\", file:\"x.json\"}（读 <EL>/.mecha-v2/calib/ 下的 JSON）或 "
         "build={source:\"arc\", atoms:[…g/r 原子…], arc:{B_gauss,n_window,r_cut_um,"
         "second_order,guard_mhz,periods_um}}；也可以直接给 file / atoms+arc 参数。"
         "不传任何参数时读已有的 manybody.build 重跑一次装配。返回 calib 摘要与回执。",
         {"build": {"description": "装配入参：{source:'file',file} 或 {source:'arc',atoms,arc}"},
          "file": {"type": "string", "description": "calib JSON 文件名（相对 calib 目录）"},
          "atoms": {"description": "ARC 路的原子表：[{g,r,pos,…}]"},
          "arc": {"description": "ARC 参数：{B_gauss,n_window,r_cut_um,second_order,guard_mhz,periods_um}"},
          "reason": {"type": "string", "default": "ai build_calib",
                     "description": "一句话说明这次转换的目的（进留痕）"}},
         [], ["ok", "calib_summary"], _call(_build_calib), side_effect=True)

    _add("set_config",
         "设置一个配置键的值。键必须是可写配置键（见 query_params 的清单）。"
         "改引擎内部常量会被拒。设置后立即可被 estimate_run/preview_run/run_sim 读到。"
         "reason 用一句中文写清这次改动的目的（会进操作留痕、供人监控）。",
         {"key": {"type": "string", "description": "可写配置键，如 dynamic.t_max"},
          "value": {"description": "新值（任意 JSON 形态），类型须匹配该键（见 query_params）"},
          "reason": {"type": "string", "default": "ai tool",
                     "description": "一句话中文说明改动目的（进留痕，如'把演化时长拉到 200ns 看完整拉比振荡'）"}},
         ["key", "value"], ["ok", "key"], _call(_set), side_effect=True)

    _add("read_config",
         "读取当前所有已设置的配置键与其值（快照）。用于确认改动是否生效。",
         {}, [], ["ok", "config"], _call(lambda: {"ok": True, "config": gate.snapshot}),
         side_effect=False)

    _add("query_params",
         "列出所有可写配置键的元数据：类型、单位、值域、枚举、说明。"
         "写 set_config 前先查这里，避免类型/枚举错。",
         {}, [], ["ok", "keys"], _call(lambda: {
             "ok": True,
             "keys": {k: {kk: vv for kk, vv in v.items()
                          if kk in ("type", "unit", "lo", "hi", "enum", "desc", "default")}
                      for k, v in dict(schema["config"]).items() if k in settable}
             | {k: {kk: vv for kk, vv in v.items()
                    if kk in ("type", "unit", "lo", "hi", "desc")}
                for k, v in dict(schema["solve"]).items()},
         }), side_effect=False)

    _add("estimate_run",
         "预估按当前配置跑一次要花多久、规模多大（不真正演化）。"
         "先看它决定要不要调小基组或时长。",
         {}, [], ["ok", "est_sec"], _call(lambda: {"ok": True, **engine.estimate(gate.snapshot)}),
         side_effect=False)

    _add("preview_run",
         "预览当前配置会驱动哪些跃迁、基组够不够（不演化）。"
         "多体时含分段驱动的段数/t0 与 Pauli 串计数；若报缺组，先补 groups.list "
         "再 run_sim，否则结果失真。",
         {}, [], ["ok", "basis_enough"], _call(lambda: {"ok": True, **engine.preview(gate.snapshot)}),
         side_effect=False)

    _add("query_levels",
         "列出当前基组解析出的量子态（label + 身份键 + 能量 MHz）。"
         "设初态 dynamic.psi_single 的身份键就从这里取，别猜索引。",
         {}, [], ["ok", "n_states", "states"],
         _call(lambda: {"ok": True, **engine.list_levels(gate.snapshot)}),
         side_effect=False)

    _add_run()


    def _read(*, context, job_id=None, run_id=None, wait_s=None):
        job_id = run_id or job_id
        if not job_id:
            return {"ok": True, "runs": commands.runs.list(limit=50)}
        import time
        deadline = time.monotonic() + max(0.0, float(wait_s or 0))
        while True:
            try:
                value = commands.read_run(job_id)
            except FileNotFoundError as exc:
                raise MechaError(str(exc), kind="unknown_run") from exc
            if value.get("status") in ("succeeded", "failed", "cancelled", "unknown"):
                return _run_status_view(value)
            if time.monotonic() >= deadline:
                return _run_status_view(value)
            time.sleep(0.1)

    def _run_sim_entry(*, cancel_after_sec=None, device="local", **kw):
        return _run_sim(engine, gate, cancel_after_sec=cancel_after_sec,
                        spec=None, device=device, isolated=(device != "local"))

    _add("run_sim",
         "同步跑一次演化，返回终态布居摘要（top 态 + 平均布居）。"
         "长任务用 submit_job；本工具不能从外部取消。",
         {"cancel_after_sec": {"type": "number", "description": "超时自动请求取消"},
          "device": {"type": "string", "default": "local", "description": "local 或远程设备名"}},
         [], ["ok", "method", "n_t", "n_states", "top_states_avg_pop", "final_top_pop"],
         _call(_run_sim_entry), side_effect=True)

    def _submit_job_entry(*, cancel_after_sec=None, device="local"):
        from mecha.surface import ExecutionContext
        return _run_sim(engine, gate, cancel_after_sec=cancel_after_sec,
                        spec=None, device=device, isolated=(device != "local"))

    _add("submit_job",
         "把当前配置提交为后台演化，立即返回 accepted + run_id；用 read_job 查。",
         {"cancel_after_sec": {"type": "number", "description": "超时自动取消"},
          "device": {"type": "string", "default": "local", "description": "local 或远程设备名"}},
         [], ["ok", "accepted", "run_id"], _call(_submit_job_entry), side_effect=True)

    _add("read_job",
         "查后台运行状态：给 run_id 查单个；不给则列最近运行。"
         "wait_s>0 时等待终态或超时。",
         {"job_id": {"type": "string", "description": "兼容旧名；等同 run_id"},
          "run_id": {"type": "string", "description": "submit_job 返回的 run_id；省略则列最近运行"},
          "wait_s": {"type": "integer", "description": "最多阻塞秒数"}},
         [], ["ok"], _read, side_effect=False)

    def _cancel(*, context, job_id=None, run_id=None):
        rid = run_id or job_id
        if not rid:
            raise MechaError("缺少 run_id", kind="missing_run_id")
        return {"ok": True, **commands.cancel_run(rid)}

    _add("cancel_job",
         "请求取消后台运行（下一个计算步边界生效；已结束的取消不报错）。",
         {"job_id": {"type": "string", "description": "兼容旧名；等同 run_id"},
          "run_id": {"type": "string", "description": "submit_job 返回的 run_id"}},
         [], ["ok", "run_id"], _cancel, side_effect=True)

    _add("set_drive",
         "给一对量子态之间加一个驱动场。src/tgt 用 query_levels 的身份键。"
         "强度二选一：rabi_mhz 或 intensity_mwcm2；时长 pulse='pi'/'pi2' 或 duration_ns；"
         "偏振 pol=π/σ+/σ-；默认追加，mode='replace' 整组替换。",
         {"src": {"description": "源态身份键"}, "tgt": {"description": "目标态身份键"},
          "rabi_mhz": {"description": "拉比频率 MHz"}, "intensity_mwcm2": {"description": "光强 mW/cm²"},
          "pol": {"type": "string", "default": "π", "description": "偏振 π/σ+/σ-"},
          "pulse": {"type": "string", "default": "", "description": "pi / pi2；省略用 duration_ns"},
          "duration_ns": {"description": "脉冲时长 ns"},
          "detuning_mhz": {"default": 0.0, "description": "失谐 MHz"},
          "mode": {"type": "string", "default": "append", "description": "append / replace"},
          "atom": {"type": "string", "default": "single", "description": "single / A / B"},
          "name": {"type": "string", "default": "drive", "description": "波形名"},
          "reason": {"type": "string", "default": "ai set_drive", "description": "目的说明"}},
         ["src", "tgt"], ["ok", "key", "wave"],
         _call(lambda src, tgt, rabi_mhz=None, intensity_mwcm2=None,
               pol="π", pulse="", duration_ns=None, detuning_mhz=0.0,
               mode="append", atom="single", name="drive", reason="ai set_drive":
               _set_drive(engine, gate, channel, src, tgt, pol=pol,
                          rabi_mhz=rabi_mhz, intensity_mwcm2=intensity_mwcm2,
                          pulse=pulse, duration_ns=duration_ns,
                          detuning_mhz=detuning_mhz, mode=mode, atom=atom,
                          name=name, reason=reason)),
         side_effect=True)

    _add("read_waves",
         "看当前挂了哪些驱动波（名字/频率/光强/偏振/包络/时长/起始时刻）。"
         "两体演化 atom 取 A / B；单体默认 single。",
         {"atom": {"type": "string", "default": "single", "description": "single / A / B"}},
         [], ["ok", "atom", "waves"], _call(lambda atom="single": _read_waves(gate, atom)),
         side_effect=False)

    _add("reset_config",
         "把当前所有已设置的配置键清空回默认（含驱动波形清单）。"
         "reason 用一句中文说明目的。",
         {"reason": {"type": "string", "default": "ai reset_config",
                     "description": "一句话中文说明清空目的（进留痕）"}},
         [], ["ok", "cleared", "n"], _call(lambda reason="ai reset_config": _reset(gate, channel, reason)),
         side_effect=True)

    for _qn in DOMAIN_QUERY_OPS:
        _tool = reg.get(_qn)
        surface.register(EntryKind.QUERY, _qn, _tool.execute,
                         called_by="framework:CodeAct.run_actions")

    _add("run_actions",
         "一次提交一串动作按序执行。每步 {op,args}：op 可为 estimate/summary/"
         "run/schema，或 " + " / ".join(DOMAIN_QUERY_OPS) + "。"
         "run/estimate 支持 spec、spec_patch；pick 只回关注量；失败即停。",
         {"actions": {"type": "array", "description": "动作列表"},
          "spec": {"type": "object", "description": "run/estimate 的整表配置"},
          "spec_patch": {"type": "object", "description": "在现有配置上覆写"},
          "pick": {"type": "array", "description": "只回这些键路径"}},
         ["actions"], ["ok", "steps", "stopped_at"],
         _call(lambda actions, spec=None, spec_patch=None, pick=None:
               _run_actions(engine, surface, gate, channel, actions, spec, spec_patch, pick)),
         side_effect=True)

    # ---- 只读探针 / 组 / 存档 / 写权（与运行能力同层，都是薄包装） ----
    def _read_write_authority():
        try:
            mode = authority.mode()
            view = {"mode": str(mode), "ai_can_write": "ai" in str(mode).lower()}
        except Exception as exc:
            view = {"mode": "unknown", "ai_can_write": None,
                    "error": str(exc)[:120]}
        return {"ok": True, **view}

    _add("read_write_authority",
         "读当前写权：现在哪些软件在跑、各自归谁写、怎么切到人工。"
         "只读自省；写被拒之后先调它。",
         {}, [], ["ok", "mode"], _call(_read_write_authority), side_effect=False)

    def _remote_probe(device="local"):
        import subprocess
        from remote_compute.device import SshDevice
        probe = """
import json, os, platform, sys
from pathlib import Path
out = {'python': sys.version.split()[0], 'platform': platform.platform()[:120]}
out['executable'] = sys.executable
for mod in ('torch', 'cupy', 'numpy', 'scipy'):
    try:
        m = __import__(mod)
        out[mod] = getattr(m, '__version__', '?')
    except Exception:
        out[mod] = None
torch = __import__('torch') if out.get('torch') else None
if torch is not None:
    try:
        out['cuda'] = bool(torch.cuda.is_available())
        if out['cuda']:
            out['gpu'] = torch.cuda.get_device_name(0)
            out['gpu_mem_gb'] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
    except Exception as exc:
        out['cuda'] = 'error: ' + str(exc)[:80]
base = Path(os.environ.get('LOCALAPPDATA', os.path.expanduser('~'))) / 'ELCompute'
out['deployed_versions'] = sorted(p.name for p in base.glob('*')) if base.is_dir() else []
out['ok'] = True
print(json.dumps(out))
"""
        try:
            if str(device) == "local":
                import sys as _sys
                cmd = [_sys.executable, "-B", "-c", probe]
            else:
                cmd = SshDevice.load(device).command(["-B", "-c", probe], deployed=True)
            proc = subprocess.run(cmd, capture_output=True, timeout=90)
        except FileNotFoundError:
            return {"ok": False, "device": device, "reachable": False,
                    "error": "找不到 ssh 可执行文件"}
        except subprocess.TimeoutExpired:
            return {"ok": False, "device": device, "reachable": True,
                    "error": "探针超时 90 s"}
        if proc.returncode != 0:
            from remote_compute.client import clean_stderr
            return {"ok": False, "device": device, "reachable": True,
                    "error": clean_stderr(proc.stderr.decode("utf-8", "replace"))[:300],
                    "returncode": proc.returncode}
        try:
            return json.loads(proc.stdout.decode("utf-8", "replace").strip().splitlines()[-1])
        except Exception as exc:
            return {"ok": False, "device": device, "reachable": True,
                    "error": "探针输出无法解析: " + str(exc)[:120]}

    _add("remote_probe",
         "远程环境探针：可达性、python/torch/cupy 版本、GPU 型号与显存、"
         "已部署的 EL 源码版本。device=local 也适用。",
         {"device": {"type": "string", "default": "local",
                     "description": "local 或 devices.json 里登记的名字"}},
         [], ["ok", "device", "reachable"], _call(_remote_probe), side_effect=False)

    def _read_group(group_id=None):
        from mecha_v2 import groups
        el = getattr(engine, "el_results", None)
        if el is None:
            raise MechaError("结果层未就绪", kind="no_results")
        root = el.cards.root.parent
        if not group_id:
            import glob
            files = sorted(glob.glob(str(root / "groups" / "*.json")),
                           key=lambda p: -os.path.getmtime(p))
            out = []
            for f in files[:20]:
                try:
                    out.append(groups.read(root, os.path.basename(f)[:-5]))
                except Exception:
                    pass
            return {"ok": True, "groups": out, "state": "list"}
        try:
            return {"ok": True, **groups.read(root, str(group_id))}
        except FileNotFoundError:
            raise MechaError("组不存在", kind="unknown_group")

    _add("read_group",
         "查一个编排组的清单与进度：不给 group_id 则列出最近的组。",
         {"group_id": {"type": "string", "description": "submit_group 返回的 group_id"}},
         [], ["ok", "group_id", "state", "counts"], _call(_read_group), side_effect=False)

    def _cancel_group(group_id):
        from mecha_v2 import groups
        el = getattr(engine, "el_results", None)
        root = el.cards.root.parent if el is not None else None
        if not group_id:
            raise MechaError("缺少 group_id", kind="missing_group_id")
        try:
            g = groups.read(root, str(group_id))
        except Exception:
            g = {"id": group_id}
        # 运行中取消由 jobs 层按 run_id 逐个请求；这里把组标记 + 成员卡片同步。
        cancelled = []
        for point in g.get("points", []):
            rid = point.get("run_id")
            if rid and point.get("status") in ("queued", "running", None):
                try:
                    cancelled.append({"run_id": rid,
                                      **jobs.cancel(rid)})
                except Exception as exc:
                    cancelled.append({"run_id": rid, "error": str(exc)[:120]})
            elif point.get("status") == "queued":
                point["status"] = "cancelled"
                point["error"] = "已取消（未开始）"
        g["state"] = "cancelled"
        groups.save(root, g)
        if el is not None:
            for p in g.get("points", []):
                if p.get("run_id"):
                    try:
                        el.cards.set_group(p["run_id"], g)
                    except Exception:
                        pass
        return {"ok": True, "group_id": group_id, "cancel_requested": True,
                "cancelled": cancelled, "running_point": g.get("running_point")}

    _add("cancel_group",
         "取消一个编排组：队列里还没开始的点全部标记取消，正在跑的那点请求取消，"
         "并且不再自动推进下一格。",
         {"group_id": {"type": "string", "description": "submit_group 返回的 group_id"}},
         ["group_id"], ["ok", "group_id", "cancel_requested"],
         _call(_cancel_group), side_effect=True)

    def _read_spec(run_id):
        rid = str(run_id or "").strip()
        if not rid:
            raise MechaError("缺少 run_id", kind="missing_run_id")
        el = getattr(engine, "el_results", None)
        if el is None:
            raise MechaError("结果层未就绪", kind="no_results")
        try:
            spec = el.cards.read_spec(rid)
            meta = el.cards.meta(rid)
        except FileNotFoundError as exc:
            raise MechaError("该卡片没有保存 spec", kind="spec_unavailable") from exc
        return {"ok": True, "run_id": rid, "spec": spec,
                "sha256": meta.get("spec_sha256"), "bytes": meta.get("spec_bytes")}

    _add("read_spec",
         "读回这次运行的完整 spec（当时真正落地的配置快照）。卡片上的 "
         "input_view 只是投影；要复现光强、external、waves 必须用这里。",
         {"run_id": {"type": "string", "description": "run_id（卡片 id）"}},
         ["run_id"], ["ok", "run_id", "spec"], _call(_read_spec), side_effect=False)

    return reg


def _run_status_view(value):
    """Project a neutral RunRecord into the task/card status vocabulary."""
    import time
    out = {"ok": True, **value}
    status = value.get("status")
    out["state"] = {"accepted": "running", "running": "running",
                    "succeeded": "done", "failed": "failed",
                    "cancelled": "cancelled", "unknown": "unknown"}.get(
                        status, status)
    progress = value.get("progress") or {}
    fraction = progress.get("fraction")
    if fraction is not None:
        out["progress_percent"] = round(100.0 * float(fraction), 2)
    elif status == "succeeded":
        out["progress_percent"] = 100.0
    else:
        out["progress_percent"] = 0.0
    if status in ("succeeded", "failed", "cancelled", "unknown"):
        out["eta_s"] = 0.0
    elif fraction and 0.0 < float(fraction) < 1.0 and value.get("created_at"):
        elapsed = max(0.0, time.time() - float(value["created_at"]))
        out["eta_s"] = round(elapsed * (1.0 - float(fraction)) / float(fraction), 1)
    if status in ("accepted", "running"):
        out["note"] = "协作式取消：在下一个两站点步边界生效"
    return out


def _run_actions(engine: ElEngine, surface: Surface, gate: Gate,
                 channel: Channel, actions, spec=None, spec_patch=None,
                 pick=None):
    """把一串结构化动作交给 CodeAct 编排（逐子调用记日志，可归因）。

    **审计落一份进程内临时 History，不混进账**（总纲 §5.2②：账
    与操作者行为史是两份资产）。若把 `codeact.N` 写进域史，Gate 重启折叠快照
    会把这些审计事件当域状态吃进去 ⇒ read_config 出噪声、存档 load 被 validate
    当场拒。操作者行为史归宿主（dsh 按 call_id 记），这里逐步随回执如实返回。

    实测第二轮 §4 的三处顺手感（都在编排入口做适配，CodeAct 内核不动）：
    - **spec_patch**（4-1）：run/estimate 的配置支持"在现有配置上只改几个键"
      （顶层或每步 args 均可，步级优先）——扫描不必每点重抄全量 spec。
    - **op 别名**（4-2）：`estimate_run`/`run_sim` 直接映射到内置 `estimate`/`run`，
      工具名与 op 名不再两套账。
    - **pick**（4-4）：只回关注量（键路径投影每步 output），扫描 50 点不撑爆上下文。
    """
    if not isinstance(actions, (list, tuple)):
        raise MechaError("actions 必须是列表", kind="bad_action",
                         hint='形如 [{"op": "estimate"}, {"op": "run"}]')
    if pick is not None and not isinstance(pick, (list, tuple)):
        raise MechaError("pick 必须是键路径列表", kind="bad_action",
                         hint='如 ["final_top_pop", "method"]；一层键用点分层')
    acts = []
    for a in actions:
        if not isinstance(a, Mapping) or "op" not in a:
            raise MechaError(f"动作项 {a!r} 缺 op", kind="bad_action",
                             hint='每项须是 {"op": 名称, "args": 对象}')
        op = str(a["op"])
        if op in _OP_ALIAS:
            op = _OP_ALIAS[op]
        args = dict(a.get("args") or {})
        if op in ("run", "estimate"):
            if "spec" not in args:
                base = dict(spec) if spec else dict(gate.snapshot)
                step_patch = args.pop("spec_patch", None)
                if step_patch is None and spec is None and spec_patch:
                    step_patch = spec_patch        # 顶层 patch（步没给才生效）
                if step_patch is not None:
                    if not isinstance(step_patch, Mapping):
                        raise MechaError("spec_patch 必须是对象", kind="bad_action",
                                         hint='形如 {"dynamic.t_max": 500}')
                    base.update(step_patch)
                args["spec"] = base
            else:
                args.pop("spec_patch", None)       # 整表优先，patch 不掺和
        acts.append(Action(op=op, args=args))
    actor = channel.actor                      # 恒为 'ai'（通道钉死，改不了）
    audit = gate.history
    def _dispatch(op, args, ctx):
        if op == "run":
            spec = args.get("spec")
            if not isinstance(spec, Mapping):
                raise MechaError("run 动作需要 args['spec'] 映射", kind="bad_action")
            with operation("el.scan.run", child=True, actor=actor,
                           call_id=CURRENT_CALL_ID.get(), source="el.run_actions") as child:
                output = dict(engine.run(deepcopy(spec), context=ctx,
                                         device=args.get("device", "local")))
                gate.record("scan.run", "", {"input": deepcopy(spec),
                    "operation_id": child.id, "parent_id": child.parent_id,
                    "result_ref": output.get("result_ref"), "ok": output.get("ok")},
                    actor, "扫描单次运行", operation_id=child.id)
                return output
        if op == "estimate":
            return engine.estimate(dict(args.get("spec", {})))
        if op == "summary":
            return engine.summary()
        if op == "schema":
            return engine.schema()
        raise UnknownOp(op, kind="unknown_action")

    codeact = CodeAct(surface, audit, lambda: actor, dispatcher=_dispatch)
    res = codeact.run(acts, call_id=CURRENT_CALL_ID.get())
    # 实测报告 P1-6：结果要**带名字、可自读**——每步回执 {index, op, ok,
    # detail, output}（output 直接挂进步里，不再靠 index 与位置数组对齐）；
    # 成功步 detail 给短摘要（回执首个标量键值），失败步 detail 是教学原因。
    steps = []
    for s in res.steps:
        out = res.outputs[s.index] if s.index < len(res.outputs) else None
        if pick and s.ok:
            out = _pick(out, pick)
        detail = s.detail or _step_digest(out)
        steps.append({"index": s.index, "op": s.op, "ok": s.ok,
                      "detail": detail, "output": out})
    refs = []
    for step in steps:
        output = step.get('output')
        if not isinstance(output, Mapping):
            continue
        ref = output.get('result_ref')
        if not isinstance(ref, Mapping):
            continue
        if ref.get('kind') == 'collection':
            refs.extend(item for item in ref.get('items') or []
                        if isinstance(item, Mapping))
        else:
            refs.append(ref)
    out = {"ok": res.stopped_at == -1 and all(
                not isinstance(value, Mapping) or value.get("ok", True) for value in res.outputs),
           "steps": steps,
           "commit_policy": "completed_steps_retained",
           "stopped_at": res.stopped_at}
    results = getattr(engine, 'results', None)
    if refs and results is not None:
        out['result_ref'] = {'namespace': results.namespace, 'kind': 'collection',
                             'items': refs}
    return out


#: op 别名（实测第二轮 4-2）：顶层工具名直接当 op 用，消"每次试一次"。
_OP_ALIAS = {"estimate_run": "estimate", "run_sim": "run"}


def _pick(out, paths):
    """把 output 投影成只含关注键的 dict（实测第二轮 4-4）。

    每个路径**整键优先**（JSON 键可以含点，如 `final_top_pop.60P_{3/2} m_J=-0.5`
    本身就是一个键），匹配不到再按点分层下钻。缺失键**如实列进 `_missing`**
    （绝不静默给 null——写错键名当场看得见）。
    """
    if not isinstance(out, Mapping):
        return out
    picked, missing = {}, []
    for path in paths:
        p = str(path)
        if p in out:
            picked[p] = out[p]
            continue
        node = out
        for part in p.split("."):
            if isinstance(node, Mapping) and part in node:
                node = node[part]
            else:
                missing.append(p)
                break
        else:
            picked[p] = node
    result = dict(picked)
    if missing:
        result["_missing"] = missing
    return result


def _step_digest(out) -> str:
    """成功步的短摘要：回执 dict 的首个标量键值（无则 ok）。"""
    if isinstance(out, Mapping):
        for k, v in out.items():
            if isinstance(v, (str, int, float, bool)) and k != "ok":
                return f"{k}={v}"
        return "ok" if out.get("ok") else ""
    return "ok" if out is not None else ""




def _run_sim(engine: ElEngine, gate: Gate, context=None, cancel_after_sec=None,
             spec=None, device="local", isolated=False):
    ctx = context or ExecutionContext()
    timer = None
    if cancel_after_sec:
        import threading
        timer = threading.Timer(float(cancel_after_sec), ctx.request_cancel)
        timer.start()
    try:
        result = engine.run(spec if spec is not None else gate.snapshot, context=ctx,
                            device=device, isolated=isolated)
    finally:
        if timer is not None:
            timer.cancel()
    return result


def _set_drive(engine: ElEngine, gate: Gate, channel: Channel, src, tgt, **kw):
    """set_drive：换算在引擎线程（cache 亲和），写回经 gate（门不旁路）。

    atom 决定写哪个键；append 读现有波再追加、replace 整组替换。换算失败
    （禁戒跃迁 / 身份键不在基组 / 强度时长没给全）抛 InvalidSpec，工具层
    如实回错（L4 可教学）。
    """
    atom = kw.pop("atom", "single")
    mode = kw.pop("mode", "append")
    reason = kw.pop("reason", "ai set_drive")   # 不进 drive_wave（它只吃物理参数）
    key = _WAVE_KEY.get(atom)
    if key is None:
        raise MechaError(f"atom={atom!r} 非法", kind="bad_drive",
                         hint="atom 取 single / A / B")
    wave = engine.drive_wave(gate.snapshot, src=src, tgt=tgt, **kw)
    cur = list(gate.snapshot.get(key) or [])
    waves = ([dict(w) for w in cur] if mode == "append" else []) + [wave]
    gate.set(channel, key, waves, reason=reason,
             call_id=CURRENT_CALL_ID.get())
    out = {"ok": True, "key": key, "wave": wave, "n_waves": len(waves)}
    # mode 与 atom 不一致 = 这条波**本次演化不会用到**（build_run 只读对应通道），
    # 静默写进去等于让 AI 以为设好了驱动。当场对账，不拦止。
    try:
        run_mode = int(gate.snapshot.get("dynamic.mode"))
    except (TypeError, ValueError):
        run_mode = None
    if run_mode == 1 and atom == "single":
        out["mode_note"] = ("dynamic.mode=1（两体）只读 waves_A / waves_B；"
                            "本波写进了 waves_single，本次演化不会用到它。"
                            "驱动 A/B 原子请带 atom=\"A\"/\"B\" 重设。")
    elif run_mode == 0 and atom in ("A", "B"):
        out["mode_note"] = ("dynamic.mode=0（单体）只读 waves_single；"
                            "本波写进了 waves_%s，本次演化不会用到它。" % atom)
    elif run_mode == 2:
        out["mode_note"] = ("dynamic.mode=2（多体）的驱动来自 calib 的 Ω/δ，"
                            "波形键不参与演化。")
    # 实测第二轮 4-3：t_max 不跟随脉冲时长是**实验设计陷阱**（终态布居读的是
    # "脉冲结束后又自由演化了一段"或"脉冲被掐断"）。回执如实对账：波结束时刻
    # =offset+平台长，与当前 t_max 不等就给一句提示（不拦止——自由演化/截断
    # 都可能是故意设计，提示让人/AI 自己确认）。
    env = wave.get("env")
    if isinstance(env, (list, tuple)) and len(env) >= 5:
        pulse_end = float(wave.get("offset_ns") or 0.0) + float(env[4])
        out["pulse_end_ns"] = round(pulse_end, 6)
        t_max = gate.snapshot.get("dynamic.t_max")
        try:
            tm = float(t_max)
        except (TypeError, ValueError):
            tm = None
        if tm is not None and abs(tm - pulse_end) > 1e-9:
            if tm > pulse_end:
                out["t_max_note"] = (
                    f"当前 dynamic.t_max={tm} ns 晚于本波结束 {out['pulse_end_ns']} ns"
                    "——run_sim 终态布居含脉冲后的自由演化；要读脉冲结束瞬间的"
                    "布居，把 t_max 调到≈波结束")
            else:
                out["t_max_note"] = (
                    f"当前 dynamic.t_max={tm} ns 早于本波结束 {out['pulse_end_ns']} ns"
                    "——演化窗口内脉冲被截断（只跑到平台中途）")
    return out


def _reset(gate: Gate, channel: Channel, reason: str):
    """reset_config：把当前快照里每个已写键写回 None（=清空回默认）。

    走与单键写同一条门（validate 放行 None 是既有语义），逐键留痕可追溯；
    回执列出清了哪些键——"台面收没收拾干净"一眼可核对。
    """
    keys = sorted(gate.snapshot)
    call_id = CURRENT_CALL_ID.get()
    for k in keys:
        gate.set(channel, k, None, reason=reason, call_id=call_id)
    return {"ok": True, "cleared": keys, "n": len(keys)}


def _read_waves(gate: Gate, atom: str = "single"):
    """read_waves：读某原子侧的驱动波摘要（不内联大数组）。

    纯读快照里的 wave_list，逐波回 name/频率/光强/偏振/包络形状/时长。要完整
    演化数据走 run_sim 回执，要原始波形对象是 GUI 的事——查询面只给可概览的摘要。
    """
    key = _WAVE_KEY.get(atom)
    if key is None:
        raise MechaError(f"atom={atom!r} 非法", kind="bad_drive",
                         hint="atom 取 single / A / B")
    out = []
    for w in (gate.snapshot.get(key) or []):
        env = w.get("env")
        shape = {"kind": env[0], "duration_ns": (env[4] if len(env) > 4 else None)} \
            if isinstance(env, (list, tuple)) and env else {"kind": w.get("type")}
        out.append({"name": w.get("name"),
                    "freq_mhz": w.get("freq_mhz"),
                    "intensity_mwcm2": w.get("intensity", w.get("intensity_mwcm2")),
                    "pol": w.get("pol"), "offset_ns": w.get("offset_ns"),
                    "envelope": shape})
    return {"ok": True, "atom": atom, "key": key, "waves": out}
