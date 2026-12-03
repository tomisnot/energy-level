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
RUN_INPUTS = {
    "system": {"type": "object", "description": "物理输入（沿用登记册键），省略取当前配置"},
    "solve": {"type": "object", "description": "求解设置，如 dynamic.method、groups.list、"
              "solve.PER_FREQ_M 和 dynamic.external 网格参数"},
}

#: set_drive 的 atom 参数 → 写回的配置键（②b，ADR 2026-09-23-EL驱动手感）。
_WAVE_KEY = {"single": "dynamic.waves_single",
             "A": "dynamic.waves_A", "B": "dynamic.waves_B"}


def build_tool_registry(engine: ElEngine, gate: Gate, surface: Surface,
                        authority: Authority, channel: Channel,
                        jobs: JobRegistry, *, registry=None) -> ToolRegistry:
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

    reg = ToolRegistry() if registry is None else registry
    schema = engine.schema()
    settable = set(schema["settable_keys"])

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
        if build is None and file is None and atoms is None and arc is None:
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

    def snapshot(system=None, solve=None, *, base=None, patch=None):
        for part in (system, solve, patch):
            if part is not None and not isinstance(part, Mapping):
                raise MechaError("system、solve 和 spec_patch 须为对象", kind="bad_run_input")
            for key, value in (part or {}).items():
                gate.validate_only(key, value)
        config = dict(system if system is not None else (gate.snapshot if base is None else base))
        if patch:
            external = patch.get('dynamic.external')
            patch = dict(patch)
            if external is not None:
                patch['dynamic.external'] = {**(config.get('dynamic.external') or {}), **external}
            for key in ('manybody.build', 'manybody.twist', 'manybody.cylinder', 'manybody.delta_mhz'):
                old, new = config.get(key), patch.get(key)
                if isinstance(old, dict) and isinstance(new, dict):
                    if key != 'manybody.build' or new.get('source', old.get('source')) == old.get('source'):
                        patch[key] = merge_objects(old, new)
            if 'manybody.calib' not in patch and (patch.get('manybody.build') is not None or (
                    patch.get('manybody.cylinder') is not None and
                    (config.get('manybody.build') or {}).get('source') == 'lattice')):
                # A patched geometry selects a new model. A supplied numerical
                # calib takes precedence when the caller gives both together.
                config.pop('manybody.calib', None)
            config.update(patch)
        try:
            return deepcopy(engine._protocol.run_params(config, solve))
        except (TypeError, ValueError) as exc:
            raise MechaError(str(exc), kind="bad_run_input") from exc

    def invoke(name, kwargs, *, context=None, mode="inline", input_ref=None):
        out = commands.invoke(name, kwargs, context=context or ExecutionContext(),
                              gate=gate, channel=channel, execution=mode, input_ref=input_ref)
        if out.get("is_error"):
            error = out.get("error") or {}
            info = error.get("info") or {}
            raise MechaError(error.get("message", f"{name} failed"),
                             kind=info.get("kind", "tool_error"),
                             hint=info.get("hint", ""), suggest=info.get("suggest", ""))
        value = dict(out.get("value") or {})
        if out.get("operation_id"):
            value.setdefault("operation_id", out["operation_id"])
        return value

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
            return invoke(name, kwargs, mode=execution,
                          input_ref=_input_ref() if side_effect else None)

        reg.register(project(spec, execute=tool_execute, overrides=overrides))

    def _call(fn):
        def handler(*, context, **kwargs):
            return fn(**kwargs)
        return handler

    def invoke_run(config, *, mode="inline", device="local", context=None,
                   cancel_after_sec=None, group=None):
        args = dict(device=device, cancel_after_sec=cancel_after_sec,
                    _submission=dict(snapshot=config, isolated=mode == "job", group=group))
        result = invoke("run", args, mode=mode, context=context, input_ref=_input_ref(config))
        result.setdefault("device", device)
        return result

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
                                      "description": "可选：超过此秒数自动请求取消"},
                 **RUN_INPUTS},
                        "required": []},
            output_schema={"type": "object", "required": ["ok"]},
             side_effect=True, execution="inline", recording="minimal",
             run_record=True, cancel_supported=True)
        # mecha captures the command arguments in each job's closure. Keep the
        # frozen snapshot there, while projecting only public inputs to AI.
        internal = replace(spec, parameters={
            **spec.parameters, "properties": {
                **{key: prop for key, prop in spec.parameters["properties"].items()
                   if key not in RUN_INPUTS}, "_submission": {"type": "object"},
            },
        })

        def run(*, context, cancel_after_sec=None, device="local", _submission=None):
            submission = _submission or {}
            return _run_sim(engine, gate, context, cancel_after_sec,
                            spec=submission.get("snapshot"), device=device,
                            isolated=submission.get("isolated", False), group=submission.get("group"))

        commands.register(internal, run)

        def make_execute(mode):
            def tool_execute(system=None, solve=None, **kwargs):
                return invoke_run(snapshot(system, solve), mode=mode, **kwargs)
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

    from .groups import PLANS, ScanGroups, grid_points, merge_objects

    el = getattr(engine, 'el_results', None)
    if el is not None:
        engine.groups = ScanGroups(el.cards.root.parent / 'groups', jobs, commands,
                                   lambda config, **opts: invoke_run(config, mode="job", **opts))

    def scans():
        if el is None:
            raise MechaError("结果层未就绪", kind="no_results")
        return engine.groups

    def submit_group(points=None, axes=None, system=None, solve=None, **options):
        if (points is None) == (axes is None):
            raise MechaError('请提供 points 或 axes 其中一种', kind='bad_group')
        if axes is not None:
            points = grid_points(axes)
        if not isinstance(points, list) or not points or not all(isinstance(point, Mapping) for point in points):
            raise MechaError("points 须为非空对象列表", kind="bad_group")
        base = snapshot(system, solve)
        configs = [snapshot(base=base, patch=point.get("spec_patch", point.get("spec")),
                            solve=point.get("solve")) for point in points]
        if options.get('metric') is None and options.get('plan') is None and not options.get('group_id'):
            if all(config.get('manybody.want') == 'gs' and config.get('dynamic.mode') == 2 for config in configs):
                path = 'E_per_site' if all(config.get('manybody.eq_backend') == 'idmrg' for config in configs) else 'E0'
                options['metric'] = {'path': path, 'unit': 'MHz'}
        return scans().submit(points, configs, **options)

    _add("submit_group",
         "后台顺序运行扫描点，先返回组 ID。支持 points 或 axes 笛卡尔网格。组结束后可用同一 group_id 追加。",
         {**RUN_INPUTS, "name": {"type": "string"}, "axis": {"type": "object"},
          "points": {"type": "array", "items": {"type": "object"},
                     "description": "每点 {label,x,spec_patch?,solve?}，可覆盖 manybody.build/twist/delta_mhz"},
          "axes": {"type": "array", "items": {"type": "object"},
                   "description": "扫描轴 {key,values,path?,name?}，path 是对象键内的字段名列表"},
          "metric": {"type": "object", "description": "观测量 {path, key?, label?, unit?}"},
          "plan": {"type": "string", "enum": sorted(PLANS)},
          "group_id": {"type": "string", "description": "追加到已结束的组"},
          "note": {"type": "string"}, "device": {"type": "string", "default": "local"},
          "max_wall_s": {"type": "number", "description": "到点请求取消整组，单位秒"}},
         [], ["ok", "accepted", "group_id"], _call(submit_group), side_effect=True)

    _add("build_calib",
         "把文件、晶格或 ARC 原子表装配成 JSON calib。配置保存 manybody.calib 和本次 manybody.build。"
         "build={source:\"file\", file:\"x.json\"} 读取 calib 目录下的 JSON，也可用 "
         "build={source:\"arc\", atoms:[…g/r 原子…], arc:{B_gauss,n_window,r_cut_um,"
         "second_order,guard_mhz,periods_um,terms}}。arc.terms 省略时使用 I1/I2/I3，"
         "例如 [\"I1\",\"I2\"] 选择 V 和 J。source=lattice 可给棋盘晶格、sublattices 和 torus。"
         "省略入参时重跑配置中的 manybody.build，返回模型摘要与回执。",
         {"build": {"description": "装配入参与配置 manybody.build 相同"},
          "file": {"type": "string", "description": "calib JSON 文件名（相对 calib 目录）"},
          "atoms": {"description": "ARC 路的原子表：[{g,r,pos,…}]"},
          "arc": {"description": "ARC 参数 {B_gauss,n_window,r_cut_um,second_order,guard_mhz,periods_um,terms}"},
          "reason": {"type": "string", "default": "ai build_calib",
                     "description": "一句话说明这次转换的目的（进留痕）"}},
         [], ["ok", "calib_summary"], _call(_build_calib), side_effect=True)

    _add("set_config",
         "设置一个配置键的值。键必须是可写配置键（见 query_params 的清单）。"
         "改引擎内部常量会被拒。设置后立即可被 estimate_run/preview_run/run_sim 读到。"
         "reason 用一句中文写清这次改动的目的（会进操作留痕、供人监控）。",
         {"key": {"type": "string", "description": "可写配置键，如 dynamic.time_ns"},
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
                          if kk in ("type", "unit", "lo", "hi", "exclusive_lo",
                                    "enum", "desc", "default")}
                      for k, v in {**schema["config"], **schema["solve"]}.items() if k in settable},
         }), side_effect=False)

    _add("estimate_run",
         "预估当前配置的规模和耗时。多体使用有效基维度，首次 ARC 标定前报告已知原子数和待标定状态。",
         RUN_INPUTS, [], ["ok", "est_sec"],
         _call(lambda system=None, solve=None: {"ok": True, **engine.estimate(snapshot(system, solve))}),
         side_effect=False)

    _add("preview_run",
         "预览跃迁或多体模型、有效基维度与驱动。多体可从 manybody.build 解析文件或首次标定 ARC。",
         RUN_INPUTS, [], ["ok", "basis_enough"],
         _call(lambda system=None, solve=None: {"ok": True, **engine.preview(snapshot(system, solve))}),
         side_effect=False)

    _add("query_levels",
         "列出单体或两体基组的量子态，也可查看多体原子或 iDMRG 单胞的站点身份。",
         RUN_INPUTS, [], ["ok"],
         _call(lambda system=None, solve=None: {"ok": True, **engine.list_levels(snapshot(system, solve))}),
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
                out = _run_status_view(value)
                if el is not None and value['status'] == 'succeeded':
                    try:
                        out['result'] = el.cards.meta(job_id).get('result')
                    except FileNotFoundError:
                        out['result'] = None
                return out
            if time.monotonic() >= deadline:
                return _run_status_view(value)
            time.sleep(0.1)

    _add("read_job",
         "按 run_id 查后台运行，完成时 result 给出摘要和数值结果。不给 ID 则列最近运行。"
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
         "偏振与光束几何按演化的场算符换算；默认追加，mode='replace' 整组替换。",
         {"src": {"description": "源态身份键"}, "tgt": {"description": "目标态身份键"},
          "rabi_mhz": {"description": "拉比频率 MHz"}, "intensity_mwcm2": {"description": "光强 mW/cm²"},
          "pol": {"type": "string", "default": "π", "enum": ["π", "σ+", "σ-", "椭圆偏"]},
          "elliptical": {"type": "object", "description": "椭圆偏振参数，角度单位为度"},
          "space": {"type": "object", "description": "光束类型、方向、束腰、原点及相位"},
          "pulse": {"type": "string", "default": "", "description": "pi / pi2；省略用 duration_ns"},
          "duration_ns": {"description": "脉冲时长 ns"},
          "edge_ns": {"type": "number", "description": "方脉冲上升与下降沿的时长 ns"},
          "offset_ns": {"type": "number", "default": 0.0, "description": "脉冲起始时刻 ns"},
          "detuning_mhz": {"default": 0.0, "description": "失谐 MHz"},
          "mode": {"type": "string", "default": "append", "description": "append / replace"},
          "atom": {"type": "string", "default": "single", "description": "single / A / B"},
          "name": {"type": "string", "default": "drive", "description": "波形名"},
          "reason": {"type": "string", "default": "ai set_drive", "description": "目的说明"}},
         ["src", "tgt"], ["ok", "key", "wave"],
         _call(lambda src, tgt, **kw: _set_drive(engine, gate, channel, src, tgt, **kw)),
         side_effect=True)

    _add("read_waves",
         "看当前挂了哪些驱动波（名字/频率/光强/偏振/包络/时长/起始时刻）。"
         "两体演化 atom 取 A / B；单体默认 single。",
         {**RUN_INPUTS, "atom": {"type": "string", "default": "single", "enum": ["single", "A", "B"]}},
         [], ["ok", "atom", "waves"],
         _call(lambda atom="single", system=None, solve=None: _read_waves(snapshot(system, solve), atom)),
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
         "run/estimate 可以指定 system、solve 或 spec_patch；pick 只回关注量；失败即停。",
         {**RUN_INPUTS, "actions": {"type": "array", "items": {"type": "object"},
                                    "description": "动作列表"},
          "spec": {"type": "object", "description": "run/estimate 的整表配置"},
          "spec_patch": {"type": "object", "description": "在现有配置上覆写"},
          "pick": {"type": "array", "description": "只回这些键路径"}},
         ["actions"], ["ok", "steps", "stopped_at"],
         lambda *, context, actions, spec=None, spec_patch=None, pick=None, system=None, solve=None:
         _run_actions(engine, surface, gate, channel, actions, snapshot, invoke_run, context=context,
                      spec=spec, spec_patch=spec_patch, pick=pick, system=system, solve=solve),
         side_effect=True)

    # ---- 只读探针 / 组 / 存档 / 写权（与运行能力同层，都是薄包装） ----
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
            info = json.loads(proc.stdout.decode("utf-8", "replace").strip()
                              .splitlines()[-1])
        except Exception as exc:
            return {"ok": False, "device": str(device), "reachable": True,
                    "error": "探针输出无法解析: " + str(exc)[:120]}
        from remote_compute.wire import code_version, sync_gaps
        info.update(ok=True, device=str(device), reachable=True,
                    local_version=code_version()[:12], sync_gaps=len(sync_gaps()))
        return info

    _add("remote_probe",
         "远程环境探针：可达性、python/torch/cupy 版本、GPU 型号与显存、"
         "已部署的 EL 源码版本。device=local 也适用。",
         {"device": {"type": "string", "default": "local",
                     "description": "local 或 devices.json 里登记的名字"}},
         [], ["ok", "device", "reachable"], _call(_remote_probe), side_effect=False)

    def read_group(group_id=None):
        manager = scans()
        return ({"ok": True, "group_id": group_id, **manager.status(group_id)}
                if group_id else {"ok": True, "group_id": None, "state": "list",
                                  "groups": manager.list()})

    _add("read_group",
         "查扫描清单与进度。省略 group_id 时列出最近的组。",
         {"group_id": {"type": "string"}},
         [], ["ok", "group_id", "state"], _call(read_group), side_effect=False)
    _add("cancel_group",
         "请求停止扫描队列并取消当前点，用 read_group 查询终态。",
         {"group_id": {"type": "string"}},
         ["group_id"], ["ok", "group_id", "cancel_requested"],
         _call(lambda group_id: scans().cancel(group_id)), side_effect=True)

    def _read_spec(run_id, split=False, expanded=False):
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
        out = {"ok": True, "run_id": rid,
                "spec": engine._protocol.split_run_params(spec) if split else spec,
                "sha256": meta.get("spec_sha256"), "bytes": meta.get("spec_bytes")}
        if expanded:
            try:
                out['calibration'] = el.cards.read_calibration(rid)
            except FileNotFoundError as exc:
                raise MechaError('该卡片没有已展开的多体模型', kind='calibration_unavailable') from exc
        return out

    _add("read_spec",
         "读回完整输入。split=true 返回可提交的 {system,solve}。expanded=true 同时返回实际装配的 calib 和可用的 iDMRG cell/terms。",
         {"run_id": {"type": "string", "description": "run_id（卡片 id）"},
          "split": {"type": "boolean", "default": False},
          "expanded": {"type": "boolean", "default": False}},
         ["run_id"], ["ok", "run_id", "spec"], _call(_read_spec), side_effect=False)

    def _fit_entropy(run_ids, require_converged=True):
        from src.core.manybody.infinite_workflows import extrapolate_entropy
        if el is None:
            raise MechaError('结果层未就绪', kind='no_results')
        sweeps, runs = {}, {}
        for run_id in run_ids:
            try:
                card = el.cards.meta(run_id)
            except (FileNotFoundError, ValueError) as exc:
                raise MechaError('没有对应运行卡片：' + run_id, kind='spec_unavailable') from exc
            result = card.get('result') or {}
            ly = (result.get('cylinder_receipt') or {}).get('L_y')
            if ly is None or ly in sweeps or not result.get('chi_sweep'):
                raise MechaError('每个 run_id 需有 iDMRG 圆柱 χ 序列，且 L_y 各不相同', kind='bad_entropy_input')
            sweeps[ly], runs[ly] = result['chi_sweep'], run_id
        try:
            fit = extrapolate_entropy(sweeps, require_converged=require_converged)
        except ValueError as exc:
            raise MechaError(str(exc), kind='bad_entropy_input') from exc
        for cylinder in fit['cylinders']:
            cylinder['run_id'] = runs[cylinder['L_y']]
        return {'ok': True, **fit}

    _add('fit_entropy', '用圆柱 iDMRG 的 χ 序列先外推 S(χ)，再按 L_y 拟合 γ。',
         {'run_ids': {'type': 'array', 'items': {'type': 'string'}},
          'require_converged': {'type': 'boolean', 'default': True}},
         ['run_ids'], ['ok', 'gamma', 'gamma_over_ln2'], _call(_fit_entropy), side_effect=False)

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
                 channel: Channel, actions, snapshot, invoke_run, *,
                 context, spec=None, spec_patch=None, pick=None, system=None, solve=None):
    """Execute the allowed actions using the same input and run command as MCP."""
    if not isinstance(actions, (list, tuple)):
        raise MechaError("actions 必须是列表", kind="bad_action",
                         hint='形如 [{"op": "estimate"}, {"op": "run"}]')
    if pick is not None and not isinstance(pick, (list, tuple)):
        raise MechaError("pick 必须是键路径列表", kind="bad_action",
                         hint='如 ["final_top_pop", "method"]；一层键用点分层')
    user_system = system if system is not None else spec
    base = snapshot(user_system, solve)
    common_solve = engine._protocol.split_run_params(base)["solve"]
    acts = []
    for a in actions:
        if not isinstance(a, Mapping) or "op" not in a:
            raise MechaError(f"动作项 {a!r} 缺 op", kind="bad_action",
                             hint='每项须是 {"op": 名称, "args": 对象}')
        op = str(a["op"])
        if op in _OP_ALIAS:
            op = _OP_ALIAS[op]
        args = dict(a.get("args") or {})
        if op in ("run", "estimate", "preview_run", "query_levels", "read_waves"):
            step_spec = args.pop("spec", None)
            step_system = args.pop("system", None)
            step_base = base if step_spec is None else snapshot(step_spec)
            if step_system is not None:
                step_base = snapshot(step_system, common_solve)
            patch = args.pop("spec_patch", spec_patch if step_spec is None else None)
            key = "spec" if op in ("run", "estimate") else "system"
            args[key] = snapshot(base=step_base, solve=args.pop("solve", None), patch=patch)
        acts.append(Action(op=op, args=args))
    actor = channel.actor                      # 恒为 'ai'（通道钉死，改不了）
    audit = gate.history
    def _dispatch(op, args, ctx):
        if op == "run":
            with operation("el.scan.run", child=True, actor=actor,
                           call_id=CURRENT_CALL_ID.get(), source="el.run_actions"):
                return invoke_run(args["spec"], context=ctx, device=args.get("device", "local"),
                                  cancel_after_sec=args.get("cancel_after_sec"))
        if op == "estimate":
            return engine.estimate(dict(args.get("spec", {})))
        if op == "summary":
            return engine.summary()
        if op == "schema":
            return engine.schema()
        raise UnknownOp(op, kind="unknown_action")

    codeact = CodeAct(surface, audit, lambda: actor, dispatcher=_dispatch)
    res = codeact.run(acts, context=context, call_id=CURRENT_CALL_ID.get())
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
    for output in res.outputs:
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
    if refs:
        out['result_ref'] = {'namespace': refs[0]['namespace'], 'kind': 'collection', 'items': refs}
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
             spec=None, device="local", isolated=False, group=None):
    ctx = context or ExecutionContext()
    timer = None
    if cancel_after_sec:
        import threading
        timer = threading.Timer(float(cancel_after_sec), ctx.request_cancel)
        timer.start()
    try:
        result = engine.run(spec if spec is not None else gate.snapshot, context=ctx,
                            device=device, isolated=isolated, group=group)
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
    if mode not in ("append", "replace"):
        raise MechaError("mode 须为 append 或 replace", kind="bad_drive")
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
        pulse_end = float(wave.get("offset_ns") or 0.0) + float(env[4]) + float(env[2])
        out["pulse_end_ns"] = round(pulse_end, 6)
        axis = gate.snapshot.get("dynamic.time_ns")
        tm = None if axis is None else engine._protocol.parse_time_axis(axis)[0]
        if tm is not None and abs(tm - pulse_end) > 1e-9:
            if tm > pulse_end:
                out["t_max_note"] = (
                    f"当前演化结束时刻 {tm} ns 晚于本波结束 {out['pulse_end_ns']} ns"
                    "——run_sim 终态布居含脉冲后的自由演化；要读脉冲结束瞬间的"
                    "布居，把时间轴的结束时刻调到波结束")
            else:
                out["t_max_note"] = (
                    f"当前演化结束时刻 {tm} ns 早于本波结束 {out['pulse_end_ns']} ns"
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


def _read_waves(config, atom: str = "single"):
    """read_waves：读某原子侧的驱动波摘要（不内联大数组）。

    纯读快照里的 wave_list，逐波回 name/频率/光强/偏振/包络形状/时长。要完整
    演化数据走 run_sim 回执，要原始波形对象是 GUI 的事——查询面只给可概览的摘要。
    """
    key = _WAVE_KEY.get(atom)
    if key is None:
        raise MechaError(f"atom={atom!r} 非法", kind="bad_drive",
                         hint="atom 取 single / A / B")
    out = []
    for w in (config.get(key) or []):
        env = w.get("env")
        shape = {"kind": env[0], "duration_ns": (env[4] if len(env) > 4 else None)} \
            if isinstance(env, (list, tuple)) and env else {"kind": w.get("type")}
        out.append({"name": w.get("name"),
                    "freq_mhz": w.get("freq_mhz"),
                    "intensity_mwcm2": w.get("intensity_mwcm2"),
                    "pol": w.get("pol"), "offset_ns": w.get("offset_ns"),
                    "elliptical": w.get("elliptical"), "space": w.get("space"),
                    "envelope": shape})
    return {"ok": True, "atom": atom, "key": key, "waves": out}
