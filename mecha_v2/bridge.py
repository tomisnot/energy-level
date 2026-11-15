"""V2Bridge：GUI ↔ v2 Gate 的操作者适配器（EL 消费配置，Phase 5 第 2 步）。

让 EL 的 GUI（`_mecha_bind.Binder` + `app_entry`）经**同一道 v2 写入门**读写域
状态——与 AI（MCP Hub）共享**一个 Gate、一份 History、一份真值**。这是"人机同
一道门"（L1）在真项目里落地的那块砖。

接口对齐 v1 的 AppBridge（Binder 零改动即可复用）：
``read / write / subscribe / can_write / mode / switch_mode / save / load /
cache / session``。actor 字符串 → 通道的映射在**这里**（适配器层）做，库不认
'gui'/'mcp' 这些宿主词。

## Known Limitations and Deferred Work

- actor→通道映射表写死在此（gui/human→human 通道；ai/mcp/codeact/job→ai 通道）；
  新操作者类别出现时改这张表，不改库。
- ``session.set`` 兼容垫片只服务启动种子（面板初值回填，不经写权门）；正常写
  一律走 write→Gate。种子用 actor='session' 记史，归因上区别于 human/ai。
- save/load 的 JSON 格式是本适配器的读档格式（快照 dict），非 v1 的
  'mecha-session-v1'——不兼容读 v1 旧存档（迁移是另一件事，需 ADR）。
- 线程：Gate 写口用一把锁串行（GUI 主线程 + Hub 线程并发写）；读快照无锁
  （CPython dict 读原子性足够展示用）。
"""

from __future__ import annotations

import json
import threading
from copy import deepcopy
from mecha.execution import ExecutionBoundary
from mecha.operations import (capture_operation, restore_operation,
                             current_operation, operation)
from pathlib import Path

from mecha.authority import Authority, Mode, register_authority_read
from mecha.errors import GateDenied, MechaError, UnknownKey
from mecha.gate import Channel, Gate
from mecha.history import Event, History, fold
from mecha.monitor import Claim, Monitor
from mecha.providers.jobs import JobRegistry
from .run_monitor import RunMonitorStore


# actor 字符串 → 通道。宿主词表在这层，不在库。
_ACTOR_CHANNEL: dict[str, str] = {
    "gui": "human", "human": "human",
    "ai": "ai", "mcp": "ai", "codeact": "ai", "job": "ai",
}

_AI_LABELS = {"ai", "mcp", "codeact", "job"}


def el_summarizer(events: list[Event]) -> dict:
    """EL 领域的人话概括（Monitor 概括层，总纲 §5.2④）。

    派生、可被原始层证伪（硬纪律 5）：复述键值的条目一律用
    ``Claim(value, target=原始键)`` 显式指向原始键——人话键名也能对账
    （审查 P3-b 的机制）。只复述**史里出现过**的键（target 不存在 ⇒
    disputed，所以宁缺毋滥）。元信息（计数/最近一条）不是键值复述，
    不进对账面。
    """
    if not events:
        return {"状态": "尚无变更（出厂快照未动）"}
    snap = fold(events)
    n_ai = sum(1 for e in events if e.actor in _AI_LABELS)
    n_human = sum(1 for e in events if e.actor in {"gui", "human"})
    last = events[-1]
    out: dict = {
        "总变更": len(events),
        "人写": n_human,
        "AI 写": n_ai,
        "最近一条": f"#{last.seq} [{last.actor}] {last.target} ← "
                    f"{last.reason or '（无 reason）'}",
    }
    # 关键配置的人话复述（值与原始折叠比对；键不在史里就不复述）
    _HUMAN_KEYS = [
        ("磁场 (G)", "field.B_gauss"),
        ("场强 (V/cm)", "field.E_vpcm"),
        ("演化方法", "dynamic.method"),
        ("演化时长 (ns)", "dynamic.t_max"),
        ("采样点数", "dynamic.npts"),
    ]
    for label, target in _HUMAN_KEYS:
        if target in snap:
            out[label] = Claim(snap[target], target=target)
    return out


def _build_gui_tools(engine, gate, authority, ai, jobs, surface=None):
    """GUI 进程内工具面（复用 tools.build_tool_registry）。

    surface 传入装配点建好的那份（含角色表）——审查缺口 B：serve_mcp 若再
    计算协调器由 EL 自己持有，工具注册与角色登记落在 mecha 的同一能力面上，
    capability map 与运行时脱节。缺省自建仅供纯内存判据装配。
    """
    from .tools import build_tool_registry
    from mecha.surface import Surface
    return build_tool_registry(engine, gate, surface or Surface(),
                               authority, ai, jobs)


class _SessionShim:
    """兼容 v1 的 bridge.session.set（仅启动种子用）。"""

    def __init__(self, bridge: "V2Bridge") -> None:
        self._b = bridge

    def set(self, key, value, *, actor="session", reason=""):
        self._b._seed(key, value, actor=actor, reason=reason)


class V2Bridge:
    """GUI 适配器：把 AppBridge 接口翻译成 v2 Gate/History/Authority 操作。

    构造走 ``for_gui``（装配全栈 + cache/ops 接线）；直接构造仅供测试注入。
    """

    def __init__(self, gate: Gate, history: History, authority: Authority,
                 *, engine=None, cache=None, artifact_root: Path | None = None,
                 summarizer=el_summarizer,
                 monitor: Monitor | None = None,
                 jobs: JobRegistry | None = None,
                 surface=None) -> None:
        self._gate = gate
        self._history = history
        self._authority = authority
        self._engine = engine
        self.execution = ExecutionBoundary(gate)
        # 装配点建好的 Surface（带角色表）——serve_mcp 复用它，不再另建裸的
        # （审查缺口 B：运行时图必须 = 声明表）。测试注入缺省 None → 工具面自建。
        self._surface = surface
        self._lock = threading.Lock()
        self.cache = cache if cache is not None else (engine._cache if engine else None)
        self._artifact_root = (Path(artifact_root) if artifact_root is not None
                               else Path(".mecha-v2/artifacts"))
        self.session = _SessionShim(self)
        self.ops = ElOps(self) if engine is not None else None
        # Monitor（第一交付物的后端读面，总纲 §5.2④）：只读，无写回。
        # for_* 路径注入 assemble() 建好的那份（D-33：唯一具名装配点）；
        # 直接构造（测试注入）缺省自建。
        self.monitor = monitor or Monitor(history.events, summarizer)
        # 单一 Job 注册表（本进程唯一，消 D-21）：GUI 与 MCP 线程共用它。
        self.jobs = jobs or JobRegistry()
        self.run_monitor = getattr(engine,'run_monitor',None) or RunMonitorStore()
        if engine is not None and hasattr(engine,'_run_on_engine'):
            engine.execution = self.execution
            engine.run_monitor = self.run_monitor
            engine.artifact_writer = self.ops._land

    @classmethod
    def _assembled(cls, *, el_root: str | Path, data_root: str | Path,
                   data_dir_name: str, mode: Mode, engine, cache):
        """经 mecha.assembly.assemble() 具名装配点建栈（D-33）。

        真实部署路径与 ToyEngine 端到端判据走**同一个** assemble——装配漂移
        在真引擎上就会红，不再存在"判据用替身、真路径手搭"的双装配。
        """
        from mecha.assembly import assemble
        from .engine import make_validator
        sw = assemble(root=Path(data_root), data_dir_name=data_dir_name,
                      summarizer=el_summarizer,
                      validate=make_validator(engine), mode=mode,
                      project="energy-level")
        bridge = cls(sw.gate, sw.history, sw.authority, engine=engine, cache=cache,
                   artifact_root=sw.layout.data_dir / "artifacts",
                   monitor=sw.monitor, jobs=sw.jobs, surface=sw.surface)
        bridge.execution = sw.execution
        engine.execution = sw.execution
        bridge.bind_software(sw)
        return bridge

    def bind_software(self, software):
        self._software = software
        self.results = software.results
        self._engine.runs = software.runs
        from .results import bind_results
        bind_results(software, self)

    @classmethod
    def for_gui(cls, *, el_root: str | Path, data_root: str | Path,
                data_dir_name: str = ".mecha-v2", mode: Mode = Mode.HUMAN) -> "V2Bridge":
        """GUI 进程内装配：v2 引擎（cache 建在主线程，own_thread=False）+ Gate。

        调用方（app_entry）在主线程构造它 ⇒ cache 的 SQLite 亲和落在主线程，
        与 v1 的 AppBridge 同构（prepare 主线程、execute worker）。
        """
        from .engine import ElEngine
        engine = ElEngine(el_root, own_thread=False)
        return cls._assembled(el_root=el_root, data_root=data_root,
                              data_dir_name=data_dir_name, mode=mode,
                              engine=engine, cache=engine._cache)

    @classmethod
    def for_shared(cls, *, el_root: str | Path, data_root: str | Path,
                   data_dir_name: str = ".mecha-v2",
                   mode: Mode = Mode.HUMAN) -> "V2Bridge":
        """单进程"人机同一道门"装配：GUI 与（后台线程的）MCP 服务器共享一个 Gate。

        引擎用 own_thread=True（cache 建在专属池线程），GUI 拿到的 ``cache`` 是
        CacheProxy —— GUI 主线程的直接 ``cache.E_mhz(...)`` 与 MCP handler（anyio
        线程）的 protocol 调用都汇流到同一池线程，SQLite 连接永不被跨线程触碰
        （EL B-1①）。这是"同一道门"在真项目里的落地形态。
        """
        from .engine import ElEngine, CacheProxy
        engine = ElEngine(el_root, own_thread=True)
        return cls._assembled(el_root=el_root, data_root=data_root,
                              data_dir_name=data_dir_name, mode=mode,
                              engine=engine,
                              cache=CacheProxy(engine._cache, engine._on_engine))

    def serve_mcp(self, *, host: str = "127.0.0.1", port: int = 0,
                  port_file: str | Path | None = None, log=None):
        """在本进程后台线程起 MCP 服务器（AI 连它，写经**同一个** Gate）。

        返回 ``(McpHost, actual_port)``：投影与传输都归框架
        （``mecha.providers.mcp``，2026-09-25 第 3 段薄壳化）——本方法只做
        "取本进程的工具面 + EL 的默认值 + 交给框架起"。GUI 与服务器共享
        ``self._gate`` ⇒ 人机同门。

        与旧实现的差别（都是**收严**）：① 实际端口是**回读**的（旧代码自己挑空闲
        端口再 bind，有 TOCTOU 窗口）；② 等 uvicorn 真 listen 才返回（旧代码只等
        线程起来）；③ 端口文件由框架按"启动前清 / 收尾按内容清"的规则管理。

        ⛔ **不传 `toolhost`**：``assemble()`` 的 ``sw.toolhost`` 包的是**空注册表**
        （``sw.tools``；EL 的工具注册在 ``build_tool_registry`` 里，从不写进它）——
        2026-09-25 实测传它会"工具列得出来、调不动"（``unknown_tool`` + journal 不
        落盘），由 mecha 的 `phase5_hub_selfcheck` 抓到、`hub_mcp_e2e_selfcheck` 守住。
        框架缺省 ``LocalToolHost(<本方法刚建的真注册表>)`` 才是对的。
        """
        from .hub import McpHost
        ai = Channel("ai")
        tools = _build_gui_tools(self._engine, self._gate, self._authority,
                                 ai, self.jobs, surface=self._surface)
        #: ⭐ **只读自省**也要给 AI 面（§7.1.1 定案的三处之**第一处**：AI 被拒后能自查
        #: ——"先查后写，不盲撞"，GP 的原本用法）。⚠ 仍然**不许**把
        #: `set_write_authority`/`open_manual_surface` 给 AI：那是**改**写权（§7.1.1）。
        #: ⚠ 别以为"只读"就无害：它报的就是**闸门真会怎么判**（框架用 `gate(side)` 探侧）。
        from .control import HOW_TO_OPEN
        register_authority_read(tools, self._authority, how_to_open=HOW_TO_OPEN)
        mcp_host = McpHost(tools, host=host, port=port,
                           port_file=port_file, log=log)
        actual = mcp_host.start()
        return mcp_host, actual

    # ---- 写（经门）----

    def write(self, key, value, *, reason="", actor="gui", call_id=""):
        chan = self._channel_for(actor)
        with self._lock:
            result = self.execution.execute("el.write", lambda: self._gate.set(
                chan, key, value, reason=reason, call_id=call_id),
                channel=chan, reason=reason, call_id=call_id, source="el.gui")
            ev = result.value
            if result.error:
                raise result.error
        # v1 AppBridge.write 的回执形状（GUI 多数忽略，这里如实提供）
        return {"ok": True, "resolved": ev.after, "readback": self.read(key),
                "seq": ev.seq}

    def write_many(self, items, *, reason="", actor="gui", call_id=""):
        """原子批量写（GUI 运行前同步配置用）。任一键非法 ⇒ 一个都不写。"""
        chan = self._channel_for(actor)
        def apply():
            with self._history.transaction():
                return self._gate.set_batch(chan, dict(items), reason=reason, call_id=call_id)
        with self._lock:
            result = self.execution.execute("el.write_many", apply, channel=chan,
                                            reason=reason, call_id=call_id, source="el.gui")
            if result.error:
                raise result.error
            return result.value

    @property
    def authority(self):
        """**只读**取出写权对象（交给框架的 `register_authority_read` 用）。

        ⚠ 这是访问器、不是新机制：写权自省的**唯一实现**在框架
        （`mecha.authority.authority_view`，用 `gate(side)` 纯查询探侧）——
        控制面只做"注册"，不自己解释 mode 规则。
        """
        return self._authority

    @property
    def artifacts(self):
        return getattr(self._software, "artifacts", None) if hasattr(self, "_software") else None

    @property
    def runs(self):
        return getattr(self._software, "runs", None) if hasattr(self, "_software") else None

    def _seed(self, key, value, *, actor="session", reason=""):
        """启动种子：经 Gate.seed 落快照 + 记史，不走写权门（面板初值回填）。

        ⚠ 自 2026-09-26（框架 A2）起 `Gate.seed` **仍走值校验**（只是不过写权门）——
        非法初值会被拦。调用方**不许静默吞**：用 `record_audit` 留痕（见它的 docstring）。
        """
        with self._lock:
            return self._gate.seed(key, value, actor, reason=reason or "seed")

    def record_audit(self, key, value, *, actor="session", reason=""):
        """**只记史、不改快照**（`Gate.record`）——"拒绝也是一件事，必须留得下痕"。

        用途：把"某件事发生了"留在史里，例如**启动初值被校验器拒**。没有它，
        "种了但被拒"与"从没种过"在史里长得一模一样（2026-09-26 实测缺陷：
        `src/ui/_mecha_bind.py` 当年 `except Exception: pass` 把拒绝吞掉了）。
        ⚠ 键请用**审计键**（如 `seed.rejected`），不要冒充那个真键的写入。
        """
        with self._lock:
            return self._gate.record(key, "", value, actor, reason)

    @staticmethod
    def _channel_for(actor: str) -> Channel:
        label = str(actor).split(":")[0]
        side = _ACTOR_CHANNEL.get(label)
        if side is None:
            raise GateDenied(
                f"未知 actor {actor!r}", kind="unknown_actor",
                hint="actor 必须映射到 human/ai 通道",
                suggest=f"已知 actor：{sorted(_ACTOR_CHANNEL)}",
            )
        # 标签进史做归因（gui/mcp/…），side 定写权（human/ai）
        return Channel(label, side)

    # ---- 读 ----

    def read(self, key):
        return self._gate.snapshot.get(key)

    @property
    def history(self) -> History:
        """权威史只读访问口（监控面板原始层用；写不进——append 只在 Gate 内）。"""
        return self._history

    def close(self) -> None:
        """关停：释放数据目录的写租约（宿主退出/租约交接用）。幂等。"""
        endpoint = getattr(self, "_run_monitor_server", None)
        if endpoint is not None:
            try:
                endpoint.stop()
            except Exception:
                pass
        if hasattr(self, '_software'):
            self._software.close()
        else:
            self.jobs.close()
            self._history.close()

    @property
    def snapshot(self) -> dict:
        return self._gate.snapshot

    def can_write(self, actor: str) -> bool:
        side = _ACTOR_CHANNEL.get(str(actor).split(":")[0])
        if side is None:
            return False
        try:
            self._authority.gate(side)
            return True
        except GateDenied:
            return False

    @property
    def mode(self) -> str:
        return self._authority.mode.value

    def switch_mode(self, new_mode: str, *, actor="human"):
        # actor 标签 → side（复用写权映射表）；authority 只认 side（审查 2.4）。
        # 未知标签报错；细标签（gui/human）映到 human 侧 ⇒ 可切，ai/mcp 映到
        # ai 侧 ⇒ 被 authority 拒（AI 不能自解锁）。
        side = _ACTOR_CHANNEL.get(str(actor).split(":")[0])
        if side is None:
            raise GateDenied(
                f"未知 actor {actor!r}", kind="unknown_actor",
                hint="切模式者必须映射到已知通道",
                suggest=f"已知 actor：{sorted(_ACTOR_CHANNEL)}",
            )
        self._authority.switch_mode(Mode(new_mode), side)

    def watch_mode(self, callback):
        """订阅写权模式变更（真变化才回调，回调收 mode 字符串）。

        mode 不落 History ⇒ 史订阅收不到它；GUI 按钮/状态栏与人工控制网页
        要实时反映"此刻谁能写"就订这里。返回 disposer。
        """
        return self._authority.watch(lambda m: callback(m.value))

    # ---- 订阅（GUI 面板刷新）----

    def activity(self, since: int = 0) -> list[dict]:
        """v1 Session.activity 兼容口：seq >= since 的事件（v1 事件 dict 形状）。

        GUI 判据与面板用它对账"谁在什么时候写了什么"；数据源就是权威史，
        与 subscribe 的推送形状一致（同一适配，两种取法）。
        """
        return [{"kind": "set", "actor": e.actor, "target": e.target,
                 "value": e.after, "seq": e.seq, "call_id": e.call_id}
                for e in self._history.events()
                if e.seq >= since and not e.op.startswith("execution.")]

    def subscribe(self, callback):
        """把 v2 Event 适配成 v1 事件 dict（{kind,actor,target,value,seq,call_id}）。"""
        def _ev(e: Event) -> None:
            if e.op.startswith("execution."):
                return
            callback({"kind": "set", "actor": e.actor, "target": e.target,
                      "value": e.after, "seq": e.seq, "call_id": e.call_id})
        return self._history.subscribe(_ev)

    # ---- 存档（原子批量：真实调用方，兑现 set_batch 的存在理由）----

    def save(self, path, *, reason="GUI 保存状态"):
        Path(path).write_text(
            json.dumps(self._gate.snapshot, ensure_ascii=False, default=str),
            encoding="utf-8")
        return path

    def load(self, path, *, reason="GUI 恢复状态", actor="gui"):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise MechaError("存档格式非法（顶层须是对象）", kind="bad_archive",
                             hint="save 写出的是 {键:值} 快照")
        chan = self._channel_for(actor)
        self.write_many(data, reason=reason, actor=actor)
        return len(data)

    # ---- v1 AppBridge 兼容面（GUI 消费配置所需的其余口）----

    def effective(self) -> dict:
        """当前域快照（v1 同名口的语义：GUI 读配置现值都走这里）。"""
        return self._gate.snapshot

    def params(self, *, include_internal: bool = False, page_size: int = 60) -> dict:
        """参数表（v1 list_params 的形状：{params, count}）。

        tier='internal' 的引擎常量默认不露面（渐进披露，M2/D-B）；GUI 检视器
        用 include_internal=True + 大 page_size 拉全量。
        """
        schema = self._engine.schema()
        rows: list[dict] = []
        for fam in ("config", "solve"):
            for key, rec in dict(schema[fam]).items():     # type: ignore[arg-type]
                rows.append({**rec, "name": key, "family": fam})
        if include_internal:
            # engine 族用**裸名**（v1 registry 约定：family='engine' + name='R_CRIT'，
            # 不带 engine. 前缀）——GUI 的精度旋钮回显按裸名查记录，前缀名查不到。
            for key, rec in dict(schema["engine"]).items():  # type: ignore[arg-type]
                rows.append({**rec, "name": key, "family": "engine"})
        rows.sort(key=lambda r: r["name"])
        return {"params": rows[:page_size], "count": len(rows)}

    def describe(self, key: str) -> dict:
        """单键参数记录（v1 同名口；未入册抛 UnknownKey）。"""
        bare = key[len("engine."):] if key.startswith("engine.") else key
        schema = self._engine.schema()
        for fam in ("config", "solve"):
            rec = dict(schema[fam]).get(key)               # type: ignore[call-overload]
            if rec:
                return {**rec, "name": key, "family": fam}
        rec = dict(schema["engine"]).get(bare)             # type: ignore[call-overload]
        if rec:
            return {**rec, "name": f"engine.{bare}", "family": "engine"}
        raise UnknownKey.typo(
            key,
            list(dict(schema["config"])) + list(dict(schema["solve"]))
            + [f"engine.{k}" for k in dict(schema["engine"])],
            message=f"键 {key!r} 未入册",
            hint="参数表见 params()；拼错键名会被拒（fail loud）")


class ElOps:
    """v1 Ops 兼容的计算门面（GUI 运行路径：prepare/execute/load_artifact/root）。

    线程模型照 v1 的定论（B-1①）：**prepare 必须建 cache 的主线程**（ARC
    SQLite 认线程，GUI 主线程就是主线程）；**execute 可进 worker 线程**
    （evolve_run 纯数值不碰 cache）。artifact 落盘格式与 v1 同（GUI 的
    load_artifact 取 (run, arrays, manifest) 元组第 1 项）。
    """

    def __init__(self, bridge: "V2Bridge") -> None:
        self._b = bridge
        self.root = bridge._artifact_root

    def prepare(self, *, actor: str = "gui", reason: str = "",
                diag: bool = False, pump=None, vdd: bool = True) -> dict:
        """Validate/freeze input and create the card; the run owns its lifecycle."""
        channel = self._b._channel_for(actor)
        execution = self._b.execution
        execution.check("el.prepare", channel=channel)
        with operation("el.prepare", actor=actor, reason=reason, source="el.gui") as op:
            try:
                prepared = self._prepare(actor=actor, reason=reason,
                                         diag=diag, pump=pump, vdd=vdd)
            except BaseException as exc:
                try:
                    execution.record("prepare_failed", "el.prepare", channel=channel,
                                     facts={"error": str(exc)})
                except Exception:
                    pass
                raise
            try:
                results = getattr(self._b, "results", None)
                rid = prepared.get("monitor_id")
                card = (results.reference("el_card", rid)
                        if results is not None and rid else None)
                execution.record("prepared", "el.prepare", channel=channel,
                                 facts={"monitor_id": rid,
                                        "operation_id": op.id,
                                        "result_ref": card})
            except Exception as exc:
                prepared["record_error"] = str(exc)
            return prepared

    def _prepare(self, *, actor, reason, diag, pump, vdd):
        p = self._b._engine._protocol
        snap = deepcopy(self._b.effective())
        op = current_operation()
        runs = self._b.runs
        run_id = (runs.begin(operation_id=op.id, capability="el.prepare")
                  if runs is not None else "")
        monitor_id = self._b.run_monitor.begin(config=snap,actor=actor,reason=reason,
                                               operation_id=op.id, call_id=op.call_id,
                                               source=op.source, run_id=run_id)
        try:
            run = p.build_run(self._b.cache,snap,pump=pump,vdd=vdd,diag=diag)
            problems = p.check_run(run)
            self._b.run_monitor.update_run(monitor_id,run,snap)
            if runs is not None and run_id:
                runs.update(run_id, view_ref={"kind": "el_card", "id": monitor_id},
                            status="running", stage="prepared")
            return dict(run=run,problems=problems,actor=actor,reason=reason,monitor_id=monitor_id,
                        run_id=run_id, operation_id=op.id, _operation=capture_operation())
        except Exception as exc:
            self._b.run_monitor.finish(monitor_id,error=exc)
            if runs is not None and run_id:
                runs.finish(run_id, "failed", error=str(exc))
            raise

    def execute(self,prepared:dict,*,actor:str='gui',reason:str='',
                progress_arr=None,land_artifact:bool=True)->dict:
        channel = self._b._channel_for(actor)
        execution = self._b.execution
        captured = prepared.get("_operation")
        with restore_operation(captured):
            try:
                execution.check("el.execute", channel=channel)
            except BaseException as exc:
                self._abort_prepared(prepared, exc)
                raise
            with execution.scope("el.execute", channel=channel, source="el.gui",
                                 reason=reason,
                                 operation_id=(captured.id if captured is not None
                                               else prepared.get("operation_id") or "")) as result:
                try:
                    value = self._execute(prepared, actor=actor, reason=reason,
                                          progress_arr=progress_arr,
                                          land_artifact=land_artifact)
                    result.value = value
                    result.outcome = ("returned" if value.get("ok")
                                      else "business_failed")
                    result.result_ref = self._result_ref(prepared, value)
                except BaseException:
                    result.outcome = "effect_unknown"
                    raise
            out = dict(result.value)
            out["operation_id"] = result.operation_id
            if result.error is not None:
                out.update(ok=False, record_error=result.error.to_failure(),
                           execution_outcome=result.outcome)
            return out

    def _abort_prepared(self, prepared, exc):
        """A denied execute must not leave the prepared card looking live."""
        rid = prepared.get("monitor_id")
        store = self._b.run_monitor
        if rid and store.is_running(rid):
            try:
                store.finish(rid, error=exc)
            except Exception:
                pass
        runs = self._b.runs
        run_id = prepared.get("run_id")
        if runs is not None and run_id:
            try:
                runs.finish(run_id, "cancelled", error=str(exc))
            except Exception:
                pass

    def _result_ref(self, prepared, value):
        results = getattr(self._b, "results", None)
        if results is None:
            return None
        rid = value.get("monitor_id") or prepared.get("monitor_id")
        card = results.reference("el_card", rid) if rid else None
        refs = [card] if card is not None else []
        aid = value.get("artifact_id")
        if aid:
            refs.append(results.reference("el_artifact", aid, input_ref=card))
        if not refs:
            return None
        return {"namespace": results.namespace, "kind": "collection",
                "items": refs}

    def _execute(self, prepared, *, actor, reason, progress_arr, land_artifact):
        p = self._b._engine._protocol
        run = prepared['run']
        store = self._b.run_monitor
        rid = prepared.get('monitor_id')
        if not store.is_running(rid):
            op = current_operation()
            rid = store.begin(run,actor=actor,reason=reason,
                              operation_id=op.id if op else "",
                              call_id=op.call_id if op else "", source=op.source if op else "")
        store.attach_progress(rid,progress_arr)
        runs = self._b.runs
        run_id = prepared.get('run_id')
        progress_stop = threading.Event()
        progress_thread = None
        if runs is not None and run_id:
            def _watch_run_progress():
                from src.core.progress import label_of, overall
                while not progress_stop.wait(0.5):
                    try:
                        runs.progress(run_id, fraction=overall(progress_arr, 1),
                                      stage=label_of(progress_arr, 1))
                    except Exception:
                        pass
            progress_thread = threading.Thread(target=_watch_run_progress,
                                               name="el-gui-progress", daemon=True)
            progress_thread.start()
        res = summary = None
        try:
            res = p.evolve_run(run,progress_arr=progress_arr,cache=self._b.cache)
            summary = dict(p.result_summary(run,res))
            problems = list(prepared.get('problems') or [])
            summary['problems'] = problems
            results = getattr(self._b, 'results', None)
            card = results.reference('el_card', rid) if results is not None else None
            aid = (self._land(run,res,input_ref=card)
                   if land_artifact and res is not None else '')
            if aid:
                summary['artifact_id'] = aid
            if results is not None:
                summary['result_ref'] = self._result_ref(
                    prepared, {'monitor_id': rid, 'artifact_id': aid})
            store.finish(rid,summary=summary,raw=res)
            if runs is not None and run_id:
                refs = list((summary.get('result_ref') or {}).get('items') or [])
                runs.finish(run_id, "succeeded" if summary.get('ok') else "failed",
                            error="" if summary.get('ok') else str(summary.get('hint') or ""),
                            result_refs=refs)
            return dict(summary=summary,problems=problems,artifact_id=aid,
                        monitor_id=rid,ok=bool(summary.get('ok')))
        except Exception as exc:
            store.finish(rid,summary=summary,raw=res,error=exc)
            runs = self._b.runs
            run_id = prepared.get('run_id')
            if runs is not None and run_id:
                runs.finish(run_id, "failed", error=str(exc))
            raise
        finally:
            progress_stop.set()
            if progress_thread is not None:
                progress_thread.join(timeout=0.6)

    def _land(self, run: dict, res: dict, *, input_ref=None) -> str:
        import pickle
        import uuid
        import os
        self.root.mkdir(parents=True, exist_ok=True)
        aid = uuid.uuid4().hex[:12]
        # Preserve the engine result contract, including basis identities,
        # uncertainty and data descriptors. Large native states are opt-in at
        # the solver; a second field whitelist here only loses research data.
        arrays = dict(res)
        data = pickle.dumps((run.get("labels"), arrays), protocol=4)
        temporary = self.root / f"{aid}.pkl.tmp"
        with temporary.open("wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        target = self.root / f"{aid}.pkl"
        temporary.replace(target)
        op = current_operation()
        bridge = getattr(self, '_b', None)
        artifacts = getattr(bridge, 'artifacts', None)
        if artifacts is not None:
            artifacts.adopt(
                target, locator=aid, kind="el_result",
                name=str(run.get("method") or ""), input_ref=input_ref,
                operation_id=op.id if op else "")
        else:
            import hashlib
            from dataclasses import asdict
            from mecha.persistence import atomic_json
            atomic_json(self.root / f"{aid}.json", {
                "id": aid, "size": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "operation": asdict(op) if op else None,
                "input_ref": input_ref,
            })
        return aid

    def load_artifact(self, aid: str):
        import pickle
        import re
        if not isinstance(aid, str) or not re.fullmatch('[a-f0-9]{12}', aid):
            raise MechaError('非法结果身份', kind='bad_artifact_id')
        path = self.root / f"{aid}.pkl"
        if not path.exists():
            return None
        with path.open("rb") as f:
            return pickle.load(f)
