"""EL 项目自己的计算协调器：把 src.core.protocol 包装成 EL 的计算能力。

领域现实与框架契约的两处适配（ADR phase5-el-provider 已登记）：
- estimate 单体无 est_sec ⇒ 补保守粗估（锚点：6 态/50 点/5ns ≈ 2.4 s 实测）。
- result_summary 无 method 键 ⇒ 从 run['method'] 补进回执。

**线程亲和**（EL 的 ARC cache 是 SQLite，认建它的线程）：所有 protocol 调用
都汇流到建 cache 的专属引擎线程（单线程 executor）。调用方线程（GUI worker /
MCP anyio worker / 主线程）随便换，cache 永不跨线程。

## Known Limitations and Deferred Work

- 取消是尽力而为：监视线程把 EL progress_arr 的取消槽置 1；引擎不响应时跑完
  为止（同进程无法强杀）。
- run_sim 同步执行；submit_job 为每份后台任务启动独立计算进程。
- validate 只到"类型/枚举/值域/wave_list 结构"层；物理合理性（基组够不够）
  由 preview/check_run 表达，不重复造第二份判据。
- check_run 的非致命问题（如空演化）作为 warnings 如实带出而非硬拦——与 EL
  自身语义一致（GUI 也照跑）；硬拦会造出生产路径不存在的输入（假绿判据）。
- 共享 ARC cache 的查询和模型装配保留线程亲和；后台求解不占用这条线程。
"""

from __future__ import annotations

import sys
import threading
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from mecha.operations import capture_operation, restore_operation, current_operation
from mecha.gate import Channel
from pathlib import Path

from mecha.errors import GateDenied, InvalidSpec, MechaError, UnknownKey
from mecha.surface import ExecutionContext
from .card_projection import capture_input


def _watch_run_progress(runs, run_id, progress_arr, stop):
    from src.core.progress import label_of, overall

    published = None
    while not stop.wait(0.5):
        try:
            snapshot = list(progress_arr)
            current = overall(snapshot, 1), label_of(snapshot, 1)
            if current == published:
                continue
            fraction, stage = current
            runs.progress(run_id, fraction=fraction, stage=stage)
        except Exception:
            continue
        published = current


def import_el(el_root: str | Path):
    """按注入路径 import EL 的纯领域层（绝不碰 v1 的 src.adapter）。"""
    root = Path(el_root)
    if not (root / "src" / "core" / "protocol.py").exists():
        raise MechaError(
            f"EL 根路径无效：{root}（缺 src/core/protocol.py）",
            kind="bad_el_root",
            hint="构造 Provider 时显式注入 EL 项目根；库不猜路径",
        )
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from src.core import protocol  # noqa: PLC0415 —— 动态注入路径后延迟 import
    return protocol


class CacheProxy:
    """ARC cache 的线程亲和代理：任意线程的属性调用都汇流到引擎线程执行。

    单进程"人机同一道门"必需：GUI 代码把 cache 当普通对象用（`cache.E_mhz(...)`、
    传给 build_states），但 ARC 的 SQLite 连接认建它的线程（EL B-1①）。当 MCP
    服务器与 GUI 同进程、各自在 anyio/Qt 线程上碰同一个 cache 时，代理把每个方法
    调用 submit 到引擎池线程 ⇒ 连接永不被跨线程触碰。引擎无池（own_thread=False）
    时直通原对象（调用方自己保证亲和）。
    """

    __slots__ = ("_cache", "_route")

    def __init__(self, cache, route) -> None:
        object.__setattr__(self, "_cache", cache)
        object.__setattr__(self, "_route", route)

    def __getattr__(self, name):
        attr = getattr(self._cache, name)
        if callable(attr):
            def _routed(*args, **kwargs):
                return self._route(attr, *args, **kwargs)
            return _routed
        return attr


class ElEngine:
    """4 必实现 + 领域查询口（list_levels/preview/check 供工具层用）。

    **线程亲和**（ARC cache 是 SQLite，认建它的线程，EL 的 B-1① 约束）两种模式：

    - ``own_thread=True``（Hub 默认）：cache 建在专属引擎线程上，所有 protocol
      调用经单 worker executor 汇流到它——调用方线程（MCP anyio worker）随便换。
    - ``own_thread=False``（GUI 内嵌）：cache 建在**构造线程**（GUI 主线程），
      不建池、调用就地执行；调用方自己保证亲和（GUI 的 cache 直用与 build_run
      在主线程，evolve 在 worker——与 v1 的 prepare/execute 分线程契约同构）。
    """

    def __init__(self, el_root: str | Path, *, atom: str = "Rubidium87",
                 own_thread: bool = True) -> None:
        self.el_results = None
        self._atom = atom
        self._el_root = Path(el_root).resolve()
        self._own_thread = own_thread
        if own_thread:
            self._pool = ThreadPoolExecutor(max_workers=1,
                                            thread_name_prefix="el-engine")
            self._protocol = self._pool.submit(import_el, el_root).result()
            self._cache = self._pool.submit(self._protocol.make_cache, atom).result()
            self._schema = self._pool.submit(self._build_schema).result()
        else:
            self._pool = None
            self._protocol = import_el(el_root)
            self._cache = self._protocol.make_cache(atom)
            self._schema = self._build_schema()

    def _on_engine(self, fn, *args, **kwargs):
        """把一次 protocol 调用汇流到引擎线程（own_thread=False 时就地执行）。"""
        if self._pool is None:
            return fn(*args, **kwargs)
        captured = capture_operation()
        def invoke():
            with restore_operation(captured):
                return fn(*args, **kwargs)
        return self._pool.submit(invoke).result()

    def _build_schema(self) -> Mapping[str, object]:
        p = self._protocol
        return {
            "run_output_required": ["ok", "method"],
            "estimate_output_required": ["est_sec"],
            "config": p.config_schema(),
            "solve": p.solve_schema(),
            "engine": p.engine_params(),          # 只读族（readonly=True）
            "settable_keys": p.settable_keys(),
        }

    # ---- 必实现 ①：一处声明的 schema（构造期物化，全部派生自 protocol）----

    def schema(self) -> Mapping[str, object]:
        return self._schema

    # ---- 必实现 ②：run = build → check → evolve → summary ----

    def run(self, spec: Mapping[str, object], *, context: ExecutionContext,
            **opts: object) -> Mapping[str, object]:
        execution = getattr(self, "execution", None)
        if execution is None:
            return self._run_fixed(deepcopy(dict(spec)), context=context, **opts)
        channel = opts.get("channel") or Channel("ai", "ai")
        execution.check("el.run", channel=channel)
        with execution.scope("el.run", channel=channel, source="el.engine",
                             reason=str(opts.get("reason") or "运行演化")) as result:
            try:
                value = self._run_fixed(deepcopy(dict(spec)), context=context, **opts)
                result.value = value
                result.outcome = ("returned" if value.get("ok")
                                  else "business_failed")
                result.result_ref = value.get("result_ref")
            except BaseException:
                result.outcome = "effect_unknown"
                raise
        value = dict(result.value)
        value["operation_id"] = result.operation_id
        if result.error is not None:
            value.update(ok=False, record_error=result.error.to_failure(),
                         execution_outcome=result.outcome)
        return value

    def _run_fixed(self, spec, *, context, **opts):
        group = opts.get('group')
        # EL 的 progress_arr 三槽约定在**这里**适配（约定不外泄给框架）：
        # [0]=进度 [1]=取消标志 [2]=阶段。取消监视线程独立于引擎线程翻标志位。
        # stop 事件让 watcher 在 run 正常结束时也能退出（外部深研 P0：
        # 只等 cancel_event 的旧写法每次成功 run 泄漏一个等待线程）。
        # Single/two-body Numba drivers require a shared numeric buffer.
        # Remote progress is a mirror, so it can also display connection status.
        device = opts.get("device", "local")
        # 一律 4 槽：第 4 槽是**阶段名**（含传输字节数）。以前只有多体/远程才给 4 槽，
        # 于是本地作业的阶段名全被丢掉，卡上只剩一个不动的百分比。
        progress_arr = [0.0, 0, 0.0, ""]
        stop = threading.Event()
        watcher = threading.Thread(
            target=self._watch_cancel, args=(context, progress_arr, stop),
            daemon=True)
        watcher.start()
        isolated = bool(opts.get("isolated")) or device != "local"
        try:
            operation = current_operation()
            reason = str(opts.get("reason") or (operation.reason if operation else "运行演化"))
            args = (spec, progress_arr, reason, context.cancel_event, context, device,
                    isolated, group)
            result = (self._run_on_engine(*args) if isolated
                      else self._on_engine(self._run_on_engine, *args))
            if result.get("ok"):
                context.report_progress(1.0, "evolve done")
            return result
        finally:
            stop.set()
            watcher.join(timeout=1.0)
            # Child exit reclaims its allocator. Only inline solves use ours.
            if not isolated:
                try:
                    from src.core.manybody.gpu_memory import release_all_if_cuda
                    release_all_if_cuda()
                except Exception:                              # noqa: BLE001
                    pass

    @staticmethod
    def _execution_failure(device, exc):
        """Translate the same domain failure for either execution device."""
        from remote_compute.client import RemoteRunCancelled, RemoteRunError
        from src.core.manybody.runtime import RunCancelled

        if isinstance(exc, RemoteRunCancelled):
            return RunCancelled(exc.message)
        is_remote = isinstance(exc, RemoteRunError)
        kind = exc.kind if is_remote else type(exc).__name__
        message = exc.message if is_remote else str(exc)
        if kind == 'CheckpointNotFound':
            location = exc.checkpoint if is_remote else exc.location
            if location:
                return ElEngine._checkpoint_missing(device, location)
        if kind == 'ConfigConflict':
            keys = ', '.join(exc.keys) or '未知'
            return InvalidSpec(f"配置冲突：{message}", kind='config_conflict',
                               hint=f"冲突键：{keys}",
                               suggest='用 query_params 查看后端能力，或清掉冲突键')
        if kind == 'RunBuildError':
            return InvalidSpec(f"配置无法组装成运行规格：{message}", kind='build_failed',
                               hint='先 query_params 查看配置契约',
                               suggest='estimate_run 可先检查规模')
        if kind == 'StaleSourceError':
            return InvalidSpec(message, kind='stale_source',
                               hint='MCP 配置与已保存的 run_id 会从同一数据目录恢复')
        if kind == 'TenpyInconsistencyError':
            return InvalidSpec(
                f"DMRG 截断守卫中止：{message}", kind='truncation_guard',
                hint='某次 sweep 的截断误差超过守卫阈值，当前 chi_max 不足，结果不可信',
                suggest='把 chi_max 加倍后重跑')
        return exc

    @staticmethod
    def _checkpoint_missing(device, location):
        file, path = location["file"], location["path"]
        return InvalidSpec(
            f"运行设备 {device!r} 找不到 checkpoint {file!r}。应放在 {path}。"
            f"请确认文件原来保存在哪台设备，用脚本或 SCP 将可信的 HDF5 文件放到上述位置，"
            f"然后在 {device!r} 上用 manybody.psi0_checkpoint={file!r} 重新提交。",
            kind="checkpoint_not_found",
            hint=f"目标设备 {device} 的 checkpoint 目录为 {location['directory']}",
            suggest="如文件已在另一台可用设备，也可以选那台设备续跑。",
        )

    def _run_on_engine(self, snap: dict, progress_arr: list, reason='AI 运行',
                       cancel=None, context=None, device="local", isolated=False,
                       group=None, *, prepared=None, cache=None, land_artifact=True) -> Mapping[str, object]:
        """Record one task; isolated jobs keep solver and allocator state in their worker."""
        p = self._protocol
        el = getattr(self, "el_results", None)
        op = current_operation()
        runs = getattr(self, "runs", None)
        external_run = str(getattr(context, "run_id", "") or "") if context is not None else ""
        run_id = prepared['run_id'] if prepared is not None else external_run
        if runs is not None and not run_id:
            run_id = runs.begin(operation_id=op.id if op else "", capability="el.run")
        progress_stop = threading.Event()
        progress_thread = None
        try:
            if el is not None and prepared is None:
                el.start(runs, run_id, snap, actor=op.actor if op else "ai", reason=reason,
                         group=group)
            if run_id and prepared is None:
                runs.update(run_id, status="running", stage="running")
            if context is not None:
                context.set_stage("running")
            execution = getattr(self, "execution", None)
            if execution is not None and op is not None:
                execution.record("running", "el.run", channel=Channel(op.actor or "el-engine", "ai"),
                                 facts={"run_id": run_id, "executor": "el-engine"})
            if runs is not None and run_id:
                progress_thread = threading.Thread(target=_watch_run_progress,
                                                   args=(runs, run_id, progress_arr, progress_stop),
                                                   name="el-run-progress", daemon=True)
                progress_thread.start()
            from remote_compute.execution import execute_run, prepare_inputs, solve_run

            if prepared is None:
                resolved = prepare_inputs(self._cache, snap,
                                          on_arc=self._on_engine if isolated else None)
                if el is not None and resolved is not snap:
                    el.cards.resolve_spec(run_id, resolved)
                snap = resolved

            def publish_input(data):
                if el is not None:
                    el.cards.input(run_id, data)

            # 两个分支都要有：本地内联也走下面同一段回执收尾
            pid_box = {}

            if prepared is not None:
                run = prepared['run']
                data = solve_run(p, cache, run, snap, prepared['problems'], progress=progress_arr)
            elif device == "local" and not isolated:
                run, data = execute_run(
                    p, self._cache, snap, progress=progress_arr, cancel=cancel,
                    on_prepared=lambda run: publish_input(capture_input(run, snap)),
                )
            else:
                from remote_compute.client import RemoteClient
                from remote_compute.device import SshDevice

                worker = RemoteClient(None if device == "local" else SshDevice.load(device, self._el_root))

                def attached(pid=None):
                    if pid:
                        pid_box["worker_pid"] = int(pid)
                        if runs is not None and run_id:
                            try:
                                meta = dict(runs.public(run_id).get("metadata") or {})
                                meta["worker_pid"] = int(pid)
                                runs.update(run_id, metadata=meta)
                            except Exception as exc:           # noqa: BLE001
                                # 不让"记 pid 失败"变成"作业失败"；把原因带进摘要
                                pid_box["error"] = type(exc).__name__ + ': ' + str(exc)[:120]

                run, data = worker.run(snap, atom=self._atom, progress=progress_arr,
                                       cancel=cancel, on_prepared=publish_input,
                                       on_attached=attached)
            res, summ, problems = data["result"], data["summary"], data["problems"]
            summ['method'] = str(run.get('method',''))
            summ['device'] = device
            if pid_box.get("worker_pid"):
                summ.setdefault('worker_pid', pid_box["worker_pid"])
            if pid_box.get("error"):
                summ.setdefault('pid_record_error', pid_box["error"])
            if "checkpoints" in summ:
                summ["checkpoints"]["device"] = device
            if run_id:
                summ['run_id'] = run_id
            if not summ.get('ok'):
                summ['hint'] = '运行无有效结果；可检查取消状态或引擎诊断'
            if problems:
                summ['warnings'] = [*(summ.get('warnings') or []), *problems]
            if prepared is not None:
                summ['problems'] = problems
            if el is not None:
                summ['result_ref'] = el.publish(run_id, run, summ, res, land_artifact=land_artifact)
                if context is not None:
                    for reference in summ['result_ref']['items']:
                        context.publish_result(reference)
            if run_id and not external_run:
                refs = []
                result_ref = summ.get('result_ref') or {}
                refs = list(result_ref.get('items') or [])
                runs.finish(run_id, "succeeded" if summ.get('ok') else "failed",
                            error="" if summ.get('ok') else str(summ.get('hint') or ""),
                            result_refs=refs)
            return summ
        except Exception as exc:
            from remote_compute.execution import cancellation_confirmed
            failure = self._execution_failure(device, exc)
            cancelled = cancellation_confirmed(failure)
            if run_id and not external_run:
                runs.finish(run_id, "cancelled" if cancelled else "failed", error=str(failure))
            if context is not None and cancelled:
                context.confirm_cancelled(str(failure))
            if failure is not exc:
                raise failure from exc
            raise
        finally:
            progress_stop.set()
            if progress_thread is not None:
                progress_thread.join(timeout=0.6)

    @staticmethod
    def _watch_cancel(context: ExecutionContext, arr: list,
                      stop: threading.Event) -> None:
        """轮询取消：cancel_event 置位 → 翻标志退出；run 结束（stop 置位）→ 退出。

        两条退出路径都收敛（不泄漏等待线程）；run 已结束才看到 stop 时翻
        arr[1] 无意义，故 cancel 分支优先于 stop 分支无冲突。
        """
        while not stop.is_set():
            if context.cancel_event.wait(0.05):
                arr[1] = 1
                return

    # ---- 必实现 ③：summary（全部取 EL 的公开声明面）----

    def summary(self) -> Mapping[str, object]:
        methods = self._schema["config"].get(          # type: ignore[union-attr]
            "dynamic.method", {}).get("enum") or []
        return {"engine": "energy-level", "atom": self._atom,
                "cache_ready": True, "methods": sorted(map(str, methods))}

    # ---- 必实现 ④：estimate（补框架必填 est_sec，粗估口径写进 note）----

    def estimate(self, spec: Mapping[str, object]) -> Mapping[str, object]:
        out = dict(self._on_engine(self._protocol.estimate, self._cache, dict(spec)))
        if "est_sec" not in out:
            if out.get('nbody') == 'many':
                out['est_sec'] = None
                out['est_note'] = '当前条件只支持规模预估'
                return out
            n = int(out.get("n_states") or 0)
            t_max = out.get("t_max_ns")
            npts = out.get("npts")
            if n and t_max and npts:
                # 锚点：6 态/50 点/5 ns ≈ 2.4 s（2026-09-23 实测），线性外推粗估
                out["est_sec"] = round(0.4 * n * (npts / 50.0) * (t_max / 5.0), 1)
                out["est_note"] = "单体粗估（实测锚点线性外推）；两体用 cost.py 标定"
            else:
                out["est_sec"] = 30.0
                out["est_note"] = "缺时间轴或基组规模，使用 30 s 的默认估计"
        return out

    # ---- 领域查询口（工具层经 Surface 注册项消费；都汇流到引擎线程）----

    def list_levels(self, snap: Mapping[str, object]) -> Mapping[str, object]:
        return dict(self._on_engine(self._protocol.list_levels, self._cache, dict(snap)))

    def preview(self, snap: Mapping[str, object]) -> Mapping[str, object]:
        return dict(self._on_engine(self._protocol.preview, self._cache, dict(snap)))

    # ---- 模型构造器（RunSpec 之前的一步：文件/ARC → calib 的数）----

    def build_calib(self, payload: Mapping[str, object]) -> Mapping[str, object]:
        """``{"file": …}`` 或 ``{"atoms": […], "arc": {…}}`` → ``{calib, summary, provenance}``。

        在引擎线程执行（ARC 标定要碰 cache/ARC）。产物是一份**行内 calib**，
        由工具层写进 ``manybody.calib``；RunSpec 只认这个结果。
        """
        return dict(self._on_engine(self._build_calib_on_engine, dict(payload)))

    def _build_calib_on_engine(self, payload: dict) -> Mapping[str, object]:
        from src.core.manybody.calib import calib_receipt, calib_summary, encode_calib
        from src.core.manybody.calib_build import build_calib, normalize_build
        build = dict(payload.get('build') or {})
        # 显式参数优先，并归一成同一份 build（写回快照的就是它，不存第二份）
        if payload.get('file'):
            build = dict(build, source='file', file=str(payload['file']))
        if payload.get('atoms'):
            build = dict(build, source='arc', atoms=payload['atoms'])
        if payload.get('arc') is not None:
            build = dict(build, source='arc', arc=payload['arc'])
        build = normalize_build(build)
        calib = build_calib(self._cache, build)
        summary = calib_summary(calib)
        return {'calib': encode_calib(calib), 'build': build,
                'summary': summary, 'receipt': calib_receipt(calib, summary=summary)}

    # ---- 驱动手感（②b：set_drive 的物理换算，全程引擎线程，cache 亲和）----

    def drive_wave(self, snap: Mapping[str, object], **kw: object) -> Mapping:
        """把"按 Rabi/光强设一个驱动波"翻译成一条 wave_list dict（不写、只算）。

        换算要碰 ARC cache（dme），故汇流引擎线程。工具层拿到 dict 后经
        `gate.set` 写回单键——门不旁路（ADR 2026-09-23-EL驱动手感）。
        """
        return self._on_engine(self._drive_wave, dict(snap), **kw)

    def _drive_wave(self, snap: dict, *, src, tgt, pol="π",
                    rabi_mhz=None, intensity_mwcm2=None, pulse="",
                    detuning_mhz=0.0, duration_ns=None, edge_ns=None,
                    name="drive", offset_ns=0.0, elliptical=None, space=None) -> dict:
        import numpy as np
        from src.core import atomic_levels as AL
        from src.core.field_build import build_fields_exact
        from src.core.waveforms import SquareEnv, Wave, serialize_waves
        p = self._protocol
        if (rabi_mhz is None) == (intensity_mwcm2 is None):
            raise InvalidSpec("rabi_mhz 与 intensity_mwcm2 恰给其一",
                              kind="bad_drive",
                              hint="按 Rabi 频率给 rabi_mhz，或按光强给 intensity_mwcm2")
        groups = p._runspec.groups_from_params(snap)
        if not groups:
            raise InvalidSpec("基组为空，无法定位跃迁", kind="bad_drive",
                              hint="先 set_config groups.list 再 set_drive")
        states = p._runspec.build_states(self._cache, groups,
                                         snap.get("field.B_gauss"),
                                         snap.get("field.E_vpcm"))
        ia, ib = AL.find_state_index(states, src), AL.find_state_index(states, tgt)
        if ia < 0 or ib < 0:
            raise InvalidSpec("src/tgt 身份键不在当前基组", kind="bad_drive",
                              hint="身份键取自 query_levels，别猜索引")
        a, b = states[ia], states[ib]
        if ia == ib:
            raise InvalidSpec("src 和 tgt 须指定不同的能级", kind="bad_drive")
        states, mapping = p._runspec.propagation_basis(self._cache, states, snap)
        ids_a, ids_b = ((ia,), (ib,)) if mapping is None else (mapping[ia], mapping[ib])
        projection = (snap.get('dynamic.external') or {}).get('initial_mI')
        if projection is not None:
            ids_a, ids_b = (tuple(i for i in ids if states[i].get('mI', projection) == projection)
                            for ids in (ids_a, ids_b))
        if not ids_a or not ids_b:
            raise InvalidSpec("跃迁与指定核自旋投影不匹配", kind="bad_drive")
        levels = [states[i] for i in (*ids_a, *ids_b)]
        probe = Wave(name, 1., SquareEnv(0., 0.), pol=pol, intensity_mwcm2=1.,
                     space=space, elliptical=elliptical, offset_ns=offset_ns)
        fields = build_fields_exact(self._cache, levels, [probe])
        gap, per_root_intensity = abs(b['E_mhz'] - a['E_mhz']), 0.
        if fields:
            matrix = fields[0]['A_plus']
            lines = []
            for i in range(len(ids_a)):
                for j in range(len(ids_a), len(levels)):
                    lo, hi = sorted((i, j), key=lambda idx: levels[idx]['E_mhz'])
                    value = abs(matrix[hi, lo])
                    if value:
                        lines.append((levels[hi]['E_mhz'] - levels[lo]['E_mhz'], value))
            if lines:
                gap, per_root_intensity = lines[0]
                if not np.allclose(lines, lines[0], rtol=0., atol=1e-7):
                    raise InvalidSpec("跃迁包含不同的核自旋通道，请指定 initial_mI",
                                      kind="ambiguous_drive")
        if rabi_mhz is not None:
            if per_root_intensity <= 0:
                raise InvalidSpec(f"{a['label']}→{b['label']} {pol} 偶极为零（禁戒跃迁）",
                                  kind="bad_drive", hint="换偏振或态；禁戒跃迁无 Rabi")
            om = float(rabi_mhz)
            inten = (om / per_root_intensity) ** 2
        else:
            inten = float(intensity_mwcm2)
            om = per_root_intensity * np.sqrt(max(inten, 0.))
        if not np.isfinite(inten) or inten <= 0. or (rabi_mhz is not None and om <= 0.):
            raise InvalidSpec("光强或 Rabi 频率须为有限正数", kind="bad_drive")
        if pulse in ("pi", "pi2"):
            if om <= 0:
                raise InvalidSpec("脉冲时长需非零 Rabi", kind="bad_drive",
                                  hint="给 rabi_mhz，或改用 duration_ns")
            dur = (500.0 if pulse == "pi" else 250.0) / om
        elif duration_ns is not None:
            dur = float(duration_ns)
        else:
            raise InvalidSpec("需 pulse(pi/pi2) 或 duration_ns 定时长",
                              kind="bad_drive",
                              hint="π/π2 脉冲用 pulse；任意时长用 duration_ns")
        edge = float(edge_ns) if edge_ns is not None else round(dur * 0.1, 6)
        if not np.all(np.isfinite([edge, dur, offset_ns])) or not 0. <= edge <= dur or dur <= 0.:
            raise InvalidSpec("脉宽须为有限正数，边沿时长须在 [0, 脉宽] 内", kind="bad_drive")
        probe.freq_mhz = float(gap) + float(detuning_mhz)
        probe.intensity_mwcm2 = inten
        probe.envelope = SquareEnv(0., edge, fall_start_ns=dur)
        return serialize_waves([probe])[0]


def make_validator(engine: ElEngine):
    """Gate 的 validate：键可写性 + 类型/枚举/值域/wave_list，报错即教学（L4）。"""
    p = engine._protocol
    schema = dict(p.config_schema())
    schema.update(p.solve_schema())
    engine_params = p.engine_params()
    settable = set(p.settable_keys())
    sample = ", ".join(sorted(settable)[:6])

    def _gate_err(msg: str) -> GateDenied:
        return GateDenied(msg, kind="bad_value",
                          hint="值不合法；query_params 看每个键的类型/单位/值域")

    def validate(key: str, value: object) -> None:
        if key not in settable and value is None:
            # 写 None = 清掉该键。对**已从 schema 删除的旧键**也放行，
            # 否则 reset_config 收拾不了历史快照里的退役键（它们不该阻塞清台）。
            return
        if key in engine_params:
            raise UnknownKey(
                f"engine.{key} 是只读引擎常量",
                kind="readonly_key",
                hint="engine.* 不可运行级覆写；调精度/成本用 solve.* 键",
                suggest=f"可写键示例：{sample}（完整清单 query_params）",
            )
        if key not in settable:
            raise UnknownKey.typo(
                key, settable,
                kind="unknown_key",
                hint=f"可写键共 {len(settable)} 个（config+solve，不含 engine.*）；"
                     "完整清单 query_params",
            )
        # None = "清空回默认"（GUI 的"留空=默认/跟随模板"语义，v1 既有）：
        # 下游消费方（mb_get、runspec 的 `or` 回落）一律把快照里的 None 当未设。
        if value is None:
            return
        # D7 提交前预检：序列化体积 + 可 JSON 化。6 MB 的 drive_segments 会先撞
        # 传输层 413（框架的 body limit 不归本仓），在门前就挡掉并给出紧凑规格的出路。
        import json as _json
        try:
            raw = _json.dumps(value, ensure_ascii=False,
                              allow_nan=(key != 'manybody.calib')).encode('utf-8')
        except (TypeError, ValueError) as exc:
            raise GateDenied(
                f"{key} 不可 JSON 序列化：{exc}", kind="not_serializable",
                hint="写进配置的值必须是 JSON 无损形态；运行时对象（Event/锁/ndarray）不要放进配置",
            ) from None
        limit = 1_000_000 if key == "manybody.drive_segments" else 4_000_000
        if len(raw) > limit:
            hint = ("改用紧凑规格 {kind:'exp',delta0_mhz,tau_ns,eta:[…]}（<1 KB，见 SKILL）"
                    if key == "manybody.drive_segments" else "拆小该值或改用文件/引用")
            raise GateDenied(
                f"{key} 序列化后 {len(raw) / 1e6:.2f} MB 超过 {limit / 1e6:.1f} MB 上限",
                kind="payload_too_large", hint=hint)
        if key == "manybody.drive_segments":
            from src.core.manybody.schema_mb import validate_drive_segments
            try:
                validate_drive_segments(value)
            except ValueError as exc:
                raise GateDenied(f"manybody.drive_segments 不合法：{exc}",
                                 kind="bad_drive_segments") from None
            return
        if key == 'manybody.delta_mhz':
            from src.core.manybody.calib import real_value
            values = value.values() if isinstance(value, dict) else value if isinstance(value, list) else [value]
            for item in values:
                if type(item) not in (int, float):
                    raise _gate_err('manybody.delta_mhz 须为 MHz 数值、数组或子晶格映射')
                try:
                    real_value(item, key)
                except ValueError as exc:
                    raise _gate_err(str(exc)) from exc
            return
        rec = schema.get(key) or {}
        tname = rec.get("type")
        enum = rec.get("enum")
        if enum is not None and value not in enum:
            raise GateDenied(
                f"{key}={value!r} 不在枚举 {enum}",
                kind="bad_enum",
                hint=f"合法取值就是 {enum}",
            )
        if tname == "int" and (isinstance(value, bool) or not isinstance(value, int)):
            raise _gate_err(f"{key} 须是整数，收到 {type(value).__name__}")
        if tname == "float" and (isinstance(value, bool)
                                 or not isinstance(value, (int, float))):
            raise _gate_err(f"{key} 须是数值，收到 {type(value).__name__}")
        if tname == "str" and not isinstance(value, str):
            raise _gate_err(f"{key} 须是字符串")
        if tname == "bool" and not isinstance(value, bool):
            raise _gate_err(f"{key} 须是布尔值")
        if tname == "list" and not isinstance(value, (list, tuple)):
            raise _gate_err(f"{key} 须是列表")
        if tname == "dict" and not isinstance(value, Mapping):
            raise _gate_err(f"{key} 须是映射")
        if tname == "int_or_list":
            integers = value if isinstance(value, (list, tuple)) else [value]
            if any(type(item) is not int or item <= 0 for item in integers):
                raise _gate_err(f"{key} 须是正整数或正整数列表")
            if key == 'solve.N_XYZ' and (len(integers) != (3 if isinstance(value, (list, tuple)) else 1)
                                          or any(item < 8 or item % 2 for item in integers)):
                raise _gate_err(f"{key} 须是单个或三个偶数，每维至少 8 点")
        if tname == "wave_list":
            p.validate_wave_list(value, err=_gate_err)
        if tname == "time_axis":
            try:
                p.parse_time_axis(value)
            except (ValueError, OverflowError) as exc:
                raise _gate_err(str(exc)) from None
        if key == "manybody.calib" and value is not None:
            # calib 的真契约在 build 阶段本来就校验；这里提前到 set，让"结构写错"
            # 当场被点名（而不是等到 run_sim 才报）。与 atom_list 同一分工：
            # 结构校验在门上，物理适用性（U(1)、后端能力）仍在 build/evolve。
            try:
                from src.core.manybody.calib import validate_calib
                validate_calib(value)
            except ValueError as exc:
                raise GateDenied(f"manybody.calib 不合法：{exc}", kind="bad_calib",
                                 hint="atoms[{id,pos}] + pairs[{i,j,V,J,A}]，J/A 可用 [实部,虚部]") from None
        lo, hi = rec.get("lo"), rec.get("hi")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if lo is not None and (value < lo or (rec.get("exclusive_lo") and value == lo)):
                raise _gate_err(f"{key}={value} 低于下限 {lo}")
            if hi is not None and (value > hi or (rec.get("exclusive_hi") and value == hi)):
                raise _gate_err(f"{key}={value} 高于上限 {hi}")

    return validate
