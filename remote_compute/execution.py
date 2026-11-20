"""Shared EL job execution on the device that owns the solver and checkpoint."""
from src.core.manybody.backends import ConfigConflict
from src.core.manybody.runtime import RunCancelled
from src.core.manybody.state import CheckpointNotFound
from src.core.progress import set_progress

from .checkpoints import checkpoint_receipt


class RunBuildError(ValueError):
    """The submitted inputs cannot be assembled into a RunSpec."""


def cancellation_confirmed(error):
    # The older single/two-body solvers signal cancellation with RuntimeError.
    return isinstance(error, RuntimeError) and (
        type(error).__name__ in ('RunCancelled', 'RemoteRunCancelled')
        or '取消' in str(error) or 'cancel' in str(error).lower())


def prepare_inputs(cache, params):
    """Resolve model sources once, on the submitting host, before routing."""
    try:
        if (int(params.get("dynamic.mode") or 0) == 2
                and params.get("manybody.calib") is None
                and params.get("manybody.build") is not None):
            from src.core.manybody.runspec_mb import build_calib
            return {**params, "manybody.calib": build_calib(cache, params["manybody.build"])}
        return params
    except (TypeError, ValueError) as exc:
        raise RunBuildError(str(exc)) from exc


def execute_run(protocol, cache, params, *, progress, cancel, on_prepared):
    if cancel is not None and cancel.is_set():
        raise RunCancelled("组装运行规格前已取消")
    try:
        run = protocol.build_run(cache, params)
    except (ConfigConflict, CheckpointNotFound):
        raise
    except ValueError as exc:
        raise RunBuildError(str(exc)) from exc
    problems = protocol.check_run(run)
    on_prepared(run)
    if cancel is not None and cancel.is_set():
        raise RunCancelled("数值求解前已取消")
    set_progress(progress, 1, 0.0)
    result = protocol.evolve_run(run, progress_arr=progress, cache=cache, cancel=cancel)
    set_progress(progress, 2, 0.0)
    summary = dict(protocol.result_summary(run, result))
    receipt = checkpoint_receipt(params, result)
    if receipt is not None:
        summary["checkpoints"] = receipt
    return run, {"result": result, "summary": summary, "problems": problems}
