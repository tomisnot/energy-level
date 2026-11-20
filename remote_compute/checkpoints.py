"""Checkpoint locations and receipts for EL commands on either device."""
from src.core.manybody.state import checkpoint_dir, checkpoint_path


def checkpoint_receipt(params, result):
    initial = params.get("manybody.psi0_checkpoint")
    output = params.get("manybody.checkpoint_out")
    if not (initial or output):
        return None
    directory = checkpoint_dir()
    report = (result or {}).get("error_report") or {}
    saved = report.get("checkpoint")
    periodic = report.get("checkpoint_periodic") or []
    return {
        "directory": str(directory),
        "input": (checkpoint_path(initial, for_write=False).relative_to(directory).as_posix()
                  if initial else None),
        "saved": saved.get("file") if saved else None,
        "periodic": [name for name in periodic if (directory / name).is_file()],
    }
