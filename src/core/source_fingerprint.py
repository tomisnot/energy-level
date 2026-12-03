"""Source fingerprint guard.

EL runs as a long-lived process (the MCP backend) and the remote devices run a
*synced copy* of the source.  Both can silently keep using stale code after an
edit, and the only symptom is a numerically wrong answer — exactly the failure
mode that cost a day.  This module records the source hash when the package is
imported and refuses to start a run when the files on disk no longer match,
i.e. when the process is older than the code.
"""
import hashlib
from pathlib import Path

_ROOT = Path(__file__).resolve().parent          # src/core
_PACKAGE = _ROOT.parent                          # src

_PATHS = ('core', 'remote_compute')
_SUFFIX = '.py'


def _files():
    """Every runtime source file.  Never raises.

    Editors and tools create/remove transient directories under src/ (e.g.
    `.sambe.py.1234.<uuid>.tmpdir`) while this walker is running, so a plain
    ``rglob`` can die mid-iteration with FileNotFoundError.  A stale-source
    guard must not crash the run it is guarding: skip anything unreadable and
    treat the missing entries as "not there".
    """
    for name in _PATHS:
        base = _PACKAGE / name if name == 'core' else _PACKAGE.parent / name
        if not base.is_dir():
            continue
        try:
            candidates = sorted(base.rglob('*.py'))
        except OSError:
            continue
        for path in candidates:
            parts = path.parts
            if '__pycache__' in parts or any(
                    part.endswith('.tmpdir') or part.startswith('.~')
                    for part in parts):
                continue
            # The parallel grid2 engine is developed under src/ while the current
            # engine keeps running.  Adding files there says nothing about whether
            # THIS engine's code changed, so they must not trip the stale guard.
            if 'archive' in path.parts or path.name.startswith(('evolve_grid3')):
                continue
            yield path


def fingerprint():
    """Hash of every runtime source file, stable across machines."""
    digest = hashlib.sha256()
    for path in _files():
        digest.update(path.relative_to(_PACKAGE.parent).as_posix().encode())
        digest.update(b'\0')
        try:
            digest.update(path.read_bytes())
        except OSError:
            digest.update(b'<unreadable>')
        digest.update(b'\0')
    return digest.hexdigest()


BASELINE = fingerprint()


class StaleSourceError(RuntimeError):
    """The running process has a different source revision from disk."""


def guard(stage='run'):
    """Raise when the files on disk changed since this process imported them."""
    current = fingerprint()
    if current == BASELINE:
        return current
    raise StaleSourceError(
        'EL 进程比源码旧：磁盘指纹 %s… ≠ 进程指纹 %s…。'
        '用 close_software + open_software 重启 EL，再从同一数据目录继续；'
        '远程设备还必须先 `python -m remote_compute sync <device>`，'
        '否则它会静默跑旧代码（本次拦截发生在此 %s 阶段）。'
        % (current[:12], BASELINE[:12], stage))
