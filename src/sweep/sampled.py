"""Freeze models on the submitting thread and run their independent points."""
from __future__ import annotations

import copy
import hashlib
import json
import multiprocessing as mp
from concurrent.futures import FIRST_COMPLETED, wait
from functools import lru_cache
from operator import index
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from remote_compute.wire import read_archive, write_archive
from src.core.manybody.disorder import (
    STATUS_INCONCLUSIVE, STATUS_PASS, STATUS_PHYSICAL, binom_ci,
)
from src.core.manybody.ensemble import sample_seed
from src.core.manybody.runtime import RunCancelled
from src.sweep.runner import _set_env_single_thread, _spawn_pool, _write_json

PASSED = STATUS_PASS
UNSUPPORTED = STATUS_PHYSICAL
INCONCLUSIVE = STATUS_INCONCLUSIVE
FAILED = 'execution_failed'
UNEXECUTED = 'unexecuted'
_PHYSICAL = (PASSED, UNSUPPORTED, INCONCLUSIVE)
_WORKER_SOLVE = _WORKER_CANCEL = None


def _fingerprint(path):
    """Hash the numerical archive's contents, excluding ZIP timestamps."""
    digest = hashlib.sha256()
    with ZipFile(path) as archive:
        for name in sorted(archive.namelist()):
            checksum = hashlib.sha256()
            with archive.open(name) as member:
                while block := member.read(1024 * 1024):
                    checksum.update(block)
            digest.update(name.encode() + b'\0' + checksum.digest())
    return digest.hexdigest()


@lru_cache(maxsize=1)
def _sample_value(path):
    return read_archive(path)


def _init_point_worker(solve_point, cancel):
    global _WORKER_SOLVE, _WORKER_CANCEL
    _set_env_single_thread()
    _WORKER_SOLVE, _WORKER_CANCEL = solve_point, cancel


def _point(sample_path, point, solve_point, cancel):
    if cancel is not None and cancel.is_set():
        return UNEXECUTED, None
    try:
        sample = copy.deepcopy(_sample_value(sample_path))
        result = solve_point(sample, point, cancel=cancel)
        return 'done', result
    except RunCancelled:
        return UNEXECUTED, None
    except Exception as exc:
        return FAILED, {'kind': type(exc).__name__, 'message': str(exc)}


def _worker_point(sample_path, point):
    return _point(sample_path, point, _WORKER_SOLVE, _WORKER_CANCEL)


def _read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def load_sampled_point(row):
    """Read one completed point, including arrays/complex numbers if returned."""
    if row['status'] != 'done':
        raise ValueError('只能读取已完成的扫描点')
    return read_archive(Path(row['path']))


def _manifest(root, scan_id, n_samples, seed, points):
    # Point arguments must be JSON data. Canonicalize and copy them before any
    # solver runs so that scheduling and restarting see identical inputs.
    if not isinstance(scan_id, str) or not scan_id.strip():
        raise ValueError('scan_id 必须标明模型、求解参数及版本')
    def point_default(value):
        if isinstance(value, (np.ndarray, np.generic)):
            return value.tolist()
        raise TypeError('扫描点须是 JSON 数据')

    points_spec = json.dumps(list(points), allow_nan=False, sort_keys=True,
                             default=point_default)
    points = json.loads(points_spec)
    if not points:
        raise ValueError('points 不能为空')
    manifest = dict(format=1, scan_id=scan_id, n_samples=n_samples, seed=seed,
                    points_json=points_spec)
    path = root / 'manifest.zip'
    if path.exists():
        if read_archive(path) != manifest:
            raise ValueError('扫描定义与已保存的 manifest 不同；请使用新的目录')
    else:
        write_archive(path, manifest)
    return points


def _summarize(samples, classify, confidence):
    counts = dict.fromkeys((*_PHYSICAL, FAILED, UNEXECUTED), 0)
    for sample in samples:
        rows = sample['points']
        if all(row['status'] == 'done' for row in rows):
            verdict = classify(tuple(rows))
            verdict = {'status': verdict} if isinstance(verdict, str) else dict(verdict)
            status = verdict.get('status')
            if status not in _PHYSICAL:
                raise ValueError('classify 须返回 %s 之一' % ', '.join(_PHYSICAL))
            sample['diagnosis'] = verdict
        elif 'sample_error' in sample or any(row['status'] == FAILED for row in rows):
            status = FAILED
        else:
            status = UNEXECUTED
        sample['status'] = status
        counts[status] += 1
    total, passed, rejected = len(samples), counts[PASSED], counts[UNSUPPORTED]
    resolved = passed + rejected
    return dict(samples=samples, counts=counts, n_samples=total, n_resolved=resolved,
                pass_ratio_range=(passed / total, (total - rejected) / total),
                resolved_pass_ratio=passed / resolved if resolved else None,
                resolved_pass_ci=binom_ci(passed, resolved, confidence=confidence)
                if resolved else None)


def run_frozen_scan(root, *, scan_id, points, n_samples, sample_fn, solve_point,
                    classify, seed=0, workers=1, cancel=None, progress=None,
                    retry_failed=False, confidence=0.95):
    """Execute or resume a sampled study in a dedicated directory.

    `sample_fn(rng)` builds the numerical model once on the calling thread,
    including any calibration or position uncertainty. `solve_point(model,
    point, cancel=event)` then receives an isolated copy for each JSON point.
    Both model and result may contain arrays and complex numbers. With
    `workers > 1` the solver must be importable by Windows spawn.

    `classify(point_rows)` sees one completed sample at a time and may read its
    results via `load_sampled_point`. It returns PASSED, UNSUPPORTED or
    INCONCLUSIVE (a mapping with status and diagnostics is also accepted).
    Confidence intervals use the count of resolved samples; the range over
    all planned samples separately includes every unresolved outcome.

    Reuse the directory and reviewable `scan_id` to resume, including after
    interruption. Change the ID or directory whenever the model, solver, or
    scientific parameters change. Use one active driver per directory.
    `retry_failed` reruns only point/sample failures, never completed results.
    `progress(status)`, if supplied, runs in the caller; status is also saved.
    """
    n_samples, workers, seed = index(n_samples), index(workers), index(seed)
    if n_samples < 1 or workers < 1 or seed < 0:
        raise ValueError('n_samples/workers 必须为正整数，seed 必须非负')
    if not 0 < confidence < 1:
        raise ValueError('confidence 须在 (0,1)')
    if not all(callable(fn) for fn in (sample_fn, solve_point, classify)):
        raise TypeError('sample_fn、solve_point 和 classify 必须是函数')
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    points = _manifest(root, scan_id, n_samples, seed, points)
    samples, pending = [], []

    def stopped():
        return cancel is not None and cancel.is_set()

    for i in range(n_samples):
        folder = root / ('sample_%06d' % i)
        folder.mkdir(exist_ok=True)
        draw_seed = sample_seed(seed, i)
        frozen = folder / 'sample.zip'
        sample_error = folder / 'sample.error.json'
        sample = {'sample_id': i, 'seed': draw_seed, 'points': []}
        samples.append(sample)
        if not frozen.exists() and not stopped() and (retry_failed or not sample_error.exists()):
            try:
                write_archive(frozen, sample_fn(np.random.default_rng(draw_seed)))
            except RunCancelled:
                pass
            except Exception as exc:
                _write_json(str(sample_error), {'kind': type(exc).__name__, 'message': str(exc)})
        if frozen.exists():
            sample.update(fingerprint=_fingerprint(frozen), path=str(frozen))
        elif sample_error.exists():
            sample['sample_error'] = _read_json(sample_error)
        for j, point in enumerate(points):
            path = folder / ('point_%06d.zip' % j)
            error_path = path.with_suffix('.error.json')
            row = {'index': j, 'point': point, 'status': UNEXECUTED}
            sample['points'].append(row)
            if path.exists():
                row.update(status='done', path=str(path))
            else:
                if error_path.exists():
                    row.update(status=FAILED, error=_read_json(error_path))
                if frozen.exists() and (row['status'] == UNEXECUTED or retry_failed):
                    pending.append((frozen, copy.deepcopy(point), path, row))

    point_counts = dict.fromkeys(('done', FAILED, UNEXECUTED), 0)
    for sample in samples:
        for row in sample['points']:
            point_counts[row['status']] += 1

    def notify(state):
        status = dict(state=state, n_samples=n_samples, n_points=n_samples * len(points),
                      n_done=point_counts['done'], n_failed=point_counts[FAILED],
                      n_remaining=point_counts[UNEXECUTED], cancel_requested=stopped())
        _write_json(str(root / 'status.json'), status)
        if progress is not None:
            progress(status)

    def record(task, outcome):
        _, _, path, row = task
        previous = row['status']
        state, result = outcome
        if state == 'done':
            write_archive(path, result)
            row.update(status=state, path=str(path))
            row.pop('error', None)
        elif state == FAILED:
            _write_json(str(path.with_suffix('.error.json')), result)
            row.update(status=state, error=result)
        if state != UNEXECUTED:
            point_counts[state] += 1
            point_counts[previous] -= 1
        notify('running')

    notify('running')
    try:
        if workers == 1:
            for task in pending:
                if stopped():
                    break
                frozen, point, _, _ = task
                record(task, _point(frozen, point, solve_point, cancel))
        elif pending and not stopped():
            n_workers = min(workers, len(pending))
            worker_cancel = mp.get_context('spawn').Event()
            with _spawn_pool(n_workers, _init_point_worker, solve_point, worker_cancel) as pool:
                futures, jobs = {}, iter(pending)
                try:
                    while True:
                        if stopped():
                            worker_cancel.set()
                        else:
                            while len(futures) < n_workers and (task := next(jobs, None)) is not None:
                                futures[pool.submit(_worker_point, task[0], task[1])] = task
                        if not futures:
                            break
                        complete, _ = wait(futures, timeout=0.2, return_when=FIRST_COMPLETED)
                        for future in complete:
                            task = futures.pop(future)
                            try:
                                outcome = future.result()
                            except Exception as exc:
                                outcome = FAILED, {'kind': type(exc).__name__, 'message': str(exc)}
                            record(task, outcome)
                finally:
                    worker_cancel.set()
    finally:
        _sample_value.cache_clear()
    notify('cancelled' if stopped() else 'finished')
    return _summarize(samples, classify, confidence)
