"""References for raw results, retained cards and visualization projections.

Artifact integrity and metadata are delegated to mecha's ArtifactStore; this
module only keeps EL's domain decoding and card summaries.
"""

import json
import pickle
import re
import time

from mecha.errors import MechaError
from mecha.results import ArtifactResultProvider

_ARTIFACT_ID = re.compile('[a-f0-9]{12}')
_CARD_ID = re.compile('run-[a-f0-9]{12,16}')
_CARD_FIELDS = ('id', 'status', 'stage', 'method', 'want', 'n_atoms', 'actor',
                'createdAt', 'progress', 'operation_id', 'artifact_id',
                'has_visualization', 'input_version', 'result_version')


def _read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _card_summary(value):
    out = {key: value[key] for key in _CARD_FIELDS if key in value}
    summary = value.get('summary')
    if isinstance(summary, dict):
        for key in ('artifact_id', 'result_ref'):
            if key in summary:
                out[key] = summary[key]
    return out


def bind_results(software, bridge):
    engine = bridge._engine
    engine.results = software.results
    store = bridge.run_monitor
    store.configure(software.layout.data_dir / 'run-cards')
    monitor = getattr(software, 'monitor', None)
    store.configure_runs(getattr(software, 'runs', None))
    if monitor is not None and hasattr(monitor, 'query_operation'):
        store.configure_operation_query(monitor.query_operation)
    provider = ArtifactResultProvider(software.artifacts)

    def artifact_describe(ref):
        aid = str(ref.get('id') or '')
        if not _ARTIFACT_ID.fullmatch(aid):
            raise ValueError('invalid artifact identity')
        value = dict(provider.describe(ref))
        value.setdefault('id', aid)
        return value

    def artifact_verify(ref):
        value = dict(provider.verify(ref))
        value.setdefault('id', str(ref.get('id') or ''))
        return value

    def artifact_read(ref):
        return pickle.loads(provider.read(ref))

    def card_meta(ref):
        rid = str(ref.get('id') or '')
        if not _CARD_ID.fullmatch(rid):
            raise ValueError('invalid card identity')
        path = store._meta_path(rid)
        if path is None or not path.is_file():
            return rid, None
        value = _read_json(path)
        if value.get('id') != rid:
            raise ValueError('card identity mismatch')
        return rid, value

    def card_describe(ref):
        rid, value = card_meta(ref)
        if value is None:
            return {'availability': 'missing', 'id': rid}
        out = {'availability': 'available', 'id': rid,
               'metadata': _card_summary(value)}
        if ref.get('kind') == 'el_visualization':
            payload = store._viz_path(rid)
            if payload is None or not payload.is_file():
                out['availability'] = 'partial'
            else:
                out['visualization_size'] = payload.stat().st_size
        return out

    def card_read(ref):
        rid, value = card_meta(ref)
        if value is None:
            raise MechaError('卡片不存在', kind='result_unavailable')
        if ref.get('kind') == 'el_visualization':
            payload = store._viz_path(rid)
            if payload is None or not payload.is_file():
                raise MechaError('可视化载荷缺失', kind='result_unavailable')
            return _read_json(payload)
        return value

    software.results.register('el_artifact', describe=artifact_describe,
                              read=artifact_read, verify=artifact_verify)
    software.results.register('el_card', describe=card_describe, read=card_read)
    software.results.register('el_visualization', describe=card_describe,
                              read=card_read)

    class _CardView:
        def describe(self, record):
            rid, value = card_meta(record.get('view_ref') or {})
            value = value or {}
            out = _card_summary(value)
            # Map the neutral run status to the page vocabulary; stage/progress
            # remain from RunRegistry.
            status = record.get('status')
            out['status'] = ('completed' if status == 'succeeded'
                             else 'running' if status in ('accepted', 'running')
                             else status)
            out['stage'] = record.get('stage') or out.get('stage', '')
            progress = record.get('progress') or {}
            if progress.get('fraction') is not None:
                out['progress'] = round(100.0 * float(progress['fraction']), 1)
            elif status in ('succeeded', 'failed', 'cancelled'):
                out['progress'] = 100.0
            else:
                out.pop('progress', None)
            for key in ('run', 'result', 'summary', 'createdAt', 'reason',
                        'operation_id'):
                if key in value:
                    out[key] = value[key]
            created = record.get('created_at')
            if created:
                finished = record.get('finished_at')
                end = float(finished) if finished else time.time()
                out['elapsed'] = f"{max(0.0, end - float(created)):.1f}s"
            elif 'elapsed' in value:
                out['elapsed'] = value['elapsed']
            return out

        def read(self, record):
            rid, value = card_meta(record.get('view_ref') or {})
            result = store.result(rid) or {}
            result['model'] = store.model(rid) or {}
            summary = (result.get('summary') or {})
            aid = summary.get('artifact_id')
            result['artifact_available'] = bool(
                isinstance(aid, str) and (bridge.ops.root / f'{aid}.pkl').is_file())
            if isinstance(result.get('visualization'), dict):
                result['visualization']['artifact_available'] = result['artifact_available']
            return result

        def artifact(self, record):
            rid, value = card_meta(record.get('view_ref') or {})
            result = store.result(rid) or {}
            aid = (result.get('summary') or {}).get('artifact_id')
            if not isinstance(aid, str):
                raise MechaError('没有原始结果', kind='artifact_unavailable')
            return (bridge.ops.root / f'{aid}.pkl').read_bytes()

    if getattr(software, 'runs', None) is not None:
        software.runs.register_view('el_card', _CardView())
