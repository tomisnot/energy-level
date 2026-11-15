"""References for raw results, retained cards and visualization projections.

describe is metadata-only: it must not read a multi-megabyte pickle or the
full visualization JSON.  Integrity hashing and payload decoding belong to
verify and read respectively.
"""

import hashlib
import json
import re

from mecha.errors import MechaError

_ARTIFACT_ID = re.compile('[a-f0-9]{12}')
_CARD_ID = re.compile('run-[a-f0-9]{12}')
_CARD_FIELDS = ('id', 'status', 'stage', 'method', 'want', 'n_atoms', 'actor',
                'createdAt', 'progress', 'operation_id', 'artifact_id',
                'has_visualization')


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
    root = bridge._artifact_root
    store = bridge.run_monitor
    store.configure(software.layout.data_dir / 'run-cards')
    monitor = getattr(software, 'monitor', None)
    if monitor is not None and hasattr(monitor, 'query_operation'):
        store.configure_operation_query(monitor.query_operation)

    def artifact_describe(ref):
        aid = str(ref.get('id') or '')
        if not _ARTIFACT_ID.fullmatch(aid):
            raise ValueError('invalid artifact identity')
        path = root / f'{aid}.pkl'
        if (root / f'{aid}.pending').exists():
            return {'availability': 'partial', 'id': aid,
                    'verification': 'pending'}
        if not path.is_file():
            return {'availability': 'missing', 'id': aid}
        metadata = root / f'{aid}.json'
        if not metadata.is_file():
            return {'availability': 'available', 'id': aid, 'legacy': True,
                    'size': path.stat().st_size, 'verification': 'unsupported'}
        meta = _read_json(metadata)
        if (meta.get('id') != aid
                or meta.get('namespace') != software.results.namespace
                or meta.get('size') != path.stat().st_size):
            raise ValueError('raw result metadata does not match the file')
        return {'availability': 'available', 'id': aid, 'metadata': meta,
                'size': path.stat().st_size, 'verification': 'metadata_only'}

    def artifact_verify(ref):
        status = artifact_describe(ref)
        if status['availability'] != 'available':
            return dict(status, verified=False)
        if status.get('legacy'):
            return dict(status, verified=False, verification='unsupported')
        aid = status['id']
        data = (root / f'{aid}.pkl').read_bytes()
        meta = status['metadata']
        ok = (meta.get('sha256') == hashlib.sha256(data).hexdigest()
              and meta.get('size') == len(data))
        return {'availability': 'available' if ok else 'corrupt',
                'verified': bool(ok), 'verification': 'sha256',
                **({'error': 'raw result integrity mismatch'} if not ok else {})}

    def artifact_read(ref):
        status = artifact_describe(ref)
        if status['availability'] != 'available':
            raise MechaError(f"原始结果 {status['availability']}",
                             kind='result_unavailable')
        return bridge.ops.load_artifact(status['id'])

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
