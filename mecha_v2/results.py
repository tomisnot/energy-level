"""References for raw results, retained cards and visualization projections."""

import hashlib
import json
import re

from mecha.errors import MechaError


def bind_results(software, bridge):
    engine = bridge._engine
    engine.results = software.results
    root = bridge._artifact_root
    store = bridge.run_monitor
    store.configure(software.layout.data_dir / 'run-cards')

    def artifact_status(ref):
        aid = ref['id']
        if not re.fullmatch('[a-f0-9]{12}', aid):
            raise ValueError('invalid artifact identity')
        path = root / f'{aid}.pkl'
        if (root / f'{aid}.pending').exists():
            return {'availability': 'partial'}
        if not path.exists():
            return {'availability': 'missing'}
        metadata = root / f'{aid}.json'
        if not metadata.exists():
            return {'availability': 'available', 'legacy': True}
        meta = json.loads(metadata.read_text(encoding='utf-8'))
        data = path.read_bytes()
        if (meta.get('id') != aid or meta.get('namespace') != software.results.namespace
                or meta.get('size') != len(data)
                or meta.get('sha256') != hashlib.sha256(data).hexdigest()):
            raise ValueError('raw result integrity mismatch')
        return {'availability': 'available', 'metadata': meta}

    def artifact_read(ref):
        status = artifact_status(ref)
        if status['availability'] != 'available':
            raise MechaError(f"原始结果 {status['availability']}", kind='result_unavailable')
        return bridge.ops.load_artifact(ref['id'])

    def card_status(ref):
        rid = ref['id']
        if not re.fullmatch('run-[a-f0-9]{12}', rid):
            raise ValueError('invalid card identity')
        path = store._meta_path(rid)
        if not path.exists():
            return {'availability': 'expired', 'reason': 'card retention removed this identity'}
        value = json.loads(path.read_text(encoding='utf-8'))
        if value.get('id') != rid:
            raise ValueError('card identity mismatch')
        if ref['kind'] == 'el_visualization':
            payload = store._viz_path(rid)
            if not payload.exists():
                return {'availability': 'partial', 'metadata': value}
            value = json.loads(payload.read_text(encoding='utf-8'))
        return {'availability': 'available', 'metadata': value}

    software.results.register('el_artifact', describe=artifact_status, read=artifact_read)
    software.results.register('el_card', describe=card_status,
                              read=lambda ref: card_status(ref))
    software.results.register('el_visualization', describe=card_status,
                              read=lambda ref: card_status(ref))
