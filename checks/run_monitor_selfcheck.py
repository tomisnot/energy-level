"""The live cockpit reads durable EL snapshots without an executor or UI instance."""
import json
import pickle
import sys
import tempfile
from contextlib import closing
from http.client import HTTPConnection
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from checks.checklib import bind_test_results
from mecha.cockpit import MonitorEndpoint


with tempfile.TemporaryDirectory(prefix='el-monitor-') as folder:
    runs, el = bind_test_results(folder)
    raw = dict(t=[0., 1.], pops=[[1., 0.], [.5, .5]])
    run_ids = []
    for limit in (8*1024**2, 1):
        rid = runs.begin(operation_id='op-test', capability='el.run')
        el.start(runs, rid, {}, actor='test', reason='fixture')
        el.cards.max_preview_bytes = limit
        summary = {'ok': True}
        refs = el.publish(rid, {'method': 'ed'}, summary, raw)
        runs.finish(rid, 'succeeded', result_refs=refs['items'])
        assert not (set(el.cards.meta(rid)) & {'status', 'stage', 'progress', 'elapsed'})
        run_ids.append(rid)

    # Fresh mecha and EL readers; there is no in-memory execution in this process.
    runs, el = bind_test_results(folder)
    first, bounded = run_ids
    source = SimpleNamespace(events=lambda: (), snapshot=dict, mode=lambda: 'open',
                             schema_rows=tuple, status_extra=dict)
    server = MonitorEndpoint(source, runs=runs)
    server.start()

    def get(path):
        with closing(HTTPConnection('127.0.0.1', server.port, timeout=5)) as connection:
            connection.request('GET', path)
            response = connection.getresponse()
            return response.status, response.read()

    try:
        status, body = get('/api/runs')
        assert status == 200
        entries = {r['run_id']: r for r in json.loads(body)['runs']}
        assert entries[first]['status'] == entries[bounded]['status'] == 'completed'
        assert b'datasets' not in body
        # Web detail and ResultRegistry share the same domain reader.
        status, body = get(f'/api/runs/{first}/result')
        assert status == 200
        card = json.loads(body)
        domain = el.registry.read(el.registry.reference('el_card', first))
        assert card['visualization']['datasets'] == domain['visualization']['datasets']
        assert card['artifact_available'] and card['preview']['status'] == 'available'

        status, body = get(f'/api/runs/{bounded}/result')
        assert status == 200
        card = json.loads(body)
        assert card['visualization'] is None and card['preview']['status'] == 'not_retained'
        assert card['artifact_available']
        status, body = get(f'/api/runs/{bounded}/artifact')
        assert status == 200 and pickle.loads(body)[1] == raw
        # Missing and corrupt persisted views each leave run facts intact.
        el.cards.path(first, 'viz').write_text('{broken', encoding='utf8')
        _, body = get(f'/api/runs/{first}/result')
        assert json.loads(body)['preview']['status'] == 'read_failed'
        el.cards.path(first, 'viz').unlink()
        _, body = get(f'/api/runs/{first}/result')
        assert json.loads(body)['preview']['status'] == 'not_retained'
        assert runs.get(first).status == 'succeeded'
    finally:
        server.stop()
print('[run_monitor] cockpit / durable view / preview states / ArtifactStore download: PASS')
