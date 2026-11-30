"""Publish EL domain views and resolve them for mecha's runs and results."""
import hashlib
import json
import pickle
import re
import time
from datetime import datetime
from pathlib import Path

#: 结果载荷告警阈值（超过就警告并列出最大的几个字段）。
RESULT_WARN_BYTES = 1024**2

from mecha.errors import MechaError
from mecha.persistence import atomic_bytes, atomic_json, file_access, read_json
from mecha.results import ArtifactResultProvider

from .card_projection import input_view, jsonable
from .visualization import model_view, project_result

_CARD_ID = re.compile(r'run-[0-9a-f]{16}')


def _iso(epoch):
    """epoch 秒 → 本地 ISO-8601（带时区偏移）。"""
    try:
        return datetime.fromtimestamp(float(epoch)).astimezone().isoformat(timespec='seconds')
    except (TypeError, ValueError, OSError):
        return None


class CardStore:
    """Disk-backed physical snapshots. Never stores run lifecycle or progress."""
    def __init__(self, root, *, max_preview_bytes=8 * 1024**2,
                 max_preview_disk_bytes=1024**3):
        self.root = Path(root)
        self.max_preview_bytes = max_preview_bytes
        self.max_preview_disk_bytes = max_preview_disk_bytes

    def path(self, run_id, part):
        if not isinstance(run_id, str) or not _CARD_ID.fullmatch(run_id):
            raise ValueError('invalid run identity')
        return self.root / f'{run_id}.{part}.json'

    def meta(self, run_id):
        value = read_json(self.path(run_id, 'meta'))
        if value.get('id') != run_id:
            raise ValueError('card identity mismatch')
        return value

    def begin(self, run_id, config):
        # **完整 spec 随卡片一起存**：只投影出 input_view 是不够的——重建光强/
        # external 全在那里，缺了它卡片就不是"可复现"的定义。
        spec_sha = None
        try:
            payload = json.dumps(jsonable(config or {}), ensure_ascii=False,
                                 allow_nan=False, sort_keys=True).encode('utf8')
            spec_sha = hashlib.sha256(payload).hexdigest()[:16]
            atomic_bytes(self.path(run_id, 'spec'), payload)
        except (TypeError, ValueError) as exc:
            spec_sha = None
            spec_error = str(exc)[:200]
        else:
            spec_error = None
        atomic_json(self.path(run_id, 'meta'), dict(id=run_id, run=input_view({}, config),
                    spec_sha256=spec_sha, spec_bytes=len(payload) if spec_sha else None,
                    spec_error=spec_error,
                    input_version=0, result_version=0, preview={'status': 'pending'}))

    def read_spec(self, run_id):
        return read_json(self.path(run_id, 'spec'))

    def input(self, run_id, prepared):
        value = self.meta(run_id)
        view = prepared['view']
        try:
            model = model_view(prepared.get('model') or prepared['calib'])
            if model is not None:
                if prepared['initial_sigma_z'] is not None:
                    model['initial_sz'] = prepared['initial_sigma_z']
                model['initial_label'] = view.get('psi0_label')
                atomic_json(self.path(run_id, 'model'), jsonable(model))
        except (TypeError, ValueError, OSError) as exc:
            value['input_projection_error'] = str(exc)
        value.update(run=view, input_version=1)
        atomic_json(self.path(run_id, 'meta'), value)

    def set_group(self, run_id, group):
        """把这条运行挂到一个编排组里（编排清单随每条成员卡片一起下发）。"""
        value = self.meta(run_id)
        value['group'] = group
        atomic_json(self.path(run_id, 'meta'), value)

    def publish(self, run_id, summary, raw):
        value = self.meta(run_id)
        preview = {'status': 'no_result'}
        if raw is not None:
            # 投影要能看见**模型本身**：input_view 只有摘要，模型视图在 .model.json。
            # 直接复用已写好的视图（不要再对视图跑一次 model_view，形状不同）。
            run = dict(value['run'])
            try:
                run['model_view'] = read_json(self.path(run_id, 'model'))
            except (ValueError, OSError):
                run['model_view'] = None
            try:
                projection = jsonable(project_result(run, raw))
                projection.pop('model', None)
                data = json.dumps(projection, ensure_ascii=False, allow_nan=False).encode('utf8')
            except Exception as exc:
                preview = {'status': 'projection_failed', 'message': str(exc)}
            else:
                if len(data) > self.max_preview_bytes:
                    preview = {'status': 'not_retained', 'message': '绘图数据超过预览大小上限'}
                else:
                    try:
                        atomic_bytes(self.path(run_id, 'viz'), data)
                    except OSError as exc:
                        preview = {'status': 'write_failed', 'message': str(exc)}
                    else:
                        preview = {'status': 'available'}
        value.update(result=jsonable(summary), result_version=1, preview=preview)
        atomic_json(self.path(run_id, 'meta'), value)
        if preview['status'] == 'available':
            self._prune_previews()
        return self.path(run_id, 'viz').is_file()

    def _prune_previews(self):
        with file_access(self.root / 'previews'):
            files = [(p.stat(), p) for p in self.root.glob('*.viz.json')]
            total = sum(stat.st_size for stat, _ in files)
            for stat, path in sorted(files, key=lambda entry: entry[0].st_mtime_ns):
                if total <= self.max_preview_disk_bytes:
                    break
                path.unlink()
                total -= stat.st_size

    def read_preview(self, run_id):
        return read_json(self.path(run_id, 'viz'))

    def read_card(self, run_id):
        meta = self.meta(run_id)
        preview = meta.get('preview') or {'status': 'unavailable'}
        visualization = None
        try:
            visualization = self.read_preview(run_id)
        except FileNotFoundError:
            if preview['status'] == 'available':
                preview = {'status': 'not_retained', 'message': '绘图预览文件已不在存档中'}
        except (ValueError, OSError) as exc:
            preview = {'status': 'read_failed', 'message': str(exc)}
        else:
            preview = {'status': 'available'}
        try:
            model = read_json(self.path(run_id, 'model'))
        except (ValueError, OSError):
            model = (visualization or {}).get('model')
        return dict(id=run_id, summary=meta.get('result') or {}, visualization=visualization,
                    model=model, preview=preview,
                    input_projection_error=meta.get('input_projection_error'))


class ElResults:
    """The same publication path for GUI, inline and background execution."""
    def __init__(self, software):
        self.cards = CardStore(software.layout.data_dir / 'run-cards')
        self.registry = software.results
        self.artifacts = software.artifacts

    def start(self, runs, run_id, config, *, actor, reason, group=None):
        self.cards.begin(run_id, config)
        record = runs.public(run_id)
        metadata = {**record['metadata'], 'actor': actor, 'reason': reason}
        if group:
            metadata['group'] = dict(group)
        runs.update(run_id, view_ref={'kind': 'el_card', 'id': run_id}, metadata=metadata)

    def publish(self, run_id, run, summary, raw, *, land_artifact=True):
        ref = self.registry.reference('el_card', run_id)
        refs = [ref]
        # 载荷预算：以前 54 MB 的 psi 静默进 zip，一次 2 µs 的运行要多花 117 s
        # 传文件，卡上却完全看不出来。这里把字节数、最大的几个字段都报出来。
        if raw is not None:
            try:
                summary['result_bytes'] = len(pickle.dumps((run.get('labels'), raw),
                                                           protocol=4))
            except (pickle.PickleError, TypeError, ValueError):
                summary['result_bytes'] = None
            summary['result_largest'] = self._largest_fields(raw)
            size = summary.get('result_bytes') or 0
            if size > RESULT_WARN_BYTES:
                summary.setdefault('warnings', []).append(
                    '结果载荷 %.1f MB（告警阈值 %.1f MB）；最大的字段：%s'
                    % (size / 1048576.0, RESULT_WARN_BYTES / 1048576.0,
                       '、'.join('%s %.1f MB' % (n, b / 1048576.0)
                                 for n, b in summary['result_largest'][:3]) or '—'))
        if raw is not None and land_artifact:
            try:
                aid = self.store_artifact(run, raw, input_ref=ref)
            except (OSError, MechaError, pickle.PickleError, TypeError, ValueError) as exc:
                summary.setdefault('publication_errors', {})['artifact'] = str(exc)
            else:
                summary['artifact_id'] = aid
                refs.append(self.registry.reference('el_artifact', aid, input_ref=ref))
        try:
            saved = self.cards.publish(run_id, summary, raw)
        except (OSError, ValueError) as exc:
            summary.setdefault('publication_errors', {})['card'] = str(exc)
        else:
            if saved:
                refs.append(self.registry.reference('el_visualization', run_id, input_ref=ref))
        return {'namespace': self.registry.namespace, 'kind': 'collection', 'items': refs}

    @staticmethod
    def _largest_fields(raw, limit=3):
        """结果里占空间最大的几个字段（名字 + 字节数），供告警直接点名。"""
        import numpy as np
        if not isinstance(raw, dict):
            return []
        sizes = []
        for key, value in raw.items():
            try:
                nbytes = int(getattr(value, 'nbytes', 0))
                if not nbytes and isinstance(value, (list, tuple)):
                    nbytes = int(np.asarray(value).nbytes)
            except (TypeError, ValueError):
                continue
            if nbytes:
                sizes.append((str(key), nbytes))
        sizes.sort(key=lambda item: -item[1])
        return sizes[:int(limit)]

    def store_artifact(self, run, raw, *, input_ref=None):
        data = pickle.dumps((run.get('labels'), raw), protocol=4)
        return self.artifacts.put(data, kind='el_result', name=str(run.get('method') or ''),
                                  input_ref=input_ref)

    def load_artifact(self, aid):
        return self.registry.read(self.registry.reference('el_artifact', aid))


def bind_results(software):
    el = ElResults(software)
    results, cards = el.registry, el.cards
    artifacts = ArtifactResultProvider(el.artifacts)

    def describe_card(ref):
        run_id = ref['id']
        meta = cards.meta(run_id)
        return dict(id=run_id, metadata={k: meta[k] for k in (
            'run', 'input_version', 'result_version', 'preview', 'group',
            'spec_sha256', 'spec_bytes') if k in meta})

    def describe_preview(ref):
        path = cards.path(ref['id'], 'viz')
        return dict(id=ref['id'], visualization_size=path.stat().st_size)

    def spec_tool(run_id):
        """读回这次运行的**完整 spec**（重建光强/external 的唯一依据）。"""
        run_id = str(run_id or '').strip()
        if not run_id:
            raise MechaError('缺少 run_id', kind='missing_run_id')
        try:
            spec = cards.read_spec(run_id)
        except FileNotFoundError as exc:
            raise MechaError('该卡片没有保存 spec（早于 spec 存档的旧运行）',
                             kind='spec_unavailable', hint='重新跑一次即可') from exc
        meta = cards.meta(run_id)
        return {'ok': True, 'run_id': run_id, 'spec': spec,
                'sha256': meta.get('spec_sha256'), 'bytes': meta.get('spec_bytes')}

    results.register('el_artifact', describe=artifacts.describe,
                     read=lambda ref: pickle.loads(artifacts.read(ref)), verify=artifacts.verify)
    results.register('el_card', describe=describe_card, read=lambda ref: cards.read_card(ref['id']))
    results.register('el_visualization', describe=describe_preview,
                     read=lambda ref: cards.read_preview(ref['id']))

    def artifact_ref(record):
        return next((ref for ref in record['result_refs'] if ref.get('kind') == 'el_artifact'), None)

    class CardView:
        @staticmethod
        def _card_ref(record):
            return results.reference('el_card', record['run_id'])

        def describe(self, record):
            summary = results.describe(self._card_ref(record))
            view = dict(summary.get('metadata') or {})
            view.setdefault('run', {})
            status = record['status']
            created = float(record['created_at'])
            end = float(record['finished_at'] or time.time())
            prog = record['progress'] or {}
            fraction = prog.get('fraction') or 0.
            # 阶段名（含传输字节数）与结果载荷预算：卡上以前完全看不到这两件事。
            stage = str(prog.get('stage') or '').strip()
            payload_src = (cards.meta(record['run_id']).get('result') or {})
            payload = {k: payload_src[k] for k in ('result_bytes', 'result_largest', 'warnings')
                       if k in payload_src}
            return dict(view, id=record['run_id'],
                        status={'accepted':'running', 'succeeded':'completed'}.get(status, status),
                        progress=100. if status == 'succeeded' else round(100.*fraction, 1),
                        stage=stage or None,
                        result=payload,
                        createdAt=time.strftime('%H:%M:%S', time.localtime(created)),
                        # epoch 与本地时间对不上是长期痛点：同一份回执给 ISO-8601 带时区
                        createdAtISO=_iso(created),
                        finishedAtISO=(_iso(end) if record.get('finished_at') else None),
                        elapsed=f'{max(0., end-created):.1f}s',
                        reason=record['metadata'].get('reason', ''))

        def read(self, record):
            try:
                result = results.read(self._card_ref(record))
            except FileNotFoundError as exc:
                raise MechaError('领域卡片尚未发布或已不可用', kind='result_unavailable') from exc
            ref = artifact_ref(record)
            available = ref is not None and results.describe(ref)['availability'] == 'available'
            result['artifact_available'] = available
            if result['visualization'] is not None:
                result['visualization']['artifact_available'] = available
            return result

        def artifact(self, record):
            ref = artifact_ref(record)
            if ref is None:
                raise MechaError('没有原始结果引用', kind='artifact_unavailable')
            return artifacts.read(ref)

    software.runs.register_view('el_card', CardView())
    return el
