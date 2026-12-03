"""Reuse the time-independent TN bound projector across runs."""
from contextlib import suppress
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np

from src.core.field_build import coupling_matrix
from src.core.run_model import _json_number
from src.core.source_fingerprint import BASELINE


_ROOT = Path(__file__).resolve().parents[3] / 'runtime' / 'tn-bound-modes'
_MAX_BYTES = 2 * 1024**3


class BoundModeCache:
    def __init__(self, trap, energies, grid, options, bound, labels, initial):
        spacing = [float(grid['d' + axis]) for axis in 'xyz']
        targets = (list(np.flatnonzero(initial)) if bound.get('state_labels') is None
                   else None)
        description = ('tn-bound-cores', float(trap['omega_L_mhz']), trap.get('space'),
                       trap['label'], float(grid['kinetic_coefficient']), spacing,
                       options, bound, labels, targets)
        digest = hashlib.sha256(BASELINE.encode())
        digest.update(json.dumps(description, sort_keys=True, default=_json_number).encode())
        for values in (coupling_matrix(trap), energies, *(grid[a] for a in 'xyz')):
            array = np.ascontiguousarray(values)
            digest.update(repr((array.dtype.str, array.shape)).encode())
            digest.update(array.tobytes())
        self.path = _ROOT / (digest.hexdigest() + '.npz')
        self.hits = 0
        self.saved = 0

    def load(self):
        try:
            with np.load(self.path, allow_pickle=False) as data:
                return {name: data[name] for name in data.files}
        except (OSError, ValueError, KeyError, EOFError, BadZipFile):
            return None

    def save(self, basis, energies, reports):
        if basis.nbytes + energies.nbytes >= _MAX_BYTES:
            return
        path = self.path
        temporary = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=path.parent, suffix='.tmp', delete=False) as out:
                temporary = Path(out.name)
                np.savez(out, **basis.serialize(energies, reports))
            os.replace(temporary, path)
            self.saved += 1
            self._trim(path)
        except OSError:
            pass
        finally:
            if temporary is not None:
                with suppress(OSError):
                    temporary.unlink(missing_ok=True)

    @staticmethod
    def _trim(newest):
        total = newest.stat().st_size
        entries = [(file.stat(), file) for file in newest.parent.glob('*.npz') if file != newest]
        for info, file in sorted(entries, key=lambda entry: entry[0].st_mtime, reverse=True):
            total += info.st_size
            if total > _MAX_BYTES:
                file.unlink(missing_ok=True)
