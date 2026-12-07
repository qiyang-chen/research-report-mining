"""Bounded immutable neighboring-report references; no network or implicit copies."""

import hashlib
import json
import math
from pathlib import Path
import re

from .study_inputs import _unique, _nonfinite
from .integrity import strict_json_loads

RUN_FILE = r'run-\d{8}T\d{6}Z-[a-f0-9]{8}\.json'


def _finite_float(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError('Nonfinite numeric value in referenced report.')
    return value


def read_report_reference(path, kind, maximum=2*1024**2):
    path = Path(path)
    if not re.fullmatch(RUN_FILE, path.name) or path.is_symlink() or not path.is_file() or path.stat().st_size > maximum:
        raise ValueError('Expected an ordinary bounded run report with its original filename.')
    with path.open('rb') as stream:
        payload = stream.read(maximum+1)
    if len(payload) > maximum:
        raise ValueError('Referenced report grew beyond its size bound.')
    record = strict_json_loads(payload)
    if not isinstance(record, dict) or record.get('kind') != kind or record.get('run_id') != path.stem:
        raise ValueError('Referenced report kind or run identifier mismatch.')
    return record, {'file': path.name, 'bytes': len(payload), 'sha256': hashlib.sha256(payload).hexdigest()}


def resolve_report_reference(reference, directory, kind, maximum=2*1024**2):
    if (not isinstance(reference, dict) or set(reference) != {'file', 'bytes', 'sha256'}
        or not isinstance(reference['file'], str) or not re.fullmatch(RUN_FILE, reference['file'])
        or type(reference['bytes']) is not int or not 0 < reference['bytes'] <= maximum
        or not isinstance(reference['sha256'], str) or not re.fullmatch('[0-9a-f]{64}', reference['sha256'])):
        raise ValueError('Invalid bounded neighboring-report reference.')
    record, actual = read_report_reference(Path(directory)/reference['file'], kind, maximum)
    if actual != reference:
        raise ValueError('Referenced report content mismatch.')
    return record
