"""Bounded, content-addressed reuse of saved monthly research inputs, never live downloads."""

import hashlib
import json
import numbers
from pathlib import Path

import numpy as np
import pandas as pd

from .size_momentum import pack_size_inputs, size_masks
from .size_momentum_data import INPUT_COLUMNS


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate field in referenced research input: '+key)
        result[key] = value
    return result


def _nonfinite(value):
    raise ValueError('Nonfinite JSON constant in research input: '+value)


def load_size_input_report(path):
    """Validate the saved input trace only; do not select on or recompute source outcomes."""
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 2*1024**2:
        raise ValueError('Reference must be an ordinary size-momentum report at most 2 MiB.')
    with path.open('rb') as stream:
        payload = stream.read(2*1024**2+1)
    if len(payload) > 2*1024**2:
        raise ValueError('Referenced report exceeded its read bound.')
    try:
        record = json.loads(payload, object_pairs_hook=_unique, parse_constant=_nonfinite)
        if record.get('kind') != 'size_momentum_study' or record['run_id'] != path.stem:
            raise ValueError('Expected a size-momentum report whose run identifier matches its filename.')
        trace = record['input_trace']
        if set(trace) != {'months', 'columns', 'values'} or trace['columns'] != list(INPUT_COLUMNS):
            raise ValueError('Unexpected referenced monthly input schema.')
        if not 660 <= len(trace['months']) <= 2400 or len(trace['values']) != len(trace['months']):
            raise ValueError('Referenced input calendar exceeds bounds.')
        for row in trace['values']:
            if len(row) != 12 or any(isinstance(v, bool) or not isinstance(v, numbers.Real) or not np.isfinite(v) for v in row):
                raise ValueError('Referenced inputs need finite numeric rows, not implicit coercions.')
        frame = pd.DataFrame(trace['values'], index=pd.PeriodIndex(trace['months'], freq='M'), columns=INPUT_COLUMNS)
        size_masks(frame)
        _, digest = pack_size_inputs(frame)
        if digest != record['derived_input_sha256'] or (record.get('data_identity') and digest != record['data_identity']['derived_input_sha256']):
            raise ValueError('Referenced input content hash mismatch.')
    except (KeyError, TypeError, AttributeError, IndexError) as exc:
        raise ValueError('Malformed referenced size-momentum inputs.') from exc
    reference = {'kind': 'size_momentum_input_reference', 'source_report_file': path.name, 'source_run_id': record['run_id'],
        'source_report_sha256': hashlib.sha256(payload).hexdigest(), 'source_report_bytes': len(payload), 'derived_input_sha256': digest}
    return frame, reference, record.get('data_identity', {}), record.get('data_kind', 'published_portfolio_spreads')


def resolve_size_input_reference(reference, directory):
    if not isinstance(reference, dict) or reference.get('kind') != 'size_momentum_input_reference':
        raise ValueError('Expected a saved size-momentum input reference.')
    name = reference.get('source_report_file')
    if (not isinstance(name, str) or '/' in name or '\\' in name or ':' in name or Path(name).name != name
            or not name.startswith('run-') or not name.endswith('.json')):
        raise ValueError('Input reference must use a plain neighboring run JSON filename.')
    frame, actual, identity, kind = load_size_input_report(Path(directory)/name)
    if actual != reference:
        raise ValueError('Referenced source report or its input fingerprint changed.')
    return frame, identity, kind
