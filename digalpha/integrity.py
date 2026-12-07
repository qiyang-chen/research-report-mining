"""Portable managed names and bounded strict JSON for research artifacts."""
import json
import math
from pathlib import Path
import re


def implementation_digest():
    """Hash packaged implementation without importing the numerical stack."""
    import hashlib
    digest=hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob('*.py')):
        digest.update(path.name.encode()); digest.update(path.read_bytes())
    return digest.hexdigest()


def validate_artifact_name(name):
    if (not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,179}', name)
            or name.endswith('.') or name.split('.')[0].upper() in
            {'CON', 'PRN', 'AUX', 'NUL', *(f'COM{i}' for i in range(10)), *(f'LPT{i}' for i in range(10))}):
        raise ValueError('Artifact name must be a portable plain filename, without paths or Windows device names.')
    return name


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate JSON field: '+key)
        result[key] = value
    return result


def _nonfinite(value):
    raise ValueError('Nonfinite JSON numeric value: '+value)


def _finite_float(value):
    result = float(value)
    if not math.isfinite(result):
        _nonfinite(value)
    return result


def strict_json_loads(payload):
    return json.loads(payload, object_pairs_hook=_unique, parse_constant=_nonfinite, parse_float=_finite_float)


def read_bounded_json(path, *, maximum=2*1024**2):
    path = Path(path)
    if type(maximum) is not int or not 1 <= maximum <= 2*1024**2:
        raise ValueError('Invalid JSON read limit.')
    if path.is_symlink() or not path.is_file():
        raise ValueError('Expected an ordinary bounded JSON file, not a symlink.')
    limit_message = 'JSON input exceeds the 2 MiB report limit.' if maximum == 2*1024**2 else f'JSON input exceeds its {maximum}-byte limit.'
    if path.stat().st_size > maximum:
        raise ValueError(limit_message)
    with path.open('rb') as stream:
        payload = stream.read(maximum+1)
    if len(payload) > maximum:
        raise ValueError(limit_message)
    record = strict_json_loads(payload)
    if not isinstance(record, dict):
        raise ValueError('Research JSON must have an object root.')
    return record, payload
