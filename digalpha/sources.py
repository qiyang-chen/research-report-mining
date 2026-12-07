"""Small bibliographic scan of a U.S. research replication registry; no market data."""

import csv
import hashlib
import io
import re
from collections import Counter
from datetime import datetime, timezone

from .network import request_bytes


REGISTRY_URL = 'https://raw.githubusercontent.com/OpenSourceAP/CrossSection/master/SignalDoc.csv'
PAPER_URL = 'https://www.federalreserve.gov/econres/feds/open-source-cross-sectional-asset-pricing.htm'
CODE_ROOT = 'https://github.com/OpenSourceAP/CrossSection/blob/master/Signals/pyCode/'


def parse_registry(payload, *, category='Price', limit=12, signals=None):
    """Select deterministic bibliography only, never published returns/t-stat ranks."""
    if len(payload) > 512 * 1024 or not isinstance(limit, int) or not 1 <= limit <= 40:
        raise ValueError('Registry limit is 512 KiB and 1..40 selected entries.')
    requested = set(signals) if signals is not None else None
    if requested is not None and (not requested or len(requested) > 40):
        raise ValueError('Request 1..40 named research signals.')
    required = {'Acronym','Cat.Signal','Authors','Year','LongDescription','Journal','Cat.Data','Cat.Economic','Sign','Signal Rep Quality'}
    reader = csv.DictReader(io.StringIO(payload.decode('utf-8-sig')))
    if not required.issubset(reader.fieldnames or []):
        raise ValueError('Research registry schema changed; no partial import.')
    rows, seen = [], set()
    for row in reader:
        if len(rows) >= 1000:
            raise ValueError('Registry unexpectedly exceeds 1000 entries.')
        name = row['Acronym']
        if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,79}', name) or name in seen:
            raise ValueError('Invalid or duplicate registry identifier.')
        seen.add(name)
        rows.append(row)
    if requested and requested - seen:
        raise ValueError('Unknown requested research signals: ' + ', '.join(sorted(requested - seen)))
    eligible = [row for row in rows if (row['Acronym'] in requested if requested is not None else row['Cat.Data'] == category)]
    if not eligible:
        raise ValueError('No matching registry entries.')
    eligible.sort(key=lambda row: row['Acronym'])
    if requested is not None:
        limit = len(requested)
    selected = []
    for row in eligible[:limit]:
        folder = {'Predictor':'Predictors', 'Placebo':'Placebos'}.get(row['Cat.Signal'])
        direction = float(row['Sign']) if row['Sign'].strip() else None
        if direction not in (-1, 1, None):
            raise ValueError('Unexpected signal direction in the registry.')
        selected.append({'id': 'osap_' + row['Acronym'], 'registry_id': row['Acronym'],
                         'name': row['LongDescription'][:180], 'authors': row['Authors'][:180],
                         'year': row['Year'], 'journal': row['Journal'],
                         'data_category': row['Cat.Data'], 'economic_category': row['Cat.Economic'],
                         'registry_category': row['Cat.Signal'], 'registry_replication_quality': row['Signal Rep Quality'],
                         'reported_direction': direction, 'source_ids': ['fed_open_asset_pricing'],
                         'code_url': CODE_ROOT + folder + '/' + row['Acronym'] + '.py' if folder else None,
                         'status': 'unreviewed_research_lead', 'formula': None,
                         'note': 'Bibliographic lead only: inspect original paper, code conventions and data availability before implementing.'})
    return {'kind': 'research_registry_scan', 'data_kind': 'research_metadata', 'source': {'id': 'fed_open_asset_pricing',
             'title': 'Open Source Cross-Sectional Asset Pricing', 'authors': 'Andrew Y. Chen; Tom Zimmermann',
             'institution': 'Federal Reserve Board research publication, United States; international coauthorship',
             'url': PAPER_URL, 'registry_url': REGISTRY_URL},
            'registry_rows': len(rows), 'category_counts': dict(sorted(Counter(r['Cat.Data'] for r in rows).items())),
            'selection': {'category': category if requested is None else None, 'signals': sorted(requested) if requested else None,
                          'limit': limit, 'order': 'identifier_alphabetical_not_performance'},
            'matching_entries': len(eligible), 'selected_entries': selected,
            'limitations': ['Metadata is a research queue, not a set of implemented or validated factors.',
                            'The host publication is U.S. research; not all underlying original papers or authors are U.S.-based.',
                            'Registry directions/replication quality describe the upstream project, not this project or future returns.',
                            'Code URLs follow the live master branch. The metadata content hash identifies the downloaded registry, not the code revision.',
                            'No stock signals, return portfolios, raw market files or upstream scripts are downloaded or executed.']}


def scan_research(*, category='Price', limit=12, signals=None):
    if not isinstance(limit, int) or not 1 <= limit <= 40:
        raise ValueError('Select 1..40 entries.')
    payload = request_bytes(REGISTRY_URL, max_bytes=512 * 1024)
    record = parse_registry(payload, category=category, limit=limit, signals=signals)
    record['retrieved_utc'] = datetime.now(timezone.utc).isoformat()
    record['metadata_bytes'] = len(payload)
    record['registry_sha256'] = hashlib.sha256(payload).hexdigest()
    record['raw_data_retained'] = False
    return record
