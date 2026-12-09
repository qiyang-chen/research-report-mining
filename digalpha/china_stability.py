"""Bounded, report-only stability diagnostics; no market-data reload or fitting."""
from datetime import date
import hashlib
import html
import json
import math
from pathlib import Path
import statistics

from .china_amplitude import NAMES, phase_masks
from .china_attribution import MODELS, FIELDS, protocol as attribution_protocol, read_parent, validate_summary
from .integrity import read_bounded_json, validate_artifact_name

METRICS = ('raw_difference', 'size_industry_residual_difference', 'style_residual_difference')
PHASES = ('development', 'historical_evaluation', 'post_publication', 'all')
EPSILON = 1e-12


def protocol():
    return {'id': 'cn_report_only_stability_v1', 'comparisons': attribution_protocol()['comparisons'],
            'metrics': list(METRICS), 'sign_tolerance': EPSILON,
            'aggregate_tolerance': {'relative': 1e-10, 'absolute': 1e-12},
            'calendar': 'All planned signal months remain visible; annual groups use signal year, including labeled partial years.',
            'joint_sample': 'Both candidates and both control models must have decomposable outcomes in a month; all three differences share this calendar.',
            'stress': 'Omit each observed signal year, the earliest best/worst month, and the three largest absolute months including all cutoff ties.',
            'ties': 'Best/worst value ties use earliest signal date; absolute-cutoff ties are all removed, even if this removes more than three months.',
            'interpretation': 'Descriptive sensitivity of already observed conditional results; omissions never alter the parent study or select a trading rule.',
            'inference': 'No significance, confidence interval, portfolio NAV, model selection or promotion.',
            'input_verification': 'Check monthly shapes, calendar, source bindings, component identities and independently recomputed aggregates; do not reverify market prices or refit OLS.',
            'persistence': 'Source hashes and compact sensitivity summaries only; reuse existing monthly reports.'}


def _mean(values):
    return math.fsum(values)/len(values) if values else None


def _sign(value):
    return 0 if abs(value) <= EPSILON else (1 if value > 0 else -1)


def _numeric(value, *, nullable=True):
    if value is None and nullable: return
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError('Monthly evidence must contain finite numbers or explicit nulls.')


def _equal(actual, expected):
    """Tolerant only for real arithmetic; keys, dates and count types stay exact."""
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected): raise ValueError('Aggregate fields differ.')
        return sum(_equal(actual[k], v) for k, v in expected.items())
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected): raise ValueError('Aggregate length differs.')
        return sum(_equal(a, b) for a, b in zip(actual, expected))
    if type(expected) is float:
        _numeric(actual, nullable=False)
        if not math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12): raise ValueError('Aggregate value differs.')
    elif type(actual) != type(expected) or actual != expected:
        raise ValueError('Aggregate value or type differs.')
    return 1


def _describe(values):
    available = [float(v) for v in values if v is not None]
    return {'periods': len(values), 'observed_periods': len(available),
            'missing_periods': len(values)-len(available), 'mean': _mean(available)}


def validate_monthly(source, parent):
    """Verify saved arithmetic, not the unavailable underlying stock matrices."""
    n = source['quality']['scheduled_months']
    if len(source['dates']) != n or len(parent['dates']) != n or set(source['books']) != set(NAMES):
        raise ValueError('Invalid monthly evidence dimensions.')
    ordinal = None
    for i, row in enumerate(source['dates']):
        expected = {k: parent['dates'][i][k] for k in ('signal', 'entry', 'exit')}
        expected.update(signal_universe=parent['dates'][i]['signal_universe'], complete_outcomes=parent['dates'][i]['complete_outcomes'],
                        admitted=parent['dates'][i]['status'] == 'complete_case_evaluated')
        _equal(row, expected)
        signal, entry, end = [date.fromisoformat(row[k]) for k in ('signal', 'entry', 'exit')]
        current = signal.year*12+signal.month
        if (not signal < entry < end or (ordinal is not None and current != ordinal+1)
                or (i and source['dates'][i-1]['exit'] != row['entry'])):
            raise ValueError('Monthly evidence calendar is not consecutive.')
        ordinal = current
    for model in MODELS:
        stats = source['model_diagnostics'][model]
        if len(stats) != n: raise ValueError('Invalid model coverage length.')
        if sum(s['status'] == 'fitted' for s in stats) != source['quality']['fitted_months'][model]:
            raise ValueError('Model coverage differs from monthly status.')
        for i, s in enumerate(stats):
            if type(s['observations']) is not int or s['observations'] != source['dates'][i]['complete_outcomes']:
                raise ValueError('Model sample count differs from parent.')
            status = s['status']
            if not source['dates'][i]['admitted']:
                if status != 'parent_sample_unavailable': raise ValueError('Unavailable parent entered a model.')
            elif status not in {'fitted', 'rank_deficient', 'insufficient_residual_degrees'}:
                raise ValueError('Invalid saved model status.')
            if status != 'fitted' and s['r_squared'] is not None:
                raise ValueError('Unavailable model gained fit quality.')
            if status == 'fitted':
                if (any(type(s[k]) is not int for k in ('columns', 'return_design_rank', 'rank_design_rank', 'residual_degrees'))
                        or not 1 <= s['columns'] <= 2004 or s['return_design_rank'] != s['columns']
                        or s['rank_design_rank'] != s['columns'] or s['residual_degrees'] != s['observations']-s['columns']
                        or s['residual_degrees'] < 20):
                    raise ValueError('Invalid fitted model degrees or ranks.')
            _numeric(s['r_squared'])
            if s['r_squared'] is not None and not -1e-10 <= s['r_squared'] <= 1+1e-10:
                raise ValueError('Invalid fitted R squared.')
    for name in NAMES:
        if set(source['books'][name]) != set(MODELS) or len(parent['books'][name]) != n:
            raise ValueError('Invalid candidate model dimensions.')
        for model in MODELS:
            book = source['books'][name][model]
            if len(book) != n: raise ValueError('Monthly book length differs.')
            for i, row in enumerate(book):
                if set(row) != set(FIELDS): raise ValueError('Unexpected monthly fields.')
                for value in row.values(): _numeric(value)
                fitted = source['model_diagnostics'][model][i]['status'] == 'fitted'
                raw = parent['books'][name][i]['complete_case_spread'] if fitted else None
                _equal(row['raw_spread'], raw)
                components = FIELDS[:7]
                if raw is None:
                    if any(row[k] is not None for k in (*components, 'top5_absolute_contribution_fraction')):
                        raise ValueError('Unknown parent spread gained numeric contributions.')
                else:
                    if any(row[k] is None for k in components): raise ValueError('Incomplete contribution identity.')
                    _equal(row['raw_spread'], float(row['modeled_spread']+row['residual_spread']))
                    _equal(row['modeled_spread'], float(math.fsum(row[k] for k in components[3:])))
                if not fitted and any(v is not None for v in row.values()): raise ValueError('Unavailable model gained diagnostics.')
                for key, low, high in (('partial_rank_ic', -1, 1), ('top5_absolute_contribution_fraction', 0, 1)):
                    if row[key] is not None and not low-1e-12 <= row[key] <= high+1e-12: raise ValueError('Invalid diagnostic bound.')
    expected_summary = {}; expected_pairs = {}
    for phase, mask in phase_masks(source['dates']).items():
        indices = [i for i, use in enumerate(mask) if use]; expected_summary[phase] = {}; expected_pairs[phase] = {}
        for model in MODELS:
            expected_summary[phase][model] = {name: {k: _describe([source['books'][name][model][i][k] for i in indices]) for k in FIELDS} for name in NAMES}
            pairs = []
            for a, b in attribution_protocol()['comparisons']:
                joint = [i for i in indices if all(source['books'][name][model][i]['residual_spread'] is not None for name in (a, b))]
                item = {'candidates': [a, b], 'scheduled_months': len(indices), 'joint_months': len(joint),
                        'missing_months': len(indices)-len(joint),
                        'joint_calendar_sha256': hashlib.sha256(json.dumps([source['dates'][i]['signal'] for i in joint]).encode()).hexdigest()}
                for k in ('raw_spread', 'modeled_spread', 'residual_spread'):
                    item[k+'_difference'] = _mean([source['books'][a][model][i][k]-source['books'][b][model][i][k] for i in joint])
                pairs.append(item)
            expected_pairs[phase][model] = pairs
    checked = _equal(source['summary'], expected_summary)+_equal(source['comparisons'], expected_pairs)
    return {'monthly_book_rows_checked': n*len(NAMES)*len(MODELS), 'aggregate_fields_checked': checked,
            'market_prices_reverified': False, 'regression_models_refitted': False}


def read_sources(path, expected=None):
    source, payload = read_bounded_json(path)
    try:
        if source.get('kind') != 'china_complete_case_attribution': raise ValueError('Expected attribution report.')
        validate_summary(source)
        name = validate_artifact_name(Path(path).name)
        if name != source.get('run_id', '')+'.json': raise ValueError('Attribution filename differs from identity.')
        reference = {'file': name, 'run_id': source['run_id'], 'sha256': hashlib.sha256(payload).hexdigest()}
        if expected is not None and reference != expected: raise ValueError('Attribution source reference changed.')
        parent_path = Path(path).parent/validate_artifact_name(source['source_reference']['file'])
        parent, parent_ref = read_parent(parent_path, source['source_reference'])
        if any(source.get(k) != parent.get(k) for k in ('source', 'universe', 'candidate_definitions', 'data_identity', 'signal_sha256', 'outcome_sample_sha256')):
            raise ValueError('Attribution differs from its complete-case parent.')
        audit = validate_monthly(source, parent)
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError) as exc:
        raise ValueError('Malformed saved monthly attribution evidence.') from exc
    audit.update(source_report_bytes=len(payload)+parent_path.stat().st_size, source_report_count=2,
                 market_data_files_opened=0, market_data_bytes_read=0)
    return source, reference, parent_ref, audit


def series_stability(planned, observed, values):
    """Summaries and omissions keep date labels and never replace missing months."""
    if (len(observed) != len(values) or observed != sorted(set(observed)) or planned != sorted(set(planned))
            or not set(observed) <= set(planned) or len(planned) > 240):
        raise ValueError('Invalid stability calendar or sample.')
    for v in values: _numeric(v, nullable=False)
    for label in planned: date.fromisoformat(label)
    values = [float(v) for v in values]; mean = _mean(values)
    n = len(values); signs = [_sign(v) for v in values]
    def omission(removed):
        remaining = [v for i, v in enumerate(values) if i not in removed]
        return {'removed_months': [observed[i] for i in sorted(removed)], 'remaining_months': len(remaining), 'mean': _mean(remaining)}
    best = {max(range(n), key=lambda i: values[i])} if n else set()
    worst = {min(range(n), key=lambda i: values[i])} if n else set()
    cutoff = sorted((abs(v) for v in values), reverse=True)[min(3, n)-1] if n else None
    absolute = {i for i, v in enumerate(values) if abs(v) >= cutoff} if n else set()
    total = math.fsum(abs(v) for v in values)
    annual = []
    for year in sorted({d[:4] for d in planned}):
        ids = [i for i, d in enumerate(observed) if d[:4] == year]; years_values = [values[i] for i in ids]
        year_planned = sum(d[:4] == year for d in planned)
        other = [v for i, v in enumerate(values) if i not in ids]
        annual.append({'signal_year': year, 'planned_months': year_planned, 'observed_months': len(ids),
                       'partial_calendar_year': year_planned < 12, 'mean': _mean(years_values),
                       'positive_months': sum(_sign(v) > 0 for v in years_values),
                       'leave_year_out_months': len(other), 'leave_year_out_mean': _mean(other) if ids else None})
    return {'planned_months': len(planned), 'observed_months': n, 'missing_months': len(planned)-n,
            'mean': mean, 'median': float(statistics.median(values)) if n else None,
            'positive_months': signs.count(1), 'negative_months': signs.count(-1), 'zero_months': signs.count(0),
            'positive_fraction': signs.count(1)/n if n else None, 'annual': annual,
            'omit_best_month': omission(best), 'omit_worst_month': omission(worst),
            'omit_top3_absolute_months_including_ties': omission(absolute),
            'top3_absolute_contribution_fraction': math.fsum(abs(values[i]) for i in absolute)/total if total else None}


def run_stability(source, reference, parent_reference, input_audit):
    result = {}
    for phase, mask in phase_masks(source['dates']).items():
        indices = [i for i, use in enumerate(mask) if use]; planned = [source['dates'][i]['signal'] for i in indices]
        pairs = []
        for a, b in protocol()['comparisons']:
            joint = [i for i in indices if all(source['books'][name][model][i]['residual_spread'] is not None for name in (a, b) for model in MODELS)]
            observed = [source['dates'][i]['signal'] for i in joint]; series = {}
            for key, field, model in ((METRICS[0], 'raw_spread', MODELS[0]), (METRICS[1], 'residual_spread', MODELS[0]), (METRICS[2], 'residual_spread', MODELS[1])):
                series[key] = [source['books'][a][model][i][field]-source['books'][b][model][i][field] for i in joint]
            left, right = series[METRICS[1]], series[METRICS[2]]
            pairs.append({'candidates': [a, b], 'planned_months': len(planned), 'joint_months': len(joint),
                          'missing_months': len(planned)-len(joint), 'joint_calendar_sha256': hashlib.sha256(json.dumps(observed).encode()).hexdigest(),
                          'metrics': {k: series_stability(planned, observed, values) for k, values in series.items()},
                          'model_direction_conflict_months': sum(_sign(x)*_sign(y) < 0 for x, y in zip(left, right)),
                          'model_mean_direction_conflict': _sign(_mean(left))*_sign(_mean(right)) < 0 if joint else None})
        result[phase] = pairs
    return {'kind': 'china_factor_stability_audit', 'data_kind': source['data_kind'], 'source': source['source'],
            'universe': source['universe'], 'candidate_definitions': source['candidate_definitions'],
            'data_identity': source['data_identity'], 'data_audit': source['data_audit'],
            'source_reference': reference, 'complete_source_reference': parent_reference,
            'signal_sha256': source['signal_sha256'], 'outcome_sample_sha256': source['outcome_sample_sha256'],
            'protocol': protocol(), 'input_audit': input_audit, 'summary': result,
            'quality': {'status': 'descriptive_stability_only', 'promotion_allowed': False,
                        'execution_certified': False, 'new_market_validation': False},
            'llm_calls': 0, 'raw_data_retained': False, 'is_new_market_validation': False,
            'limitations': ['Omission checks are retrospective sensitivity analyses, not tradable filters or independent validation.',
                           'Conditional missingness and in-sample attribution limitations remain; no significance or confidence claims.',
                           'Annual groups use signal year and retain partial years with their actual observation counts.',
                           'Market prices and regressions are not recomputed; only bound source reports and saved arithmetic are checked.']}


def validate_result(record):
    try:
        _validate_result(record)
    except (KeyError, TypeError, IndexError, AttributeError) as exc:
        raise ValueError('Malformed stability research evidence.') from exc


def _validate_result(record):
    if (record.get('protocol') != protocol() or record.get('quality') != {'status': 'descriptive_stability_only',
            'promotion_allowed': False, 'execution_certified': False, 'new_market_validation': False}
            or set(record.get('summary', {})) != set(PHASES)):
        raise ValueError('Invalid stability research scope.')
    for ref in (record['source_reference'], record['complete_source_reference']):
        if (set(ref) != {'file', 'run_id', 'sha256'} or any(not isinstance(v, str) for v in ref.values())
                or ref['file'] != ref['run_id']+'.json' or len(ref['sha256']) != 64 or any(c not in '0123456789abcdef' for c in ref['sha256'])):
            raise ValueError('Invalid stability source reference.')
        validate_artifact_name(ref['file'])
    for phase in PHASES:
        rows = record['summary'][phase]
        if len(rows) != 3: raise ValueError('All fixed candidate comparisons are required.')
        for pair, expected in zip(rows, protocol()['comparisons']):
            if (pair['candidates'] != expected or set(pair['metrics']) != set(METRICS)
                    or any(type(pair[k]) is not int or not 0 <= pair[k] <= 240 for k in ('planned_months', 'joint_months', 'missing_months'))
                    or pair['joint_months']+pair['missing_months'] != pair['planned_months']):
                raise ValueError('Invalid joint stability sample.')
            for metric in pair['metrics'].values():
                if (metric['planned_months'] != pair['planned_months'] or metric['observed_months'] != pair['joint_months']
                        or metric['missing_months'] != pair['missing_months']):
                    raise ValueError('Stability metrics use different sample counts.')


def verify_bound_result(record, root):
    validate_result(record)
    source, reference, parent_ref, audit = read_sources(Path(root)/record['source_reference']['file'], record['source_reference'])
    rebuilt = run_stability(source, reference, parent_ref, audit)
    for key, value in rebuilt.items(): _equal(record.get(key), value)
    return rebuilt


def command(report_path, store_root, *, replay=False):
    import platform
    import numpy as np
    import pandas as pd
    from . import __version__
    from .integrity import implementation_digest
    from .report import save_report
    from .storage import BoundedStore
    code = implementation_digest(); path = Path(report_path)
    runtime = {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__}
    if replay:
        old, _ = read_bounded_json(path)
        if old.get('kind') != 'china_factor_stability_audit' or old.get('implementation_sha256') != code or old.get('runtime') != runtime:
            raise ValueError('Stability kind, implementation or runtime differs.')
        record = verify_bound_result(old, path.parent)
    else:
        if path.resolve().parent != Path(store_root).resolve(): raise ValueError('Keep the source and audit in the same research store.')
        source, reference, parent_ref, audit = read_sources(path)
        record = run_stability(source, reference, parent_ref, audit); validate_result(record)
    # Recheck both source files before publication; no market files are opened.
    source_path = path.parent/record['source_reference']['file'] if replay else path
    _, _, check_parent, _ = read_sources(source_path, record['source_reference'])
    if check_parent != record['complete_source_reference'] or implementation_digest() != code:
        raise ValueError('Stability sources or implementation changed during evaluation.')
    if replay: return {'status': 'matched', 'market_data_files_opened': 0, 'network_calls': 0}
    record.update(engine_version=__version__, implementation_sha256=code, runtime=runtime)
    saved = save_report(BoundedStore(Path(store_root)), record)
    return {'saved': saved, 'input_audit': record['input_audit'], 'summary': record['summary']['post_publication']}


def render_stability(record):
    esc = html.escape
    def fmt(v): return '不可估计' if v is None else format(v*10000, '.2f')
    parts = ['<h2>因子改良稳定性检查</h2><p>复用既有月度结果，原始组差和两套模型残差使用相同月份。数值单位为基点；这是历史敏感性检查，不是交易净值或独立验证。</p>']
    labels = dict(zip(METRICS, ('原组差之差', '市值／行业残差之差', '加入风格后的残差之差')))
    for phase, title in (('development', '开发期'), ('historical_evaluation', '历史评价期'), ('post_publication', '研报发表后历史')):
        parts.append('<h3>'+title+'</h3>')
        for pair in record['summary'][phase]:
            parts.append('<h4>'+esc(' − '.join(pair['candidates']))+'：'+str(pair['joint_months'])+'/'+str(pair['planned_months'])+' 个月</h4><table><tr><th>指标</th><th>均值</th><th>中位数</th><th>去掉最佳月</th><th>去掉绝对值前三月及并列</th><th>正月份／有效月份</th></tr>')
            for key, m in pair['metrics'].items():
                cells = [labels[key], fmt(m['mean']), fmt(m['median']), fmt(m['omit_best_month']['mean']),
                         fmt(m['omit_top3_absolute_months_including_ties']['mean']), str(m['positive_months'])+'/'+str(m['observed_months'])]
                parts.append('<tr>'+''.join('<td>'+esc(c)+'</td>' for c in cells)+'</tr>')
            parts.append('</table><p>两套模型月度残差差异方向相反：'+str(pair['model_direction_conflict_months'])+' 个月。</p>')
            parts.append('<details><summary>分年与逐年剔除（按信号年份；基点）</summary><table><tr><th>指标</th><th>年份</th><th>有效／计划月数</th><th>当年均值</th><th>剔除该年后的均值</th><th>剩余月数</th></tr>')
            for key, m in pair['metrics'].items():
                for row in m['annual']:
                    cells = [labels[key], row['signal_year']+('（部分年份）' if row['partial_calendar_year'] else ''),
                             str(row['observed_months'])+'/'+str(row['planned_months']), fmt(row['mean']), fmt(row['leave_year_out_mean']), str(row['leave_year_out_months'])]
                    parts.append('<tr>'+''.join('<td>'+esc(c)+'</td>' for c in cells)+'</tr>')
            parts.append('</table></details>')
    for title, key in (('固定规则', 'protocol'), ('输入复核范围', 'input_audit'), ('解释范围', 'limitations')):
        parts.append('<details><summary>'+title+'</summary><pre>'+esc(json.dumps(record[key], ensure_ascii=False, indent=2))+'</pre></details>')
    return ''.join(parts)
