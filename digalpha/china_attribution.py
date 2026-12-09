"""Descriptive cross-sectional attribution of existing complete-case research."""
import hashlib
import html
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .china_amplitude import NAMES, _winsor_z, factor_scores, phase_masks
from .china_complete_case import (describe, run_complete_study, validate_complete_summary)
from .china_data import fractional_tail
from .china_gaps import common_universe
from .integrity import read_bounded_json, validate_artifact_name

MODELS = ('size_industry', 'size_industry_styles')
FIELDS = ('raw_spread', 'modeled_spread', 'residual_spread', 'size_contribution',
          'industry_contribution', 'volatility_contribution', 'past_return_contribution',
          'partial_rank_ic', 'top5_absolute_contribution_fraction')


def protocol():
    return {'id': 'cn_complete_case_attribution_v1', 'models': list(MODELS),
            'minimum_residual_degrees': 20, 'rank_tolerance': 1e-10,
            'return_model': 'OLS of current holding-period returns on intercept, winsorized standardized log size, industry dummies; second model adds past volatility20 and return20.',
            'partial_ic': 'Pearson correlation of residualized factor ranks and return ranks; controls are standardized ranks of size/styles and industry dummies.',
            'fit_scope': 'Same-month complete outcomes, explanatory in-sample association only; not a forecast or causal identification.',
            'weights': 'Original signal-time quintiles, normalized over their complete outcomes; no new grouping or survivor reranking.',
            'missing': 'Inherit the parent sample and group coverage gates; rank-deficient models or fewer than 20 residual degrees are unknown.',
            'comparisons': [['ideal', 'amplitude'], ['ideal_size_industry', 'ideal'], ['ideal_controls', 'ideal_size_industry']],
            'paired_months': 'Raw, modeled and residual differences use the same jointly available months for each candidate pair and model.',
            'interpretation': 'Modeled plus residual equals the observed conditional spread; residual is not certified alpha.',
            'selection': 'Both fixed models and all four parent candidates retained; no optimization, significance, NAV or promotion.',
            'persistence': 'Only monthly aggregates and source hashes; no stock return matrix or regression design saved.'}


def _rank(x):
    return pd.Series(x).rank(method='average').to_numpy(dtype=float)


def design(features, size, industry, model, *, ranks=False):
    if model not in MODELS:
        raise ValueError('Unknown fixed attribution model.')
    f = np.asarray(features, dtype=float); size = np.asarray(size, dtype=float); industry = np.asarray(industry, dtype=float)
    if (f.ndim != 2 or f.shape[1] != 4 or size.shape != (len(f),) or industry.shape != size.shape
            or not np.isfinite(f).all() or not np.isfinite(size).all() or (size <= 0).any()
            or not np.isfinite(industry).all() or (industry <= 0).any()):
        raise ValueError('Invalid explanatory control data.')
    def transform(x):
        if not ranks: return _winsor_z(x)
        values = _rank(x); scale = values.std()
        return (values-values.mean())/scale if scale > 1e-12 else np.zeros_like(values)
    columns = [np.ones(len(f)), transform(np.log(size))]; labels = ['intercept', 'size']
    for sector in np.unique(industry)[1:]:
        columns.append((industry == sector).astype(float)); labels.append('industry')
    if model == 'size_industry_styles':
        columns.extend([transform(f[:, 2]), transform(f[:, 3])]); labels.extend(['volatility', 'past_return'])
    return np.column_stack(columns), labels


def fit_model(features, size, industry, returns, model):
    x, labels = design(features, size, industry, model)
    rank_x, _ = design(features, size, industry, model, ranks=True)
    y = np.asarray(returns, dtype=float)
    if y.shape != (len(x),) or not np.isfinite(y).all() or (y <= -1).any():
        raise ValueError('Attribution requires complete finite return chains.')
    beta, _, rank, _ = np.linalg.lstsq(x, y, rcond=1e-10)
    rank_beta, _, rank_rank, _ = np.linalg.lstsq(rank_x, _rank(y), rcond=1e-10)
    dof = len(x)-x.shape[1]
    status = ('rank_deficient' if rank != x.shape[1] or rank_rank != rank_x.shape[1] else
              'insufficient_residual_degrees' if dof < 20 else 'fitted')
    stats = {'status': status, 'observations': len(x), 'columns': x.shape[1], 'return_design_rank': int(rank),
             'rank_design_rank': int(rank_rank), 'residual_degrees': dof, 'r_squared': None}
    if status != 'fitted': return stats, None
    fitted = x @ beta; residual = y-fitted; total = float(np.sum((y-y.mean())**2))
    stats['r_squared'] = float(1-np.sum(residual**2)/total) if total > 1e-20 else None
    return stats, {'x': x, 'labels': labels, 'beta': beta, 'fitted': fitted, 'residual': residual,
                   'rank_x': rank_x, 'rank_return_residual': _rank(y)-rank_x@rank_beta}


def partial_ic(score, fit):
    ranked = _rank(score); x = fit['rank_x']
    residual = ranked-x@np.linalg.lstsq(x, ranked, rcond=1e-10)[0]
    other = fit['rank_return_residual']
    if np.std(residual) <= 1e-10*max(1., np.std(ranked)) or np.std(other) <= 1e-10*max(1., len(ranked)):
        return None
    return float(np.corrcoef(residual, other)[0, 1])


def decompose(weights, returns, fit):
    w = np.asarray(weights, dtype=float); y = np.asarray(returns, dtype=float)
    if w.shape != y.shape or w.shape != fit['fitted'].shape or not np.isfinite(w).all() or abs(w.sum()) > 1e-10:
        raise ValueError('Attribution needs finite zero-net conditional group weights.')
    result = {'raw_spread': float(w@y), 'modeled_spread': float(w@fit['fitted']),
              'residual_spread': float(w@fit['residual'])}
    labels = np.asarray(fit['labels'])
    for label in ('size', 'industry', 'volatility', 'past_return'):
        selected = labels == label
        result[label+'_contribution'] = float(w@(fit['x'][:, selected]@fit['beta'][selected]))
    contribution = np.abs(w*y); total = float(contribution.sum())
    result['top5_absolute_contribution_fraction'] = float(np.sort(contribution)[-5:].sum()/total) if total > 1e-15 else None
    if not np.isclose(result['raw_spread'], result['modeled_spread']+result['residual_spread'], rtol=1e-10, atol=1e-12):
        raise ValueError('Attribution reconstruction failed.')
    if not np.isclose(result['modeled_spread'], sum(result[k+'_contribution'] for k in
                      ('size', 'industry', 'volatility', 'past_return')), rtol=1e-10, atol=1e-12):
        raise ValueError('Attribution component reconstruction failed.')
    return result


def read_parent(path, expected=None):
    source, payload = read_bounded_json(path)
    if source.get('kind') != 'china_complete_case_study': raise ValueError('Expected a complete-case source study.')
    validate_complete_summary(source)
    name = validate_artifact_name(Path(path).name)
    if name != source.get('run_id', '')+'.json': raise ValueError('Parent report filename differs from identity.')
    reference = {'file': name, 'sha256': hashlib.sha256(payload).hexdigest(), 'run_id': source['run_id']}
    if expected is not None and reference != expected: raise ValueError('Parent study reference changed.')
    return source, reference


def run_attribution(inputs, source, reference):
    validate_complete_summary(source)
    if source.get('kind') != 'china_complete_case_study': raise ValueError('Expected complete-case source study.')
    reproduced = run_complete_study(inputs, source['protocol']['bootstrap_repeats'])
    if any(source.get(key) != value for key, value in reproduced.items()):
        raise ValueError('Parent scientific results differ from current inputs or implementation.')
    p = protocol(); rows = []; model_rows = {m: [] for m in MODELS}
    books = {name: {model: [] for model in MODELS} for name in NAMES}
    for i, date in enumerate(inputs.dates):
        selected = np.flatnonzero(common_universe(inputs, i)); y = inputs.forward[i, selected]
        available = np.isfinite(y) & (y > -1)
        admitted = source['dates'][i]['status'] == 'complete_case_evaluated'
        rows.append({**date, 'signal_universe': len(selected), 'complete_outcomes': int(available.sum()), 'admitted': admitted})
        f = inputs.features[i, selected]; size = inputs.contexts['size'][i, selected]; industry = inputs.contexts['industry'][i, selected]
        scores = factor_scores(f, size, industry) if admitted else None
        for model in MODELS:
            stats, fit = fit_model(f[available], size[available], industry[available], y[available], model) if admitted else (
                {'status': 'parent_sample_unavailable', 'observations': int(available.sum()), 'columns': None,
                 'return_design_rank': None, 'rank_design_rank': None, 'residual_degrees': None, 'r_squared': None}, None)
            model_rows[model].append(stats)
            for name in NAMES:
                detail = dict.fromkeys(FIELDS)
                if fit is not None:
                    detail['partial_rank_ic'] = partial_ic(scores[name][available], fit)
                    if source['books'][name][i]['complete_case_spread'] is not None:
                        top = fractional_tail(np.round(scores[name], 12), .2, high=True)[available]
                        bottom = fractional_tail(np.round(scores[name], 12), .2)[available]
                        weights = top/top.sum()-bottom/bottom.sum()
                        detail.update(decompose(weights, y[available], fit))
                        if not np.isclose(detail['raw_spread'], source['books'][name][i]['complete_case_spread'], rtol=1e-10, atol=1e-12):
                            raise ValueError('Attribution changed parent group membership or outcomes.')
                books[name][model].append(detail)
    summary = {}; comparisons = {}
    for phase, mask in phase_masks(inputs.dates).items():
        idx = np.flatnonzero(mask); summary[phase] = {}; comparisons[phase] = {}
        for model in MODELS:
            summary[phase][model] = {name: {field: describe([books[name][model][i][field] for i in idx]) for field in FIELDS} for name in NAMES}
            pairs = []
            for a, b in p['comparisons']:
                joint = [i for i in idx if all(books[name][model][i]['residual_spread'] is not None for name in (a, b))]
                item = {'candidates': [a, b], 'scheduled_months': len(idx), 'joint_months': len(joint),
                        'missing_months': len(idx)-len(joint), 'joint_calendar_sha256': hashlib.sha256(json.dumps([inputs.dates[i]['signal'] for i in joint]).encode()).hexdigest()}
                for field in ('raw_spread', 'modeled_spread', 'residual_spread'):
                    item[field+'_difference'] = float(np.mean([books[a][model][i][field]-books[b][model][i][field] for i in joint])) if joint else None
                pairs.append(item)
            comparisons[phase][model] = pairs
    return {'kind': 'china_complete_case_attribution', 'data_kind': source['data_kind'], 'source': source['source'],
            'candidate_definitions': source['candidate_definitions'], 'universe': source['universe'],
            'protocol': p, 'source_reference': reference, 'parent_implementation_sha256': source.get('implementation_sha256'),
            'data_identity': inputs.identity, 'data_audit': inputs.audit, 'parent_science_reproduced': True,
            'signal_sha256': source['signal_sha256'], 'outcome_sample_sha256': source['outcome_sample_sha256'],
            'dates': rows, 'model_diagnostics': model_rows, 'books': books, 'summary': summary, 'comparisons': comparisons,
            'quality': {'status': 'descriptive_association_only', 'scheduled_months': len(rows),
                        'fitted_months': {m: sum(r['status'] == 'fitted' for r in model_rows[m]) for m in MODELS},
                        'promotion_allowed': False, 'execution_certified': False, 'causal_identification': False},
            'raw_data_retained': False, 'llm_calls': 0, 'is_new_market_validation': False,
            'limitations': ['Same-month regressions explain historical association, not causal sources or out-of-sample predictions.',
                'Complete-case selection may be nonrandom; no missing outcomes are filled and no NAV is produced.',
                'Model coefficients and contributions depend on the fixed control set; no best model is selected.',
                'The residual spread is not certified alpha, a trading return or a significance test.',
                'Existing parent scientific results were reproduced before attribution; original studies remain unchanged.']}


def validate_summary(record):
    from .china_vwap import validate_native_summary
    validate_native_summary(record.get('data_identity'), record.get('data_audit'))
    q = record.get('quality', {})
    if (record.get('protocol') != protocol() or record.get('parent_science_reproduced') is not True
            or q.get('status') != 'descriptive_association_only'
            or any(q.get(k) is not False for k in ('promotion_allowed', 'execution_certified', 'causal_identification'))
            or type(q.get('scheduled_months')) is not int or not 6 <= q['scheduled_months'] <= 240):
        raise ValueError('Invalid descriptive attribution scope.')
    ref = record.get('source_reference', {})
    if (set(ref) != {'file', 'sha256', 'run_id'} or any(not isinstance(v, str) for v in ref.values()) or len(ref['sha256']) != 64
            or any(c not in '0123456789abcdef' for c in ref['sha256']) or ref['file'] != ref['run_id']+'.json'):
        raise ValueError('Invalid attribution parent reference.')
    validate_artifact_name(ref['file'])
    if set(q.get('fitted_months', {})) != set(MODELS) or any(type(v) is not int or not 0 <= v <= q['scheduled_months'] for v in q['fitted_months'].values()):
        raise ValueError('Invalid attribution model coverage.')
    for phase in ('development', 'historical_evaluation', 'post_publication', 'all'):
        for model in MODELS:
            for name in NAMES:
                summary = record['summary'][phase][model][name]
                if set(summary) != set(FIELDS): raise ValueError('Unexpected attribution fields.')
                for s in summary.values():
                    if (set(s) != {'periods', 'observed_periods', 'missing_periods', 'mean'}
                            or any(type(s[k]) is not int or not 0 <= s[k] <= q['scheduled_months'] for k in ('periods', 'observed_periods', 'missing_periods'))
                            or s['observed_periods']+s['missing_periods'] != s['periods']
                            or (s['mean'] is None) != (s['observed_periods'] == 0)
                            or (s['mean'] is not None and (type(s['mean']) not in (float, int) or not np.isfinite(s['mean'])))):
                        raise ValueError('Invalid attribution summary.')
                    if (s['periods'] != record['summary'][phase][MODELS[0]]['amplitude']['raw_spread']['periods']
                            or (phase == 'all' and (s['periods'] != q['scheduled_months'] or s['observed_periods'] > q['fitted_months'][model]))):
                        raise ValueError('Attribution summary calendar differs from coverage.')
                shared = ('raw_spread', 'modeled_spread', 'residual_spread', 'size_contribution',
                          'industry_contribution', 'volatility_contribution', 'past_return_contribution')
                if any(summary[k]['observed_periods'] != summary['raw_spread']['observed_periods'] for k in shared):
                    raise ValueError('Attribution components use different months.')
                if summary['raw_spread']['mean'] is not None:
                    if (not np.isclose(summary['raw_spread']['mean'], summary['modeled_spread']['mean']+summary['residual_spread']['mean'], rtol=1e-10, atol=1e-12)
                            or not np.isclose(summary['modeled_spread']['mean'], sum(summary[k]['mean'] for k in shared[3:]), rtol=1e-10, atol=1e-12)):
                        raise ValueError('Attribution summary does not reconcile.')
                for key, low, high in (('partial_rank_ic', -1, 1), ('top5_absolute_contribution_fraction', 0, 1)):
                    mean = summary[key]['mean']
                    if mean is not None and not low-1e-12 <= mean <= high+1e-12:
                        raise ValueError('Invalid bounded diagnostic statistic.')
    if sum(record['summary'][phase][MODELS[0]]['amplitude']['raw_spread']['periods'] for phase in
           ('development', 'historical_evaluation', 'post_publication')) != q['scheduled_months']:
        raise ValueError('Attribution phases do not partition the schedule.')


def render_attribution(record):
    esc = html.escape
    def fmt(v): return '不可估计' if v is None else format(v, '.5f')
    parts = ['<h2>中国因子：完整样本收益差诊断</h2><p>当期横截面解释模型，描述相关性；残差不是可交易 alpha。先完整复核原实验，再分解同一组别的收益差。</p>']
    for phase, title in (('development', '开发期'), ('historical_evaluation', '历史评价期'), ('post_publication', '研报发表后历史')):
        for model in MODELS:
            parts.append('<h3>'+title+' · '+esc(model)+'</h3><div class="scroll"><table><tr><th>版本</th><th>组差有效／计划月份</th><th>原组差</th><th>模型相关部分</th><th>残差部分</th><th>控制后 Rank IC（有效月份）</th><th>前五只绝对贡献占比</th></tr>')
            for name, s in record['summary'][phase][model].items():
                cells = [name, str(s['raw_spread']['observed_periods'])+'/'+str(s['raw_spread']['periods'])]
                cells += [fmt(s[k]['mean']) for k in ('raw_spread', 'modeled_spread', 'residual_spread')]
                cells += [fmt(s['partial_rank_ic']['mean'])+' ('+str(s['partial_rank_ic']['observed_periods'])+')', fmt(s['top5_absolute_contribution_fraction']['mean'])]
                parts.append('<tr>'+''.join('<td>'+esc(c)+'</td>' for c in cells)+'</tr>')
            parts.append('</table></div><details><summary>模型相关部分的分项（相同组差月份）</summary><table><tr><th>版本</th><th>市值</th><th>行业</th><th>过去波动</th><th>过去收益</th></tr>')
            for name, s in record['summary'][phase][model].items():
                cells = [name]+[fmt(s[k+'_contribution']['mean']) for k in ('size', 'industry', 'volatility', 'past_return')]
                parts.append('<tr>'+''.join('<td>'+esc(c)+'</td>' for c in cells)+'</tr>')
            parts.append('</table></details>')
    for title, key in (('同月成对比较', 'comparisons'), ('模型覆盖', 'model_diagnostics'), ('固定规则', 'protocol'), ('解释范围', 'limitations')):
        parts.append('<details><summary>'+title+'</summary><pre>'+esc(json.dumps(record[key], ensure_ascii=False, indent=2))+'</pre></details>')
    return ''.join(parts)


def command(report_path, qlib_zip, context_root, store_root, *, replay=False):
    import platform
    from . import __version__
    from .china_vwap import load_native_inputs
    from .integrity import implementation_digest
    from .report import save_report
    from .storage import BoundedStore
    runtime = {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__}
    code = implementation_digest(); path = Path(report_path)
    old = None
    if replay:
        old, _ = read_bounded_json(path)
        if old.get('kind') != 'china_complete_case_attribution': raise ValueError('Expected attribution report.')
        validate_summary(old)
        if old.get('implementation_sha256') != code or old.get('runtime') != runtime:
            raise ValueError('Attribution implementation or runtime changed.')
        parent_path = path.parent / validate_artifact_name(old['source_reference']['file'])
        source, reference = read_parent(parent_path, old['source_reference'])
    else:
        parent_path = path
        if parent_path.resolve().parent != Path(store_root).resolve():
            raise ValueError('Keep the parent and attribution in the same bounded research store.')
        source, reference = read_parent(parent_path)
    if source.get('universe') not in {'csi300', 'csi500'}: raise ValueError('Unknown parent universe.')
    inputs = load_native_inputs(qlib_zip, context_root, source['universe'])
    record = run_attribution(inputs, source, reference); validate_summary(record)
    read_parent(parent_path, reference)
    if implementation_digest() != code: raise ValueError('Implementation changed during attribution.')
    if old is not None:
        if any(old.get(key) != value for key, value in record.items()):
            raise ValueError('Attribution numerical replay differs from saved report.')
        return {'status': 'matched', 'parent_science_reproduced': True, 'signal_sha256': record['signal_sha256'],
                'network_calls': 0, 'raw_data_copied_bytes': 0}
    record.update(engine_version=__version__, implementation_sha256=code, runtime=runtime)
    saved = save_report(BoundedStore(Path(store_root)), record)
    return {'saved': saved, 'quality': record['quality'], 'summary': record['summary']['post_publication']}
