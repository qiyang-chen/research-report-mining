"""Conditional factor evaluation on complete local VWAP chains, not a portfolio."""
import hashlib
import html
import json

import numpy as np

from .china_amplitude import NAMES, factor_scores, phase_masks, rank_correlation
from .china_data import fractional_tail
from .china_gaps import common_universe
from .china_vwap import (definitions as native_definitions, protocol as native_protocol,
                         run_native_study, validate_native_summary)

CONTRACT = 'cn_native_vwap_complete_case_v1'
METRICS = ('rank_ic', 'top_complete_case_return', 'bottom_complete_case_return',
           'complete_case_spread', 'top_minus_complete_case_universe')
DIAGNOSTICS = ('size_rank_correlation', 'volatility_rank_correlation', 'reversal_rank_correlation',
               'amplitude_rank_correlation', 'entry_blocked_target_weight',
               'exit_blocked_target_weight', 'top_log_size_minus_universe')


def protocol(repeats=999):
    p = native_protocol(repeats)
    p.update(id=CONTRACT,
        evaluation='Retrospective complete-case association; never an investable universe or NAV.',
        signal_universe='Fit controls, scores and quintile weights on past-only eligible data before inspecting outcomes.',
        missing_outcomes='Keep each incomplete stock-month unknown; evaluate complete chains without invalidating other stocks or filling returns.',
        minimum_outcome_count=40, minimum_outcome_fraction=.8,
        minimum_group_count=5, minimum_group_weight=.8,
        groups='Keep original fractional quintile membership; normalize observed weights only for conditional means, never rerank survivors.',
        restrictions='Signal-day restriction=0; entry/exit flags disclosed, never used to select future outcomes.',
        costs_bps_per_side=[], cost_basis='Not applicable to conditional sample statistics.',
        inference='Descriptive monthly means and paired differences only; no significance or promotion from selected outcomes.',
        execution='No NAV, turnover, cost-adjusted performance or actual-fill claim.',
        loopera_adaptation='Use original forward adjusted morning VWAP returns; monthly compounding, not loopera five-day summed excess-return IC or weekly group settlement.')
    return p


def definitions():
    result = native_definitions()
    for name, spec in result.items():
        spec['id'] = 'cn.vwap.complete_case.' + name
        spec['evaluation'] = 'Complete-chain conditional statistics; signal and original group membership remain past-only.'
    return result


def describe(values):
    observed = [float(v) for v in values if v is not None]
    return {'periods': len(values), 'observed_periods': len(observed),
            'missing_periods': len(values)-len(observed),
            'mean': float(np.mean(observed)) if observed else None}


def group_observation(weights, returns, available, p, admitted):
    """Selection is retrospective; this value must never be compounded as NAV."""
    weight = float(weights[available].sum())
    count = int(((weights > 0) & available).sum())
    accepted = (admitted and count >= p['minimum_group_count']
                and weight >= p['minimum_group_weight']-1e-12)
    mean = float(weights[available] @ returns[available] / weight) if accepted else None
    return {'observed_weight': weight, 'missing_weight': max(0., 1.-weight),
            'observed_count': count, 'mean': mean}


def run_complete_study(inputs, repeats=999):
    # The established engine validates shapes, timing, source hashes and the
    # native-return contract, and computes identical past-only diagnostics.
    record = run_native_study(inputs, repeats)
    strict_quality = record['quality']
    p = protocol(repeats)
    rows = []; books = {name: [] for name in NAMES}; sample_digest = hashlib.sha256()
    for i, date in enumerate(inputs.dates):
        selected = np.flatnonzero(common_universe(inputs, i))
        k = len(selected); returns = inputs.forward[i, selected]
        available = np.isfinite(returns) & (returns > -1)
        count = int(available.sum()); fraction = count/k if k else None
        signal_ok = k >= p['minimum_cross_section']
        admitted = signal_ok and count >= p['minimum_outcome_count'] and fraction >= p['minimum_outcome_fraction']
        status = ('insufficient_signal_universe' if not signal_ok else
                  'insufficient_complete_outcomes' if not admitted else 'complete_case_evaluated')
        sample_digest.update(json.dumps([date['signal'], [inputs.symbols[j] for j in selected]], separators=(',', ':')).encode())
        sample_digest.update(available.tobytes())
        benchmark = float(returns[available].mean()) if admitted else None
        rows.append({**date, 'status': status, 'signal_universe': k,
                     'complete_outcomes': count, 'missing_outcomes': k-count,
                     'outcome_fraction': fraction, 'complete_case_universe_mean': benchmark})
        scores = factor_scores(inputs.features[i, selected], inputs.contexts['size'][i, selected],
                               inputs.contexts['industry'][i, selected]) if signal_ok else None
        for name in NAMES:
            detail = {key: record['books'][name][i][key] for key in DIAGNOSTICS}
            detail.update({key: None for key in METRICS})
            detail.update(top_observed_weight=None, bottom_observed_weight=None,
                          top_observed_count=None, bottom_observed_count=None,
                          top_missing_weight=None, bottom_missing_weight=None,
                          observed_vs_missing_score_rank_correlation=None)
            if signal_ok:
                score = scores[name]
                top = group_observation(fractional_tail(np.round(score, 12), .2, high=True), returns, available, p, admitted)
                bottom = group_observation(fractional_tail(np.round(score, 12), .2), returns, available, p, admitted)
                detail.update(rank_ic=rank_correlation(score[available], returns[available]) if admitted else None,
                              top_complete_case_return=top['mean'], bottom_complete_case_return=bottom['mean'],
                              complete_case_spread=top['mean']-bottom['mean'] if top['mean'] is not None and bottom['mean'] is not None else None,
                              top_minus_complete_case_universe=top['mean']-benchmark if top['mean'] is not None else None,
                              observed_vs_missing_score_rank_correlation=rank_correlation(score, available.astype(float)))
                for group, observation in (('top', top), ('bottom', bottom)):
                    for key in ('observed_weight', 'missing_weight', 'observed_count'):
                        detail[group+'_'+key] = observation[key]
            books[name].append(detail)
    summaries = {}; inference = {}
    for phase, mask in phase_masks(inputs.dates).items():
        idx = np.flatnonzero(mask); summaries[phase] = {}
        for name in NAMES:
            subset = [books[name][i] for i in idx]
            summaries[phase][name] = {key: describe([r[key] for r in subset]) for key in METRICS}
            summaries[phase][name]['diagnostics'] = {
                key: describe([r[key] for r in subset]) for key in (*DIAGNOSTICS,
                    'top_observed_weight', 'bottom_observed_weight', 'observed_vs_missing_score_rank_correlation')}
        comparisons = []
        for a, b in p['comparisons']:
            pairs = [(books[a][i]['top_complete_case_return'], books[b][i]['top_complete_case_return']) for i in idx]
            comparisons.append({'candidates': [a, b], **describe([x-y if x is not None and y is not None else None for x, y in pairs])})
        inference[phase] = {'status': 'descriptive_conditional_samples_only', 'comparisons': comparisons}
    total = sum(r['signal_universe'] for r in rows); complete = sum(r['complete_outcomes'] for r in rows)
    quality = {'status': 'conditional_complete_case_research', 'scheduled_months': len(rows),
               'evaluated_months': sum(r['status'] == 'complete_case_evaluated' for r in rows),
               'strict_complete_months': strict_quality['complete_outcome_months'],
               'insufficient_signal_months': [r['signal'] for r in rows if r['status'] == 'insufficient_signal_universe'],
               'insufficient_outcome_months': [r['signal'] for r in rows if r['status'] == 'insufficient_complete_outcomes'],
               'signal_stock_months': total, 'complete_stock_months': complete, 'missing_stock_months': total-complete,
               'outcome_fraction': complete/total if total else None,
               'promotion_allowed': False, 'full_period_performance_identified': False,
               'execution_certified': False, 'portfolio_performance_reported': False,
               'selection_bias_possible': True}
    synthetic = inputs.identity.get('research_domain') == 'synthetic'
    record.update(kind='china_complete_case_study', data_kind='synthetic' if synthetic else 'cn_native_vwap_conditional_research',
                  protocol=p, candidate_definitions=definitions(), dates=rows, books=books,
                  summary=summaries, inference=inference, quality=quality,
                  outcome_sample_sha256=sample_digest.hexdigest())
    record['limitations'] = [
        'Complete-case membership is known only after the holding period; statistics describe observable outcomes, not an executable strategy.',
        'Missingness may correlate with returns, size or factor scores. Coverage and score/missingness association are disclosed; no automatic promotion.',
        'Scores, controls and original quintiles use only signal-time information; future outcomes never refit or rerank them.',
        'Each outcome compounds every daily native return and requires both quotes. Missing records are never filled with zero or bridged.',
        'All scheduled months remain visible. Insufficient samples are unknown and are not silently removed from denominators.',
        'Native adjusted VWAP returns use the existing local convention, not verified cash-dividend or actual-fill accounting.',
        'This monthly VWAP-rank adaptation differs from the original closing-rank report and loopera weekly excess-return backtest.',
        'Historical snapshots and market history have been reused; post-publication dates are not an untouched holdout.',
        'Original strict studies remain unchanged. Four fixed candidates are compared; no parameter search or selection on performance.']
    return record


def validate_complete_summary(record):
    """Admission checks shared by full and projected factor-library records."""
    validate_native_summary(record.get('data_identity'), record.get('data_audit'))
    p = record.get('protocol', {}); q = record.get('quality', {})
    if (p != protocol(p.get('bootstrap_repeats')) or record.get('candidate_definitions') != definitions()
            or q.get('status') != 'conditional_complete_case_research'
            or any(q.get(key) is not False for key in ('promotion_allowed', 'full_period_performance_identified',
                                                      'execution_certified', 'portfolio_performance_reported'))
            or q.get('selection_bias_possible') is not True):
        raise ValueError('Invalid complete-case research scope.')
    for key in ('scheduled_months', 'evaluated_months', 'strict_complete_months',
                'signal_stock_months', 'complete_stock_months', 'missing_stock_months'):
        if type(q.get(key)) is not int or q[key] < 0:
            raise ValueError('Invalid complete-case coverage counts.')
    if (not 6 <= q['scheduled_months'] <= 240 or q['evaluated_months'] > q['scheduled_months']
            or q['strict_complete_months'] > q['evaluated_months']
            or q['signal_stock_months'] > q['scheduled_months']*2000
            or q['complete_stock_months']+q['missing_stock_months'] != q['signal_stock_months']):
        raise ValueError('Inconsistent complete-case coverage.')
    total = q['signal_stock_months']; expected_fraction = q['complete_stock_months']/total if total else None
    if (type(q.get('outcome_fraction')) != type(expected_fraction) or q['outcome_fraction'] != expected_fraction):
        raise ValueError('Inconsistent complete-case coverage fraction.')
    excluded = []
    for key in ('insufficient_signal_months', 'insufficient_outcome_months'):
        values = q.get(key)
        if not isinstance(values, list) or any(not isinstance(v, str) for v in values):
            raise ValueError('Invalid excluded month list.')
        excluded.extend(values)
    if len(set(excluded)) != len(excluded) or len(excluded)+q['evaluated_months'] != q['scheduled_months']:
        raise ValueError('Incomplete conditional evaluation calendar.')
    for phase in ('development', 'historical_evaluation', 'post_publication', 'all'):
        for name in NAMES:
            for key in METRICS:
                s = record['summary'][phase][name][key]
                if (set(s) != {'periods', 'observed_periods', 'missing_periods', 'mean'}
                        or any(type(s[k]) is not int or not 0 <= s[k] <= q['scheduled_months']
                               for k in ('periods', 'observed_periods', 'missing_periods'))
                        or s['observed_periods']+s['missing_periods'] != s['periods']
                        or (s['mean'] is None) != (s['observed_periods'] == 0)
                        or (s['mean'] is not None and (type(s['mean']) not in (int, float) or not np.isfinite(s['mean'])))):
                    raise ValueError('Invalid conditional summary; portfolio metrics are not permitted.')
                if (s['periods'] != record['summary'][phase]['amplitude']['rank_ic']['periods']
                        or (phase == 'all' and (s['periods'] != q['scheduled_months'] or s['observed_periods'] > q['evaluated_months']))):
                    raise ValueError('Conditional summary calendar differs from coverage.')
    if sum(record['summary'][phase]['amplitude']['rank_ic']['periods'] for phase in
           ('development', 'historical_evaluation', 'post_publication')) != q['scheduled_months']:
        raise ValueError('Conditional phases do not partition the schedule.')


def render_complete(record):
    esc = html.escape; q = record['quality']
    def fmt(v): return '不可估计' if v is None else format(v, '.4f')
    parts = ['<h2>中国研报：完整样本因子评估</h2>',
             '<p>使用 loopera 现有 VWAP 收益。先形成信号和分组，再评价完整收益链条；缺失收益不填零。</p>',
             '<p><strong>可评估月份：'+str(q['evaluated_months'])+' / '+str(q['scheduled_months'])+
             '；股票月份覆盖率：'+fmt(q['outcome_fraction'])+'。</strong>事后可观察样本统计，可能存在选择偏差，不是组合净值或可交易收益。</p>']
    for phase, title in (('development', '开发期'), ('historical_evaluation', '历史评价期'), ('post_publication', '研报发表后历史')):
        parts.append('<h3>'+title+'</h3><table><tr><th>版本</th><th>IC 有效／计划月数</th><th>Rank IC</th><th>完整样本高低组差</th><th>组差有效月数</th><th>高／低组可观察权重</th></tr>')
        for name, s in record['summary'][phase].items():
            cells = [name, str(s['rank_ic']['observed_periods'])+'/'+str(s['rank_ic']['periods']), fmt(s['rank_ic']['mean']),
                     fmt(s['complete_case_spread']['mean']), str(s['complete_case_spread']['observed_periods']),
                     fmt(s['diagnostics']['top_observed_weight']['mean'])+' / '+fmt(s['diagnostics']['bottom_observed_weight']['mean'])]
            parts.append('<tr>'+''.join('<td>'+esc(c)+'</td>' for c in cells)+'</tr>')
        parts.append('</table>')
    for title, key in (('月度覆盖', 'dates'), ('固定评估口径', 'protocol'), ('描述性比较', 'inference'), ('适用边界', 'limitations')):
        parts.append('<details><summary>'+title+'</summary><pre>'+esc(json.dumps(record[key], ensure_ascii=False, indent=2))+'</pre></details>')
    return ''.join(parts)
