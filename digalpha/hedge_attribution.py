"""Post-result exposure/timing attribution, explicitly not another tradable candidate."""

import hashlib
import json
from pathlib import Path

import numpy as np

from .size_hedge import hedge_summary
from .size_hedge_replay import verify_size_hedge
from .study_inputs import _unique, _nonfinite, resolve_size_input_reference


def exposure_timing_attribution(spread, market, weights):
    s, m, w = np.asarray(spread, float), np.asarray(market, float), np.asarray(weights, float)
    if s.ndim != 1 or len(s) < 24 or m.shape != s.shape or w.shape != (len(s), 2) or not all(np.isfinite(a).all() for a in (s, m, w)):
        raise ValueError('Require complete monthly spreads, market returns and two-column weights.')
    average = w.mean(axis=0)
    static = np.tile(average, (len(w), 1))
    fixed_components = 12*average*np.array([s.mean(), m.mean()])
    timing = 12*np.mean((w-average)*np.column_stack([s, m]), axis=0)
    dynamic = 12*np.mean(w*np.column_stack([s, m]), axis=0)
    identity_error = dynamic-fixed_components-timing
    if np.max(abs(identity_error)) > 1e-12:
        raise ValueError('Exposure/timing arithmetic identity failed.')
    counterfactual = hedge_summary(s, m, static)
    return {'interpretation': 'Evaluation-mean weights are hindsight descriptors, not an ex-ante strategy or an independent validation sample.',
        'evaluation_mean_weights': {'momentum': float(average[0]), 'market': float(average[1])},
        'constant_mean_exposure_gross_target': float(2*average[0]+abs(average[1])),
        'mean_original_gross_target': float(np.mean(2*w[:, 0]+abs(w[:, 1]))),
        'negative_market_weight_fraction': float(np.mean(w[:, 1] < 0)),
        'annualized_constant_exposure_components': {'momentum': float(fixed_components[0]), 'market': float(fixed_components[1])},
        'annualized_weight_return_covariance_components': {'momentum': float(timing[0]), 'market': float(timing[1])},
        'annualized_dynamic_components': {'momentum': float(dynamic[0]), 'market': float(dynamic[1])},
        'annualized_total_dynamic_minus_constant_gross': float(timing.sum()),
        'maximum_component_identity_error': float(np.max(abs(identity_error))),
        'constant_mean_exposure_hindsight_metrics': {k: counterfactual[k] for k in ('gross', 'cost_proxy_adjusted', 'annualized_trade_proxy', 'annualized_short_borrow_proxy', 'annualized_market_financing_proxy')},
        'counterfactual_caveat': 'When market weights change sign, the net mean-weight control can have lower gross exposure. This algebraic decomposition is not a fair ex-ante risk-matched competitor.'}


def audit_hedge_attribution(path):
    path = Path(path)
    if path.is_symlink() or path.stat().st_size > 2*1024**2:
        raise ValueError('Expected an ordinary hedge report up to 2 MiB.')
    with path.open('rb') as stream:
        payload = stream.read(2*1024**2+1)
    if len(payload) > 2*1024**2:
        raise ValueError('Hedge report grew beyond its bound.')
    record = json.loads(payload, object_pairs_hook=_unique, parse_constant=_nonfinite)
    verify_size_hedge(record, path.parent)  # Refuse attribution based on an inconsistent experiment.
    frame, _, _ = resolve_size_input_reference(record['input_reference'], path.parent)
    test = frame.iloc[636:]
    small = (test['vw_small_high']-test['vw_small_low']).to_numpy()
    big = (test['vw_big_high']-test['vw_big_low']).to_numpy()
    spreads = {'small': small, 'big': big, 'balanced': (small+big)/2}
    books = {}
    for name, book in record['books'].items():
        result = exposure_timing_attribution(spreads[name.split('.')[0]], test['Mkt-RF'].to_numpy(), book['monthly']['weights'])
        result['observed_dynamic_metrics'] = {k: book[k] for k in ('gross', 'cost_proxy_adjusted', 'annualized_trade_proxy', 'annualized_short_borrow_proxy', 'annualized_market_financing_proxy')}
        books[name] = result
    return {'kind': 'hedge_exposure_attribution_audit', 'source_run_id': record['run_id'],
        'source_report_file': path.name, 'source_report_sha256': hashlib.sha256(payload).hexdigest(),
        'input_reference': record['input_reference'], 'evaluation_first': record['evaluation_first'], 'evaluation_last': record['evaluation_last'],
        'books': books, 'primary_book': record['primary_comparison'][0], 'network_calls': 0,
        'analysis_timing': 'POST_RESULT_INTERPRETATION_AUDIT: source performance was already observed; source plan and results are unchanged.',
        'is_new_market_validation': False, 'is_tradable_candidate_family': False,
        'formula': 'E[w*S+h*M] = E[w]*E[S]+E[h]*E[M] + Cov_population(w,S)+Cov_population(h,M). Report annualized arithmetic contributions.',
        'limitations': ['Full-evaluation mean weights contain future information. Their static counterfactual is used only to explain returns, never added as a deployable factor or a newly validated candidate.',
            'Weight/return covariance is descriptive and can reflect changing risk rather than predictive alpha; no new significance claim is made.',
            'This audit does not extend the original nine-comparison family, change its joint intervals or remove unfavorable outcomes.',
            'Same target-change and borrow/financing proxies apply, without actual constituent execution costs. The source history remains revised and reused.']}
