"""Predeclared causal momentum-crash overlays on the author's published portfolios."""

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .crash_data import GROUPS
from .factor_data import month_key
from .statistics import paired_sharpe_intervals
from .volatility import excess_metrics


@dataclass(frozen=True)
class CrashConfig:
    calibration_start: str = '1950-01'
    evaluation_start: str = '1990-01'
    minimum_fit_months: int = 120
    cap: float = 2.0
    bootstrap_repeats: int = 999
    calibration_end: str | None = None

    def validate(self):
        if month_key(self.calibration_start) >= month_key(self.evaluation_start):
            raise ValueError('Calibration must precede retrospective evaluation.')
        end = month_key(self.calibration_end or self.evaluation_start)
        if not month_key(self.calibration_start) < end <= month_key(self.evaluation_start):
            raise ValueError('Calibration end is exclusive and must not exceed evaluation start.')
        if self.minimum_fit_months != 120 or self.cap != 2.0:
            raise ValueError('This fixed protocol requires 120 fit months and multiplier cap 2.')
        if not 99 <= self.bootstrap_repeats <= 4999:
            raise ValueError('Use 99..4999 bootstrap repetitions.')


RULES = {'static': ('static', 2, False), 'inverse_vol_lag2': ('inverse_vol', 2, False),
         'inverse_variance_lag2': ('inverse_variance', 2, False),
         'dynamic_signed_lag2': ('dynamic', 2, True), 'dynamic_nonnegative_lag2': ('dynamic', 2, False),
         'dynamic_signed_lag1': ('dynamic', 1, True)}


def crash_specs():
    return {group + '.' + name: {'group': group, 'method': method, 'information_lag_months': lag,
                'allow_reversal': signed, 'source_id': 'us_momentum_crashes', 'catalog_id': 'momentum_crash_overlay',
                'cap': 2., 'minimum_fit_months': 120,
                'formula': 'WML = published monthly D10-D1. x = I(past 24 complete market months < 0)*past 126-session market excess variance. Dynamic raw weight = expanding OLS forecast(1,x)/past 126-session daily WML variance.',
                'fidelity': 'Section 4.3 inspired; project lag-2 information, frozen calibration-only risk scaling and caps. Lag-1 sibling has month-end-close availability, not demonstrated executable fills. Uses current-vintage French market instead of original CRSP market.',
                'parent': group + '.static' if name != 'static' else None}
            for group in GROUPS for name, (method, lag, signed) in RULES.items()}


def validate_inputs(monthly, features, config, *, groups=GROUPS):
    config.validate()
    index = monthly.index
    if (not isinstance(index, pd.PeriodIndex) or index.freqstr != 'M' or not len(index)
            or not index.equals(pd.period_range(index[0], index[-1], freq='M'))
            or tuple(monthly.columns) != tuple(groups) or not np.isfinite(monthly.to_numpy()).all()):
        raise ValueError('Complete ordered monthly momentum spreads are required.')
    if set(features) != set(groups):
        raise ValueError('Both predeclared breakpoint samples are required.')
    for frame in features.values():
        if not frame.index.equals(index) or tuple(frame.columns) != ('market_24m', 'market_variance', 'momentum_variance'):
            raise ValueError('Monthly features must align exactly.')
        a = frame.to_numpy()
        if np.isinf(a).any() or (frame[['market_variance', 'momentum_variance']] <= 0).any().any():
            raise ValueError('Missing warmup is permitted, nonpositive variance is not.')
        # Only a leading warmup may be missing; internal holes must not become cash silently.
        for column in frame:
            finite = frame[column].notna().to_numpy()
            if not finite.any() or not finite[np.flatnonzero(finite)[0]:].all():
                raise ValueError('Only leading feature warmup may be missing.')
    train = (index >= month_key(config.calibration_start)) & (index < month_key(config.calibration_end or config.evaluation_start))
    test = index >= month_key(config.evaluation_start)
    if train.sum() < 120 or test.sum() < 24:
        raise ValueError('Need 120 calibration and 24 retrospective evaluation months.')
    return train, test


def expanding_mean_forecast(outcomes, predictor, lag, minimum=120):
    """Fit only labels through t-lag, with stable online centered sufficient statistics.

    predictor[t] already refers to information at t-lag. It is scaled by 1e4 to
    avoid conditioning a small daily variance against an intercept. The returned
    slope is on that explicitly scaled predictor. Rank-zero history uses its mean.
    """
    y, x = np.asarray(outcomes, float), np.asarray(predictor, float)
    if y.ndim != 1 or y.shape != x.shape or lag not in (1, 2) or not np.isfinite(y).all() or np.isinf(x).any():
        raise ValueError('Invalid expanding regression inputs.')
    forecast = np.full(len(y), np.nan)
    intercept, slope = forecast.copy(), forecast.copy()
    n_fit = np.zeros(len(y), dtype=int)
    mean_x = mean_y = sxx = sxy = 0.
    n = 0
    for t in range(len(y)):
        k = t - lag
        if k >= 0 and np.isfinite(x[k]):
            n += 1
            dx, dy = x[k] - mean_x, y[k] - mean_y
            mean_x += dx / n
            mean_y += dy / n
            sxx += dx * (x[k] - mean_x)
            sxy += dx * (y[k] - mean_y)
        n_fit[t] = n
        if n >= minimum and np.isfinite(x[t]):
            b = sxy / sxx if sxx > 0 else 0.
            a = mean_y - b * mean_x
            forecast[t], intercept[t], slope[t] = a + b * x[t], a, b
    return forecast, {'intercept': intercept, 'slope_on_variance_times_1e4': slope, 'fit_months': n_fit}


def prepare_crash_weights(monthly, features, config=CrashConfig(), *, groups=GROUPS):
    train, test = validate_inputs(monthly, features, config, groups=groups)
    weights, constants, fits = {}, {}, {}
    for group in groups:
        frame, y = features[group], monthly[group].to_numpy()
        for lag in (1, 2):
            known = frame.shift(lag)
            x = np.where(known['market_24m'].notna(),
                         (known['market_24m'] < 0) * known['market_variance'] * 1e4, np.nan)
            mu, trace = expanding_mean_forecast(y, x, lag, config.minimum_fit_months)
            fits[group + '.lag' + str(lag)] = {'predictor': x, 'forecast': mu, **trace}
        for name, (method, lag, signed) in RULES.items():
            key = group + '.' + name
            variance = frame['momentum_variance'].shift(lag).to_numpy()
            if method == 'static':
                raw = np.ones(len(y))
            elif method == 'inverse_vol':
                raw = 1 / np.sqrt(variance)
            elif method == 'inverse_variance':
                raw = 1 / variance
            else:
                raw = fits[group + '.lag' + str(lag)]['forecast'] / variance
            if not np.isfinite(raw[train | test]).all():
                raise ValueError('Insufficient causal fit history before calibration; no implicit cash or fill.')
            base_sd, scaled_sd = y[train].std(ddof=1), (y[train] * raw[train]).std(ddof=1)
            if min(base_sd, scaled_sd) <= 1e-12:
                raise ValueError('Degenerate calibration volatility.')
            constant = 1. if method == 'static' else float(base_sd / scaled_sd)
            constants[key] = constant
            weights[key] = np.clip(constant * raw, -config.cap if signed else 0, config.cap)
    return train, test, weights, constants, fits


def spread_cost_proxy(base, weight, trade_bps=10., borrow_bps_annual=100.):
    """Two legs per WML multiplier, monthly target changes incl. entry/final exit.

    These are illustrative costs on published spreads, not self-financing NAV.
    Underlying stock turnover, borrow availability, margin and intramonth drift
    are unknown. A negative multiplier reverses which decile is short.
    """
    y, w = np.asarray(base, float), np.asarray(weight, float)
    if y.ndim != 1 or y.shape != w.shape or not len(y) or not np.isfinite([y, w]).all():
        raise ValueError('Invalid spread or multiplier path.')
    if not np.isfinite([trade_bps, borrow_bps_annual]).all() or min(trade_bps, borrow_bps_annual) < 0:
        raise ValueError('Invalid cost scenario.')
    turnover = 2 * np.abs(np.diff(np.r_[0., w]))
    turnover[-1] += 2 * abs(w[-1])
    transaction = turnover * trade_bps / 10000
    borrow = np.abs(w) * borrow_bps_annual / 10000 / 12
    gross = y * w
    return gross, gross - transaction - borrow, turnover, transaction, borrow



COSTS = {'frictionless': (0., 0.), 'base': (10., 100.), 'stress': (25., 300.)}


def crash_protocol():
    return {'selection': 'none; all twelve books and twelve paired contrasts predeclared',
                'primary_inference': 'joint paired Sharpe differences, fixed 3-month circular bootstrap; 1/6-month sensitivity also retained',
                'historical_scope': 'retrospective published sample, not fresh holdout or prospective alpha validation',
                'primary_information_timing': 'For month t, features and all regression outcomes end no later than t-2; frozen scale uses only calibration months before evaluation.',
                'lag1_sibling': 'Features and labels through t-1; theoretical month-end availability, no claim of achievable close fills.',
                'mean_fit': 'Expanding OLS with intercept and bear*market_variance*1e4, minimum 120 labeled months; no market-rebound lookahead; zero predictor variance uses historical mean.',
                'scale': 'Before caps, match calibration-period gross volatility to static WML. Fixed thereafter; does not use evaluation volatility.',
                'gross_exposure': 'A multiplier of 1 means +1 dollar D10 and -1 dollar D1, gross 2. Cap |multiplier|<=2 permits gross 4; this is not the industry book gross-1 convention.',
                'cost_scenarios': {k: {'trade_bps_per_gross_target_change': v[0], 'annual_borrow_bps_per_short_exposure': v[1]} for k, v in COSTS.items()},
                'return_accounting': 'Published zero-investment monthly D10-D1 spreads; no RF subtraction, compounded NAV, CAGR or funded-book drawdown.'}

def run_crash_study(monthly, features, config=CrashConfig()):
    train, test, weights, constants, fits = prepare_crash_weights(monthly, features, config)
    names, books = list(weights), {}
    costs = COSTS
    for name in names:
        group = name.split('.')[0]
        y, w = monthly[group].to_numpy()[test], weights[name][test]
        gross, adjusted, turnover, transaction, borrow = spread_cost_proxy(y, w)
        books[name] = {'status': 'retained_retrospective_not_validated',
            'calibration_in_sample_gross': excess_metrics(monthly[group].to_numpy()[train] * weights[name][train]),
            'gross': excess_metrics(gross), 'cost_proxy_adjusted': excess_metrics(adjusted),
            'calibration_scale': constants[name], 'mean_multiplier': float(w.mean()),
            'max_absolute_multiplier': float(np.abs(w).max()), 'fraction_reversed': float(np.mean(w < 0)),
            'fraction_at_cap': float(np.mean(np.abs(w) == config.cap)), 'mean_gross_target_change': float(turnover.mean()),
            'mean_monthly_trade_proxy': float(transaction.mean()), 'mean_monthly_borrow_proxy': float(borrow.mean()),
            'cost_scenarios': {label: excess_metrics(spread_cost_proxy(y, w, *value)[1]) for label, value in costs.items()},
            'monthly': {'multiplier': w.tolist(), 'gross': gross.tolist(), 'cost_proxy_adjusted': adjusted.tolist(),
                        'gross_target_change': turnover.tolist()}}
    pairs = [(name, name.split('.')[0] + '.static') for name in names if not name.endswith('.static')]
    pairs += [(group + '.dynamic_signed_lag2', group + '.inverse_vol_lag2') for group in GROUPS]
    managed = np.column_stack([books[left]['monthly']['cost_proxy_adjusted'] for left, _ in pairs])
    baseline = np.column_stack([books[right]['monthly']['cost_proxy_adjusted'] for _, right in pairs])
    comparisons, sensitivity = [], {}
    for block in (1, 3, 6):
        inference = paired_sharpe_intervals(managed, baseline, block_length=block, repeats=config.bootstrap_repeats)
        sensitivity[str(block)] = {k: v for k, v in inference.items() if k != 'bands'}
        sensitivity[str(block)]['comparisons'] = [{'left': left, 'right': right, 'paired_sharpe_difference': band}
                                                for (left, right), band in zip(pairs, inference['bands'])]
        if block == 3:
            comparisons = sensitivity[str(block)]['comparisons']
    for contrast in comparisons:
        if contrast['right'].endswith('.static'):
            books[contrast['left']]['paired_sharpe_difference_vs_static'] = contrast['paired_sharpe_difference']
    primary = ['all_firms.dynamic_signed_lag2', 'all_firms.inverse_vol_lag2']
    return {'kind': 'momentum_crash_study', 'data_kind': 'published_portfolio_spreads', 'config': asdict(config),
            'candidate_count': len(books), 'candidate_definitions': crash_specs(), 'books': books,
            'primary_comparison': primary, 'comparisons': comparisons, 'block_sensitivity': sensitivity,
            'positive_joint_sharpe_comparisons': [c['left'] + ' vs ' + c['right'] for c in comparisons
                                                 if c['paired_sharpe_difference']['simultaneous_low_95'] > 0],
            'evaluation_months': [str(m) for m in monthly.index[test]],
            'evaluation_first': str(monthly.index[test][0]), 'evaluation_last': str(monthly.index[test][-1]),
            'base_spreads': {g: monthly[g].to_numpy()[test].tolist() for g in GROUPS},
            'monthly_fit_audit': {name: {field: values[test].tolist() for field, values in trace.items()} for name, trace in fits.items()},
            'study_protocol': crash_protocol(),
            'flags': ['PUBLISHED_SAMPLE_NOT_FRESH: authors and earlier research observed this history',
                      'PROXY_COSTS_ONLY: underlying stock turnover, actual borrow and capacity are unavailable',
                      'SOURCE_VINTAGE_MIX: original author portfolio vintage with current French market',
                      'PROJECT_VARIANTS: lag-2, caps and calibration-only scaling differ from the published specification'],
            'limitations': ['Daily and monthly published legs can disagree beyond their five-decimal rounding; retain monthly outcomes and daily variance separately and disclose reconciliation audit.',
                            'No observed outcome promotes or deletes a candidate. Joint intervals cover this fixed family only, not all historical research choices.',
                            'OLS parameters update using matured historical labels; coefficients and data vintages were not available as an archived real-time feed.',
                            'Current-month market rebounds are absent from features. Availability delay does not reconstruct feasible trades in original constituents.']}
