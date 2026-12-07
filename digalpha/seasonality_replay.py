"""Independent direct-lag targets and scalar cash-account replay of seasonality."""
import hashlib
import json

import numpy as np
import pandas as pd

from .book_replay import same
from .bootstrap_reference import paired_sharpe_intervals
from .seasonality_data import validate_monthly
from .seasonality_reference import direct_targets
from .seasonality_signals import NAMES
from .seasonality_study import COSTS, METHODS, seasonality_pairs, seasonality_protocol, seasonality_specs
from .studentized_reference import scalar_studentized_intervals


def scalar_book(r, rf, weights, trade, borrow):
    capital, bank = 1.0, 1.0
    holdings = [0.0]*r.shape[1]
    periods = []
    for t in range(len(r)):
        start = capital
        target = [float(v*start) for v in weights[t]]
        turnover = sum(abs(x-y) for x,y in zip(target,holdings))
        entry_fee = turnover*trade/10000
        bank = (bank-sum(x-y for x,y in zip(target,holdings))-entry_fee)*(1+rf[t])
        short_fee = sum(-min(x,0) for x in target)*borrow/120000
        bank -= short_fee
        holdings = [x*(1+float(ret)) for x,ret in zip(target,r[t])]
        exit_fee = 0
        if t == len(r)-1:
            closing = sum(abs(v) for v in holdings)
            turnover += closing
            exit_fee = closing*trade/10000
            bank += sum(holdings)-exit_fee
            holdings = [0.0]*r.shape[1]
        capital = bank+sum(holdings)
        total = capital/start-1
        periods.append({'total_return': float(total), 'excess_return': float(total-rf[t]), 'nav': float(capital),
            'traded_notional_over_start_nav': turnover/start, 'trade_cost_over_start_nav': (entry_fee+exit_fee)/start,
            'borrow_cost_over_start_nav': short_fee/start, 'gross_target': float(sum(abs(weights[t])))})
        if capital <= 0 or not np.isfinite(capital):
            return {'status': 'bankrupt', 'periods': periods, 'metrics': None}
    e = [p['excess_return'] for p in periods]
    mean = sum(e)/len(e)
    sd = (sum((x-mean)**2 for x in e)/(len(e)-1))**.5
    peak, drawdown = 1.0, 0.0
    for p in periods:
        peak = max(peak, p['nav']); drawdown = min(drawdown, p['nav']/peak-1)
    metrics = {'months': len(e), 'annualized_mean_excess_return': mean*12, 'annualized_volatility': sd*np.sqrt(12),
        'excess_sharpe': mean/sd*np.sqrt(12) if sd > 1e-12 else None, 'worst_month': min(e),
        'final_nav': capital, 'max_drawdown': drawdown,
        'mean_monthly_traded_notional': sum(p['traded_notional_over_start_nav'] for p in periods)/len(e)}
    return {'status': 'complete_research_proxy', 'metrics': metrics, 'periods': periods}


def _exact_ranks(v):
    # Separate from the signal's rounded-score ranking: IC ranks actual targets.
    return np.array([sum(x < y for x in v)+(sum(x == y for x in v)+1)/2 for y in v], dtype=float)


def verify_seasonality(record):
    p = record['protocol']
    same(seasonality_protocol(p['bootstrap_repeats']), p, 'seasonality protocol')
    same(seasonality_specs(), record['candidate_definitions'], 'seasonality definitions')
    if (tuple(record['books']) != NAMES or set(record['development']) != set(NAMES)
            or record['reference'] != NAMES[0] or record['primary_comparison'] != NAMES[-1]):
        raise ValueError('Seasonality candidate order/reference changed.')
    trace = record['input_trace']
    if set(trace) != {'months','columns','values'} or len(trace['values']) != len(trace['months']):
        raise ValueError('Incomplete seasonality input trace.')
    if any(not isinstance(row,list) or len(row)!=54 or any(type(v) not in (int,float) or not np.isfinite(v) for v in row) for row in trace['values']):
        raise ValueError('Input returns must be finite numeric values, not boolean or string coercions.')
    digest = hashlib.sha256(json.dumps(trace,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    if digest != record['input_sha256']:
        raise ValueError('Seasonality input fingerprint changed.')
    frame = validate_monthly(pd.DataFrame(trace['values'],columns=trace['columns'],index=pd.PeriodIndex(trace['months'],freq='M')))
    pos, weights = direct_targets(frame.iloc[:,:49].to_numpy())
    dates = frame.index[pos]
    dev = np.flatnonzero((dates >= '1990-01') & (dates < '2017-01'))
    ev = np.flatnonzero(dates >= '2017-01')
    if len(dev)!=324 or len(ev)<24:
        raise ValueError('Incomplete seasonality study periods.')
    same([str(d) for d in dates[ev]], record['evaluation_months'], 'evaluation dates')
    columns = []
    for name in NAMES:
        saved = record['books'][name]
        expected = {'cost_scenarios', 'metrics', 'rank_ic', 'target_diagnostics', 'risk_regression'}
        if name != NAMES[0]:
            expected.add('paired_sharpe_difference')
        if set(saved) != expected or set(saved['cost_scenarios']) != set(COSTS):
            raise ValueError('Seasonality book or cost schema changed.')
        for cost,(trade,borrow) in COSTS.items():
            actual = scalar_book(frame.iloc[pos[ev],:49].to_numpy(),frame['RF'].iloc[pos[ev]].to_numpy(),weights[name][ev],trade,borrow)
            if actual['metrics'] is None:
                raise ValueError('Bankrupt seasonal evaluation path cannot pass a complete-study replay.')
            same(actual,saved['cost_scenarios'][cost],name+'/'+cost)
        base = scalar_book(frame.iloc[pos[ev],:49].to_numpy(),frame['RF'].iloc[pos[ev]].to_numpy(),weights[name][ev],10,100)
        same(base['metrics'],saved['metrics'],name+'/primary metrics')
        development = scalar_book(frame.iloc[pos[dev],:49].to_numpy(),frame['RF'].iloc[pos[dev]].to_numpy(),weights[name][dev],10,100)
        if development['metrics'] is None:
            raise ValueError('Bankrupt seasonal development path cannot pass a complete-study replay.')
        same(development['metrics'],record['development'][name],name+'/development')
        y = np.array([row['excess_return'] for row in base['periods']]); columns.append(y)
        x = np.column_stack((np.ones(len(ev)),frame.loc[dates[ev],['Mkt-RF','SMB','HML','Mom']].to_numpy()))
        beta = np.linalg.pinv(x)@y
        risk = {'annualized_intercept':float(beta[0]*12),'loadings':beta[1:].tolist(),
                'residual_monthly_std':float(np.std(y-x@beta,ddof=1)),
                'interpretation':'Descriptive full-evaluation FF3+Mom regression, not tradable residual returns or a causal alpha test.'}
        same(risk,saved['risk_regression'],name+'/regression')
        ic=[]
        for w,r in zip(weights[name][ev],frame.iloc[pos[ev],:49].to_numpy()):
            a,b=_exact_ranks(w),_exact_ranks(r); a-=a.mean(); b-=b.mean()
            denominator=np.sqrt(sum(a*a)*sum(b*b))
            ic.append(float(sum(a*b)/denominator) if denominator>0 else None)
        valid=[v for v in ic if v is not None]
        same({'monthly':ic,'valid_months':len(valid),'mean':sum(valid)/len(valid) if valid else None,'inference':'descriptive_only'},saved['rank_ic'],name+'/IC')
        w=weights[name][ev]
        same({'maximum_abs_weight':float(np.max(np.abs(w))), 'maximum_abs_net':float(np.max(np.abs(w.sum(axis=1)))),
              'mean_gross':float(np.mean(np.abs(w).sum(axis=1)))},saved['target_diagnostics'],name+'/targets')
    net=np.column_stack(columns)
    pairs=seasonality_pairs(); a=net[:,[NAMES.index(x) for x,y in pairs]]; b=net[:,[NAMES.index(y) for x,y in pairs]]
    if set(record['inference']) != set(METHODS):
        raise ValueError('Missing seasonal inference method.')
    for name,method in METHODS.items():
        kwargs={'repeats':p['bootstrap_repeats'],'block_length':method['block_length'],'seed':311}
        result=(paired_sharpe_intervals(a,b,**kwargs) if method['type']=='unstudentized' else
                scalar_studentized_intervals(a,b,hac_lags=method['hac_lags'],**kwargs))
        same(result,record['inference'][name],name+'/all contrasts')
    bands=record['inference']['studentized_b12_l6']['bands']
    for name,band in zip(NAMES[1:],bands[:7]):
        same(band,record['books'][name]['paired_sharpe_difference'],name+'/library interval')
    same([list(pair) for pair,band in zip(pairs,bands) if band['simultaneous_low_95']>0],record['positive_joint_comparisons'],'positive contrasts')
    return {'kind':'offline_seasonality_replay','source_run_id':record.get('run_id'),
        'status':'independent_lags_scalar_cash_ledger_and_all_intervals_passed','metric_groups_verified':72,
        'monthly_book_rows_verified':len(ev)*8*3+len(dev)*8,'paired_intervals_verified':40,
        'target_rows_reconstructed':len(pos)*8,'network_calls':0,'is_new_market_validation':False,
        'limitations':['Independent arithmetic checks internal reproducibility, not source authenticity or actual investability.',
                       'Protocol definitions are shared. Targets, monthly cash accounting and every inference interval use independent reference calculations.']}
