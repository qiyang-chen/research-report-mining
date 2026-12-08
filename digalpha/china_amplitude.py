"""Fixed Chinese amplitude-factor experiment; research portfolios, no trading claim."""
import hashlib
import html
import json

import numpy as np
import pandas as pd

from .china_data import fractional_tail
from .statistics import mean_confidence_interval,simultaneous_mean_bands

SOURCE={'id':'cn_kysec_ideal_amplitude','title':'振幅因子的隐藏结构——市场微观结构研究系列（7）',
        'institution':'开源证券','published':'2020-05-16',
        'url':'https://bigquant.com/wiki/doc/w5WH1P01Bl',
        'method_url':'https://bigdata-s3.wmcloud.com/researchreport/cc/f5c30e9fdf01014d9160ff7c74a01bbb.pdf',
        'evidence_location':'Original report indexed pages 5 (Table 2), 6 (V_high minus V_low), 8 (style controls).',
        'evidence_status':'Public original-page text and publisher monthly-method description cross-checked; PDF retrieval unavailable.'}
NAMES=('amplitude','ideal','ideal_size_industry','ideal_controls')


def definitions():
    formulas={'amplitude':'-mean(high/low-1, last 20 sessions)',
              'ideal':'-(mean(amplitude at top 25% closes)-mean(amplitude at bottom 25% closes))',
              'ideal_size_industry':'Residual of winsorized z(ideal) on intercept, z(log market cap), and industry dummies',
              'ideal_controls':'Residual of winsorized z(ideal) on size/industry plus z(volatility20), z(return20), z(mean amplitude20)'}
    parents={'amplitude':None,'ideal':'amplitude','ideal_size_industry':'ideal','ideal_controls':'ideal_size_industry'}
    return {name:{'id':'cn.'+name,'formula':formula,'source_ids':[SOURCE['id']],'parent':parents[name],
                  'fidelity':'Daily-data adaptation; same fixed common universe and 20 complete valid sessions; not full-report replication.',
                  'status':'research_candidate_not_promoted'} for name,formula in formulas.items()}


def protocol(repeats=999):
    if type(repeats) is not int or not 99<=repeats<=4999: raise ValueError('Use 99..4999 bootstrap repetitions.')
    return {'schema_version':1,'id':'cn_ideal_amplitude_v3','lookback':20,'tail_fraction':.25,
            'minimum_valid_window_days':20,'minimum_cross_section':40,'winsor_percentiles':[1,99],
            'calendar':'Union of Qlib and mutually matching context calendars; absent Qlib sessions have unknown prices, never compressed away.',
            'signal_timing':'Month-end close; entry next session open; exit session after following month-end.',
            'membership':'Recorded membership at signal date only; never extrapolate terminal membership.',
            'universe_filter':'All candidates share finite past features, positive market cap, known industry and restriction=0 at signal.',
            'ties':'Fractional boundary weights shared equally among all ties; no security-code tiebreak.',
            'development_signal_last':'2016-12-31','historical_evaluation_signal_last':'2020-05-15',
            'post_publication_signal_first':'2020-05-16','selection':'None: fixed candidates and parameters; no model search.',
            'primary_comparison':['ideal_controls','ideal_size_industry'],
            'comparisons':[['ideal','amplitude'],['ideal_size_industry','ideal'],['ideal_controls','ideal_size_industry']],
            'costs_bps_per_side':[0,10,30],'cost_basis':'Monthly target changes versus drifted prior holdings; initial entry and final liquidation charged.',
            'inference':'Joint circular-block mean bands on three paired top-quintile gross-return differences; 3-month blocks.',
            'bootstrap_repeats':repeats,'seed':829,'market_validation':'historical_exploration_not_untouched_holdout',
            'missing_outcomes':'A common-universe missing future endpoint invalidates all outcomes for that month; no outcome-based stock filtering.',
            'insufficient_universe':'Retain the month as unavailable for every candidate; never silently remove calendar periods.',
            'execution':'Theoretical marked-price research: limit/suspension restrictions audited, no claim of fillable portfolios or borrow availability.'}


def _z(value):
    value=np.asarray(value,dtype=float); scale=value.std()
    return np.zeros_like(value) if scale<=1e-12 else (value-value.mean())/scale


def _winsor_z(value):
    low,high=np.quantile(value,[.01,.99]); return _z(np.clip(value,low,high))


def _residual(value,controls):
    x=np.column_stack(controls)
    beta=np.linalg.lstsq(x,value,rcond=1e-10)[0]
    return value-x@beta


def factor_scores(features,size,industry):
    f=np.asarray(features,dtype=float); size=np.asarray(size,dtype=float); industry=np.asarray(industry,dtype=float)
    if f.ndim!=2 or f.shape[1]!=4 or size.shape!=(len(f),) or industry.shape!=size.shape:
        raise ValueError('Cross-sectional feature dimensions disagree.')
    if not np.isfinite(f).all() or not np.isfinite(size).all() or (size<=0).any() or not np.isfinite(industry).all():
        raise ValueError('Factor construction requires complete past-only features and context.')
    sector=[(industry==v).astype(float) for v in np.unique(industry)[1:]]
    base=[np.ones(len(f)),_winsor_z(np.log(size)),*sector]
    ideal=-f[:,1]; target=_winsor_z(ideal)
    controls=base+[_winsor_z(f[:,2]),_winsor_z(f[:,3]),_winsor_z(f[:,0])]
    return {'amplitude':-f[:,0],'ideal':ideal,'ideal_size_industry':_residual(target,base),
            'ideal_controls':_residual(target,controls)}


def rank_correlation(a,b):
    a=pd.Series(a).rank(method='average').to_numpy(); b=pd.Series(b).rank(method='average').to_numpy()
    if np.std(a)<=1e-12 or np.std(b)<=1e-12: return None
    return float(np.corrcoef(a,b)[0,1])


def _summary(series,repeats):
    x=np.array([np.nan if v is None else v for v in series],dtype=float); complete=np.isfinite(x)
    result={'periods':len(x),'observed_periods':int(complete.sum()),'missing_periods':int((~complete).sum()),
            'mean':float(x[complete].mean()) if complete.any() else None,'mean_ci':None,
            'total_return':None,'annualized_return':None,'sharpe_zero_rf':None,'max_drawdown_monthly':None}
    # Do not compound across an unobserved holding period or bootstrap a gappy calendar.
    if complete.all() and len(x):
        result['mean_ci']=mean_confidence_interval(x,repeats=repeats,block_length=3)
        if np.all(x>-1):
            nav=np.r_[1.,np.cumprod(1+x)]
            result.update(total_return=float(nav[-1]-1),annualized_return=float(nav[-1]**(12/len(x))-1),
                          max_drawdown_monthly=float(np.min(nav/np.maximum.accumulate(nav)-1)))
        if len(x)>1 and x.std(ddof=1)>1e-12: result['sharpe_zero_rf']=float(np.sqrt(12)*x.mean()/x.std(ddof=1))
    return result


def phase_masks(dates):
    signal=np.array([d['signal'] for d in dates])
    return {'development':signal<='2016-12-31','historical_evaluation':(signal>'2016-12-31')&(signal<'2020-05-16'),
            'post_publication':signal>='2020-05-16','all':np.ones(len(signal),dtype=bool)}


def run_china_amplitude(inputs,repeats=999):
    return _run_amplitude(inputs,repeats,protocol(repeats),require_legacy_prices=True)


def _run_amplitude(inputs,repeats,p,*,require_legacy_prices):
    """Shared statistics; public adapters must validate their own input contract."""
    n,m=inputs.eligible.shape
    if (not 6<=n<=240 or not 40<=m<=2000 or n!=len(inputs.dates) or m!=len(inputs.symbols) or inputs.features.shape!=(n,m,4)
            or inputs.forward.shape!=(n,m) or inputs.entry_bad.shape!=(n,m) or inputs.exit_bad.shape!=(n,m)
            or set(inputs.contexts)!={'size','industry','restricted'} or any(v.shape!=(n,m) for v in inputs.contexts.values())):
        raise ValueError('Monthly input matrices are not aligned.')
    for i,d in enumerate(inputs.dates):
        if not d['signal']<d['entry']<d['exit'] or (i and inputs.dates[i-1]['exit']!=d['entry']):
            raise ValueError('Monthly timing must be consecutive with next-session execution after the signal.')
    if require_legacy_prices and inputs.identity.get('research_domain')!='synthetic' and inputs.identity.get('provider')!='synthetic':
        from .china_price_integrity import require_price_integrity
        archive_hash=inputs.identity.get('archive',{}).get('sha256')
        if not archive_hash: raise ValueError('Chinese price integrity requires a bound source archive hash.')
        require_price_integrity(inputs.audit.get('price_integrity'),archive_hash,signal_first=inputs.dates[0]['signal'],
                                last_exit=inputs.dates[-1]['exit'],symbol_count=m)
    rows=[]; books={name:[] for name in NAMES}; previous={name:None for name in NAMES}
    source_digest=hashlib.sha256()
    for i,date in enumerate(inputs.dates):
        common=inputs.eligible[i]&np.isfinite(inputs.features[i]).all(axis=1)
        size=inputs.contexts['size'][i]; industry=inputs.contexts['industry'][i]
        common &= np.isfinite(size)&(size>0)&np.isfinite(industry)&(industry>0)&(inputs.contexts['restricted'][i]==0)
        selected=np.flatnonzero(common); k=len(selected)
        if k<p['minimum_cross_section']:
            rows.append({**date,'common_universe':k,'missing_forward_endpoints':None,
                         'entry_restricted_or_flat':None,'exit_restricted_or_flat':None,'equal_weight_return':None,
                         'status':'insufficient_signal_universe'})
            for name in NAMES:
                books[name].append({**{key:None for key in ('rank_ic','long_gross','bottom_gross','spread_gross','long_excess',
                    'traded_notional_proxy','size_rank_correlation','volatility_rank_correlation','reversal_rank_correlation',
                    'amplitude_rank_correlation','entry_blocked_target_weight','exit_blocked_target_weight','top_log_size_minus_universe')},
                    'cost_proxy':{str(bps):None for bps in p['costs_bps_per_side']}})
                previous[name]=None
            source_digest.update((date['signal']+':insufficient_signal_universe').encode())
            continue
        f=inputs.features[i,selected]; scores=factor_scores(f,size[selected],industry[selected])
        returns=inputs.forward[i]; available=np.isfinite(returns[selected])&(returns[selected]>-1)
        complete=bool(available.all())
        row={**date,'common_universe':k,'missing_forward_endpoints':int((~available).sum()),
             'status':'complete_outcomes' if complete else 'missing_forward_endpoints',
             'entry_restricted_or_flat':int(inputs.entry_bad[i,selected].sum()),
             'exit_restricted_or_flat':int(inputs.exit_bad[i,selected].sum()),
             'equal_weight_return':float(returns[selected].mean()) if complete else None}
        rows.append(row)
        for name in NAMES:
            score=scores[name]; top=fractional_tail(np.round(score,12),.2,high=True); bottom=fractional_tail(np.round(score,12),.2)
            weights=np.zeros(m); weights[selected]=top
            source_digest.update(name.encode()); source_digest.update(np.asarray(score,dtype='<f8').tobytes())
            old=previous[name]
            turnover=float(np.abs(weights-old).sum()) if old is not None else (1. if i==0 else None)
            gross=float(top@returns[selected]) if complete else None
            low=float(bottom@returns[selected]) if complete else None
            # Drift is a NAV weight, not an unscaled previous target. No forced liquidation on membership exit.
            if complete and gross>-1:
                drift=np.zeros(m); drift[selected]=top*(1+returns[selected])/(1+gross); previous[name]=drift
            else: previous[name]=None
            if i==n-1 and turnover is not None:
                turnover=turnover+1+gross if gross is not None else None
            costs={str(bps):(gross if bps==0 else gross-turnover*bps/10000 if gross is not None and turnover is not None else None)
                   for bps in p['costs_bps_per_side']}
            detail={'rank_ic':rank_correlation(score,returns[selected]) if complete else None,
                    'long_gross':gross,'bottom_gross':low,'spread_gross':gross-low if complete else None,
                    'long_excess':gross-row['equal_weight_return'] if complete else None,
                    'traded_notional_proxy':turnover,'cost_proxy':costs,
                    'size_rank_correlation':rank_correlation(score,np.log(size[selected])),
                    'volatility_rank_correlation':rank_correlation(score,f[:,2]),
                    'reversal_rank_correlation':rank_correlation(score,-f[:,3]),
                    'amplitude_rank_correlation':rank_correlation(score,f[:,0]),
                    'entry_blocked_target_weight':float(top@inputs.entry_bad[i,selected]),
                    'exit_blocked_target_weight':float(top@inputs.exit_bad[i,selected]),
                    'top_log_size_minus_universe':float(top@np.log(size[selected])-np.log(size[selected]).mean())}
            books[name].append(detail)
    summaries={}; inference={}; masks=phase_masks(inputs.dates)
    for phase,mask in masks.items():
        idx=np.flatnonzero(mask); summaries[phase]={}
        for name,periods in books.items():
            subset=[periods[i] for i in idx]
            item={key:_summary([d[key] for d in subset],repeats) for key in ('rank_ic','long_gross','long_excess','spread_gross')}
            # IC is not a portfolio return; do not expose meaningless compounded-IC performance.
            item['rank_ic']={k:v for k,v in item['rank_ic'].items() if k in {'periods','observed_periods','missing_periods','mean','mean_ci'}}
            item['cost_proxy']={str(bps):_summary([d['cost_proxy'][str(bps)] for d in subset],repeats) for bps in p['costs_bps_per_side']}
            item['diagnostic_periods']=sum(d['size_rank_correlation'] is not None for d in subset)
            item['diagnostics']={key:float(np.mean([d[key] for d in subset if d[key] is not None])) if any(d[key] is not None for d in subset) else None
                                 for key in ('size_rank_correlation','volatility_rank_correlation','reversal_rank_correlation','amplitude_rank_correlation',
                                             'entry_blocked_target_weight','exit_blocked_target_weight','top_log_size_minus_universe')}
            summaries[phase][name]=item
        if len(idx)>=6:
            deltas=np.array([[books[a][i]['long_gross']-books[b][i]['long_gross']
                              if books[a][i]['long_gross'] is not None and books[b][i]['long_gross'] is not None else np.nan
                              for a,b in p['comparisons']] for i in idx])
            inference[phase]=simultaneous_mean_bands(deltas,repeats=repeats,block_length=3,seed=p['seed'])
        else: inference[phase]={'status':'fewer_than_six_months','bands':[None]*3}
    observed=sum(r['status']=='complete_outcomes' for r in rows)
    quality={'status':'incomplete_history' if observed<n else 'complete_endpoints_unverified_execution',
             'scheduled_months':n,'complete_outcome_months':observed,'unavailable_outcome_months':n-observed,
             'insufficient_signal_months':[r['signal'] for r in rows if r['status']=='insufficient_signal_universe'],
             'promotion_allowed':False,'full_period_performance_identified':observed==n,
             'mean_scope':'Descriptive means of observable months only; missingness may be nonrandom.',
             'execution_certified':False}
    synthetic=inputs.identity.get('research_domain')=='synthetic' or inputs.identity.get('provider')=='synthetic'
    return {'kind':'china_amplitude_study','data_kind':'synthetic' if synthetic else 'cn_equity_monthly_research_proxy','source':SOURCE,
            'candidate_definitions':definitions(),'protocol':p,'data_identity':inputs.identity,'data_audit':inputs.audit,
            'dates':rows,'books':books,'summary':summaries,'inference':inference,'signal_sha256':source_digest.hexdigest(),'quality':quality,
            'raw_data_retained':False,'llm_calls':0,'is_new_market_validation':False,
            'limitations':['User-supplied historical snapshots; original data vendor, historical revisions and constituent completeness not independently certified.',
                          'Twenty complete valid sessions required; original report allows at least ten effective sessions. No window or tail-parameter optimization.',
                          'CSI subset and next-open implementation differ from the original full-A-share backtest.',
                          'Monthly forward-price portfolios assume executable marks. Actual blocked trading weight is disclosed; fees are sensitivity proxies, not certified net PnL.',
                          'Long-short spread is a factor diagnostic; no A-share short availability, borrow, taxes or capacity certification.',
                          'Missing common-universe endpoints invalidate the entire month; no stock is removed based on future return availability.',
                          'Observed-month averages condition on endpoint availability and cannot establish full-period or executable returns.',
                          'The source calendars are cross-checked against each other, not independently certified against exchange records.',
                          'Post-publication labels refer to calendar dates, not an untouched research holdout. Other local projects have reused this market history.',
                          'Control residuals test incremental association; they are not proof of causal return sources or neutral realized portfolio exposures.']}


def render_china(record):
    esc=html.escape
    parts=['<h2>中国研报：理想振幅与固定改良实验</h2>',
           '<p class="banner">中证成分历史快照上的研究实验。成交限制另列，费用仅为情景估算，不认证可交易收益。</p>',
           '<p>来源：<a href="'+esc(SOURCE['url'],quote=True)+'">'+esc(SOURCE['title'])+'</a>；20 日、25% 切割，不调参数。</p>']
    quality=record.get('quality')
    if quality:
        parts.append('<p><strong>完整收益月份：'+str(quality['complete_outcome_months'])+' / '+str(quality['scheduled_months'])+
                     '。</strong>下表均值仅涵盖可观察月份，缺失可能并非随机；不能代表完整区间收益。全部候选保持研究状态。</p>')
    if record.get('data_kind')=='synthetic': parts.append('<p><strong>合成数据：仅用于工程验证。</strong></p>')
    for phase,title in [('development','开发期'),('historical_evaluation','历史评价期'),('post_publication','研报发表后历史')]:
        parts.append('<h3>'+title+'</h3><table><tr><th>版本</th><th>月数／缺失</th><th>Rank IC</th><th>多头超额均值</th><th>多空差均值</th><th>买入受限目标权重</th></tr>')
        for name,s in record['summary'][phase].items():
            def fmt(v): return '不可估计' if v is None else format(v,'.4f')
            cells=[name,str(s['rank_ic']['periods'])+'/'+str(s['rank_ic']['missing_periods']),fmt(s['rank_ic']['mean']),
                   fmt(s['long_excess']['mean']),fmt(s['spread_gross']['mean']),fmt(s['diagnostics']['entry_blocked_target_weight'])]
            parts.append('<tr>'+''.join('<td>'+esc(c)+'</td>' for c in cells)+'</tr>')
        parts.append('</table>')
    for title,key in [('数据核验','data_audit'),('预先固定协议','protocol'),('全部成对比较区间','inference')]:
        parts.append('<details><summary>'+title+'</summary><pre>'+esc(json.dumps(record[key],ensure_ascii=False,indent=2))+'</pre></details>')
    parts.append('<details open><summary>适用边界</summary><ul>'+''.join('<li>'+esc(v)+'</li>' for v in record['limitations'])+'</ul></details>')
    return ''.join(parts)
