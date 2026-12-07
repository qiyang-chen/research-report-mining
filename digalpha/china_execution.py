"""Long-only adjusted-unit accounting scenarios; not certified exchange execution."""
from dataclasses import dataclass
import hashlib
import html
import json

import numpy as np

from .china_amplitude import NAMES,SOURCE,definitions,factor_scores,protocol as signal_protocol,phase_masks,_summary,run_china_amplitude
from .china_data import fractional_tail
from .china_gaps import GAPS,common_universe,gap_audit
from .statistics import simultaneous_mean_bands

COSTS=(0,10,30)
BOOKS=(*NAMES,'equal_weight')


def protocol(repeats=999):
    return {'id':'cn_amplitude_execution_v1','signals':signal_protocol(repeats),
            'costs_bps_per_side':list(COSTS),'selection':'None; four unchanged signals, one equal-weight reference, all fee scenarios.',
            'orders':'Targets fixed at signal close; one rebalance attempt at next calendar-session open; no intramonth retries.',
            'execution':'Conditional quote/restriction scenario: opening quote positive and combined restriction=0; sells before proportional cash-limited buys.',
            'timing_limitation':'The snapshot does not certify pre-open availability of restriction flags; results are conditional scenarios, not verified fills.',
            'valuation':'Only held positions require marks. Carry prior close only with explicit confirmed suspension; unresolved held quote freezes rebalance and makes NAV unknown.',
            'unavailable_signal':'Hold existing positions and cash; do not restart, liquidate or exclude the calendar month.',
            'fees':'Actual scenario cash debit on executed notional; no leverage, no shorting, no redistribution of blocked buy targets.',
            'units':'Fractional units of the adjusted source price, not exchange shares; lot sizes and corporate-action cash flows are not certified.',
            'returns':'Pre-rebalance NAV to next pre-rebalance NAV; initial fees included, final attempted liquidation fees included in final interval.',
            'terminal':'Blocked final sales remain held; terminal marked wealth is distinct from realized cash.',
            'inference':'Joint block mean bands over nine predeclared paired improvements (three contrasts times three costs); no gap compression.',
            'market_validation':'reused_history_conditional_execution_not_promoted','bootstrap_repeats':repeats}


@dataclass
class Ledger:
    units: np.ndarray
    cash: float = 1.


def rebalance(state,opening,restriction,target,*,fee_bps=0,confirmed_suspension=None,prior_close=None):
    """Mutate quantities/cash only on admitted fills; no future prices enter this step."""
    q=np.asarray(state.units,dtype=float); p=np.asarray(opening,dtype=float); flags=np.asarray(restriction,dtype=float)
    if q.ndim!=1 or not 1<=len(q)<=2000 or p.shape!=q.shape or flags.shape!=q.shape:
        raise ValueError('Ledger observations must have aligned bounded security axes.')
    if not np.isfinite(q).all() or (q<0).any() or not np.isfinite(state.cash) or state.cash<0:
        raise ValueError('Ledger requires nonnegative finite units and cash.')
    if type(fee_bps) not in (int,float) or not np.isfinite(fee_bps) or not 0<=fee_bps<=100:
        raise ValueError('Scenario fees must be 0..100 bps per side.')
    suspension=np.zeros(len(q),bool) if confirmed_suspension is None else np.asarray(confirmed_suspension)
    prior=np.full(len(q),np.nan) if prior_close is None else np.asarray(prior_close,dtype=float)
    if suspension.shape!=q.shape or suspension.dtype!=bool or prior.shape!=q.shape:
        raise ValueError('Suspension evidence and prior marks must match the security axis.')
    if target is not None:
        target=np.asarray(target,dtype=float)
        if target.shape!=q.shape or not np.isfinite(target).all() or (target<0).any() or target.sum()>1+1e-12:
            raise ValueError('Targets must be nonnegative finite long-only weights with total at most one.')
    quoted=np.isfinite(p)&(p>0); carried=~quoted&suspension&np.isfinite(prior)&(prior>0)
    marks=np.where(quoted,p,np.where(carried,prior,np.nan)); held=q>0
    unknown=held&~np.isfinite(marks); before=None if unknown.any() else float(state.cash+q[held]@marks[held])
    result={'nav_before':before,'nav_after':before,'fees':0.,'traded_notional':0.,'cash':float(state.cash),
            'blocked_buy_weight':None,'blocked_sell_weight':None,'unpriced_held':int(unknown.sum()),
            'stale_held':int((held&carried).sum()),'held_count':int(held.sum()),
            'status':'unknown_held_quote' if unknown.any() else 'no_signal' if target is None else 'rebalanced'}
    if before is None or target is None: return result
    if before<=0: raise ValueError('Nonpositive portfolio wealth cannot be rebalanced.')
    fee=fee_bps/10000; tradeable=quoted&(flags==0)&~suspension
    current=np.zeros(len(q)); current[held]=q[held]*marks[held]
    change=target*before-current
    result['blocked_buy_weight']=float(np.maximum(change[~tradeable],0).sum()/before)
    result['blocked_sell_weight']=float(np.maximum(-change[~tradeable],0).sum()/before)
    sales=np.where(tradeable,np.maximum(-change,0),0)
    sell_units=np.zeros(len(q)); sell_units[tradeable]=np.minimum(q[tradeable],sales[tradeable]/p[tradeable])
    full_exit=tradeable&(target==0); sell_units[full_exit]=q[full_exit]
    sales[tradeable]=sell_units[tradeable]*p[tradeable]
    q=q-sell_units; cash=float(state.cash+sales.sum()*(1-fee))
    purchases=np.where(tradeable,np.maximum(change,0),0); wanted=float(purchases.sum())
    if wanted>0: purchases*=min(1.,cash/(wanted*(1+fee)))
    q[tradeable]+=purchases[tradeable]/p[tradeable]
    cash-=float(purchases.sum())*(1+fee)
    if cash < -1e-10 or (q<0).any(): raise RuntimeError('Cash/position conservation violated.')
    cash=max(0.,cash); paid=float((sales.sum()+purchases.sum())*fee)
    held=q>0; after=float(cash+q[held]@marks[held])
    if not np.isclose(after,before-paid,rtol=1e-11,atol=1e-12): raise RuntimeError('Self-financing ledger identity failed.')
    state.units=q; state.cash=cash
    result.update(nav_after=after,fees=paid,traded_notional=float(sales.sum()+purchases.sum()),cash=cash,
                  held_count=int(held.sum()),stale_held=int((held&carried).sum()))
    return result


def formed_targets(inputs):
    n,m=inputs.eligible.shape; targets={name:[] for name in BOOKS}; signal_digest=hashlib.sha256()
    for i,date in enumerate(inputs.dates):
        selected=np.flatnonzero(common_universe(inputs,i)); k=len(selected)
        if k<40:
            for name in BOOKS: targets[name].append(None)
            signal_digest.update((date['signal']+':insufficient_signal_universe').encode()); continue
        scores=factor_scores(inputs.features[i,selected],inputs.contexts['size'][i,selected],inputs.contexts['industry'][i,selected])
        for name in NAMES:
            score=scores[name]; weights=np.zeros(m); weights[selected]=fractional_tail(np.round(score,12),.2,high=True)
            targets[name].append(weights)
            signal_digest.update(name.encode()); signal_digest.update(np.asarray(score,dtype='<f8').tobytes())
        weights=np.zeros(m); weights[selected]=1/k; targets['equal_weight'].append(weights)
    return targets,signal_digest.hexdigest()


def _returns(events):
    values=[]
    for i in range(len(events)-1):
        a=events[i]['nav_before']; b=events[i+1]['nav_after'] if i==len(events)-2 else events[i+1]['nav_before']
        values.append(float(b/a-1) if a is not None and b is not None and a>0 else None)
    return values


def run_china_execution(inputs,repeats=999):
    fixed=protocol(repeats); base=run_china_amplitude(inputs,repeats); e=inputs.execution
    n,m=inputs.eligible.shape
    if e is None or e['dates']!=[d['entry'] for d in inputs.dates]+[inputs.dates[-1]['exit']]:
        raise ValueError('Execution events must match every entry plus the final exit.')
    if any(e[k].shape!=(n+1,m) for k in ('open','restriction','confirmed_suspension','last_close')):
        raise ValueError('Execution matrices are not aligned.')
    targets,signal_hash=formed_targets(inputs)
    if signal_hash!=base['signal_sha256']: raise RuntimeError('Execution targets differ from the fixed original signal definition.')
    books={}; summaries={phase:{} for phase in phase_masks(inputs.dates)}; paths={}; masks=phase_masks(inputs.dates)
    columns=('nav_before','nav_after','fees','cash','traded_notional','blocked_buy_weight','blocked_sell_weight','unpriced_held','stale_held','held_count')
    for cost in COSTS:
        books[str(cost)]={}; paths[str(cost)]={}
        for name in BOOKS:
            state=Ledger(np.zeros(m)); events=[]; digest=hashlib.sha256(); blockers={}
            for k in range(n+1):
                target=targets[name][k] if k<n else np.zeros(m)
                event=rebalance(state,e['open'][k],e['restriction'][k],target,fee_bps=cost,
                                confirmed_suspension=e['confirmed_suspension'][k],prior_close=e['last_close'][k])
                events.append(event)
                # Diagnostic only: do not use retrospective gap labels to make a trading decision.
                if event['unpriced_held']:
                    valid=np.isfinite(e['open'][k])&(e['open'][k]>0)
                    carried=e['confirmed_suspension'][k]&np.isfinite(e['last_close'][k])&(e['last_close'][k]>0)
                    for j in np.flatnonzero((state.units>0)&~valid&~carried):
                        symbol=inputs.symbols[j]
                        if symbol not in blockers:
                            blockers[symbol]={'symbol':symbol,'first_unknown_event':e['dates'][k],'unknown_events':0,
                                              'first_gap_evidence':GAPS.get(int(e['gap_code'][k,j]),'unclassified'),
                                              'prior_close_age_at_first':int(e['last_close_age'][k,j])}
                        blockers[symbol]['unknown_events']+=1; blockers[symbol]['last_unknown_event']=e['dates'][k]
                digest.update(np.asarray(state.units,dtype='<f8').tobytes()); digest.update(np.asarray([state.cash],dtype='<f8').tobytes())
            series=_returns(events); paths[str(cost)][name]=series
            books[str(cost)][name]={'returns':series,'events':{col:[v[col] for v in events] for col in columns},
                                   'state_sha256':digest.hexdigest(),'terminal_nav':events[-1]['nav_after'],
                                   'terminal_cash':float(state.cash),'terminal_held_count':int((state.units>0).sum()),
                                   'unknown_nav_events':sum(v['nav_before'] is None for v in events),
                                   'unavailable_signal_months':sum(t is None for t in targets[name]),
                                   'valuation_blocker_count':len(blockers),
                                   'valuation_blockers':sorted(blockers.values(),key=lambda d:(-d['unknown_events'],d['symbol']))[:10]}
        for phase,mask in masks.items():
            summaries[phase][str(cost)]={}; idx=np.flatnonzero(mask)
            for name in BOOKS:
                own=paths[str(cost)][name]; benchmark=paths[str(cost)]['equal_weight']
                excess=[own[i]-benchmark[i] if own[i] is not None and benchmark[i] is not None else None for i in idx]
                active=_summary(excess,repeats)
                active={key:value for key,value in active.items() if key in {'periods','observed_periods','missing_periods','mean','mean_ci'}}
                summaries[phase][str(cost)][name]={'returns':_summary([own[i] for i in idx],repeats),'excess_vs_same_cost_reference':active}
    inference={}; contrasts=[(cost,a,b) for cost in COSTS for a,b in fixed['signals']['comparisons']]
    for phase,mask in masks.items():
        idx=np.flatnonzero(mask)
        deltas=np.array([[paths[str(c)][a][i]-paths[str(c)][b][i] if paths[str(c)][a][i] is not None and paths[str(c)][b][i] is not None else np.nan
                          for c,a,b in contrasts] for i in idx])
        inference[phase]=simultaneous_mean_bands(deltas,repeats=repeats,block_length=3,seed=829) if len(idx)>=6 else {'status':'fewer_than_six_months','bands':[None]*len(contrasts)}
    return {'kind':'china_execution_study','data_kind':base['data_kind'],'source':SOURCE,'candidate_definitions':definitions(),
            'protocol':fixed,'data_identity':inputs.identity,'data_audit':inputs.audit,'gap_audit':gap_audit(inputs),
            'event_dates':e['dates'],'signal_dates':[d['signal'] for d in inputs.dates],
            'signal_sha256':signal_hash,'signal_matches_original_engine':True,'books':books,'summary':summaries,
            'theoretical_reference':{'quality':base['quality'],'summary':base['summary']},
            'inference':inference,'contrast_order':[list(c) for c in contrasts],
            'quality':{'promotion_allowed':False,'execution_certified':False,'status':'conditional_accounting_scenario',
                       'monthly_ic_rule':'Original full-common-universe IC retained separately; no future-dependent security filtering.',
                       'suspension_evidence':e['status_evidence']},
            'raw_data_retained':False,'llm_calls':0,'is_new_market_validation':False,
            'limitations':base['limitations']+[
                'Execution scenarios supersede the old turnover fee proxy; no full-day high/low/volume is used to choose opening fills.',
                'Restriction snapshots have unverified publication timing; apparent fills are conditional, not certified historical executions.',
                'Confirmed suspension carry support is tested, but no complete suspension/delisting source was supplied for this real experiment.',
                'An unknown held price suspends valuation and rebalancing, not ownership. Resumed marks never reset units or cash.',
                'Signal gaps preserve existing holdings. This deterministic data-availability policy is not evidence of a tradable alpha.']}


def render_execution(record):
    esc=html.escape; parts=['<h2>中国因子：报价缺口与持仓会计实验</h2>',
        '<p class="banner">固定信号、持仓与现金逐期衔接。交易限制的历史可用时间未认证，以下是条件情景，不代表真实可成交收益。</p>']
    audit=record['gap_audit']; parts.append('<p>缺失端点观察数：'+str(audit['missing_endpoint_observations'])+'。限制标记不等同于停牌原因；未知价格保持未知。</p>')
    parts.append('<h3>研报发表后的历史：每边 10 bps 情景</h3><table><tr><th>版本</th><th>可观察月／计划月</th><th>观察月收益均值</th><th>观察月超额均值</th><th>最终仍持有股票数</th></tr>')
    for name,s in record['summary']['post_publication']['10'].items():
        def fmt(v): return '不可估计' if v is None else f'{v:.4%}'
        r=s['returns']; cells=[name,f"{r['observed_periods']} / {r['periods']}",fmt(r['mean']),fmt(s['excess_vs_same_cost_reference']['mean']),str(record['books']['10'][name]['terminal_held_count'])]
        parts.append('<tr>'+''.join('<td>'+esc(c)+'</td>' for c in cells)+'</tr>')
    parts.append('</table><p>均值只描述可观察月份。股票池 IC 与持仓收益具有不同的覆盖条件，不能把覆盖改善直接解释成因子有效。</p>')
    blockers={name:book['valuation_blockers'] for name,book in record['books']['10'].items()}
    parts.append('<details open><summary>导致持仓估值中断的股票：10 bps 情景</summary><pre>'+esc(json.dumps(blockers,ensure_ascii=False,indent=2))+'</pre></details>')
    for title,key in [('缺口证据','gap_audit'),('固定规则','protocol'),('所有费用与时期','summary'),('成对区间','inference'),('适用边界','limitations')]:
        parts.append('<details><summary>'+title+'</summary><pre>'+esc(json.dumps(record[key],ensure_ascii=False,indent=2))+'</pre></details>')
    return ''.join(parts)
