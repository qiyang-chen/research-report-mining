"""Separate native-return research adapter; never repair or certify Qlib prices."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np

from .china_data import (ChinaInputs,CONTEXT,_ordinary,_metadata,_aligned_calendar,
    monthly_schedule,_series,_context,file_digest,fractional_tail)
from .china_quote_contract import PRICE_FILE,RETURN_FILE,MAX_CELLS,_verify_quote_calendar,quote_return_checks
from .china_amplitude import protocol as original_protocol,definitions as original_definitions,_run_amplitude,render_china

CONTRACT='cn_native_vwap_research_v1'
FIRST_SIGNAL='2015-02-01'


def protocol(repeats=999):
    p=original_protocol(repeats)
    p.update(id=CONTRACT,signal_first=FIRST_SIGNAL,
        signal_timing='Month-end close; entry next session 09:30-10:00 VWAP; exit following monthly entry VWAP.',
        feature_basis='Daily high/low ratio plus the past 20 native VWAP returns; no Qlib close, factor or cross-day price ratios.',
        ideal_adaptation='Rank the 20 adjusted morning VWAP levels instead of the original report closing prices.',
        return_contract='CSV R[t] is an adjusted VWAP t-to-next-session return; holding [entry,exit) compounds precisely those rows.',
        contract_status='User-supplied native-return research assumption; cross-source diagnostics are not vendor certification.',
        cash_dividends='Ex-reference price adjustments may use weighted dividends and cent rounding; native returns are not cash-dividend total returns.',
        availability='Signal at close uses native returns only through row signal-1, whose end VWAP is on signal day.',
        missing_outcomes='Any missing daily return or either endpoint quote in a holding interval invalidates its outcome; never compress gaps.',
        execution='Theoretical native-return portfolio; no opening-price fills, exchange-share ledger or certified execution.',
        price_repair='None. Original Qlib studies and historical blocked evidence remain unchanged.')
    return p


def definitions():
    result=original_definitions()
    for name,spec in result.items():
        spec['id']='cn.vwap.'+name
        spec['fidelity']='VWAP-rank adaptation, not the closing-rank factor in the original report; fixed 20 sessions and 25% tail.'
        spec['formula']=spec['formula'].replace('closes','adjusted morning VWAP levels')
        if name in {'ideal_controls','ideal_size_industry'}:
            spec['formula']+='; ideal uses VWAP ranks; return20 and volatility20 use native past VWAP returns'
    return result


def native_features(high,low,volume,past_returns):
    """All inputs end on signal day; last return ends at that day's morning VWAP."""
    high,low,volume,r=[np.asarray(a,dtype=float) for a in (high,low,volume,past_returns)]
    if any(a.shape!=(20,) for a in (high,low,volume,r)): raise ValueError('Native feature window requires 20 aligned sessions.')
    valid=np.isfinite(high)&np.isfinite(low)&np.isfinite(volume)&np.isfinite(r)
    valid &= (high>low)&(low>0)&(volume>0)&(r>-1)
    if not valid.all(): return np.full(4,np.nan)
    with np.errstate(over='ignore',under='ignore',invalid='ignore'):
        amplitude=high/low-1; levels=np.cumprod(1+r)
        result=np.array([amplitude.mean(),fractional_tail(levels,.25,high=True)@amplitude-
                         fractional_tail(levels,.25)@amplitude,np.std(r,ddof=1),levels[-1]-1])
    if not np.isfinite(result).all() or not np.isfinite(levels).all() or (levels<=0).any():
        raise ValueError('Native feature arithmetic overflow or underflow.')
    return result


def compound_native(returns):
    r=np.asarray(returns,dtype=float)
    if r.ndim!=1 or not 1<=len(r)<=40: raise ValueError('Native monthly outcome needs 1..40 consecutive returns.')
    if not np.isfinite(r).all() or (r<=-1).any(): return np.nan
    with np.errstate(over='ignore',under='ignore'): gross=np.prod(1+r)
    if not np.isfinite(gross) or gross<=0: raise ValueError('Native outcome arithmetic overflow or underflow.')
    return float(gross-1)


def input_digest(inputs):
    digest=hashlib.sha256(json.dumps([inputs.dates,inputs.symbols],sort_keys=True,separators=(',',':')).encode())
    for value in (inputs.features,inputs.eligible,inputs.forward,inputs.entry_bad,inputs.exit_bad,
                  *(inputs.contexts[k] for k in ('size','industry','restricted'))):
        a=np.asarray(value,dtype='<f8').copy(); a[np.isnan(a)]=np.nan
        digest.update(str(a.shape).encode()+b'\0'+a.tobytes())
    return digest.hexdigest()


def validate_native_summary(identity,audit):
    check=audit.get('native_vwap') if isinstance(audit,dict) else None
    def sha(v): return isinstance(v,str) and len(v)==64 and all(c in '0123456789abcdef' for c in v)
    if (not isinstance(identity,dict) or identity.get('provider')!='local_native_vwap_and_invariant_amplitude'
            or identity.get('return_contract')!=CONTRACT or not isinstance(check,dict)
            or check.get('contract')!=CONTRACT or check.get('status')!='research_contract_checked'
            or check.get('price_repair_applied') is not False or check.get('execution_certified') is not False
            or not sha(check.get('input_sha256')) or not sha(identity.get('archive',{}).get('sha256'))
            or check.get('archive_sha256')!=identity['archive']['sha256']):
        raise ValueError('Unverified native VWAP research contract.')
    refs=identity.get('context_references')
    if (not isinstance(refs,list) or len(refs)!=5 or any(not isinstance(r,dict) or not sha(r.get('sha256')) for r in refs)
            or [r.get('file') for r in refs]!=[Path(f).name for f in (PRICE_FILE,RETURN_FILE,*CONTEXT.values())]
            or check.get('context_sha256')!=[r['sha256'] for r in refs]):
        raise ValueError('Unbound native VWAP inputs.')
    d=check.get('direction',{})
    keys={'same_pair_comparisons','forward_only','backward_only','both_ambiguous','neither_raw_match',
          'forward_price_pairs','backward_price_pairs','nonpositive_forward_gross'}
    if (not isinstance(d,dict) or set(d)!=keys or any(type(v) is not int or not 0<=v<=MAX_CELLS for v in d.values())
            or sum(d[k] for k in ('forward_only','backward_only','both_ambiguous','neither_raw_match'))!=d['same_pair_comparisons']
            or not d['same_pair_comparisons'] or d['forward_only']/d['same_pair_comparisons']<.95
            or d['same_pair_comparisons']>min(d['forward_price_pairs'],d['backward_price_pairs'])
            or d['backward_only'] or d['nonpositive_forward_gross']):
        raise ValueError('Native return direction is unverified or conflicting; research blocked.')


def load_native_inputs(qlib_zip,context_root,universe='csi500'):
    source=_ordinary(qlib_zip,512*1024**2); root=Path(context_root)
    files=[source,*[_ordinary(root/f,512*1024**2) for f in (PRICE_FILE,RETURN_FILE,*CONTEXT.values())]]
    stamps=[(p.stat().st_size,p.stat().st_mtime_ns) for p in files]
    with zipfile.ZipFile(source) as archive:
        original,intervals=_metadata(archive,universe); calendar,alignment=_aligned_calendar(original,root)
        schedule=[row for row in monthly_schedule(calendar,intervals) if str(calendar[row[0]].date())>=FIRST_SIGNAL]
        if len(schedule)<6: raise ValueError('Native VWAP study requires at least six months after 2015-02-01.')
        first,last=schedule[0][0]-20,schedule[-1][2]; dates=calendar[first:last+1]
        schedule=[tuple(k-first for k in row) for row in schedule]; symbols=sorted(intervals)
        if len(dates)*len(symbols)>MAX_CELLS: raise ValueError('Native projection exceeds 6,000,000 cells per CSV.')
        for path in files[1:3]: _verify_quote_calendar(path,dates)
        labels=dates.strftime('%Y-%m-%d').tolist()
        prices,price_ref=_context(files[1],labels,symbols); returns,return_ref=_context(files[2],labels,symbols)
        if (returns[np.isfinite(returns)]<=-1).any(): raise ValueError('Nonpositive native gross return requires separate loss/delisting verification.')
        shape=(len(schedule),len(symbols)); features=np.full((*shape,4),np.nan); forward=np.full(shape,np.nan)
        eligible=np.zeros(shape,bool); bad=np.ones(shape,bool); exit_bad=bad.copy(); direction=Counter()
        positions=original.get_indexer(dates); present=positions>=0; read_bytes=0; missing=[]
        for j,symbol in enumerate(symbols):
            d,_,_=quote_return_checks(prices[:,j],returns[:,j]); direction.update(d)
            eligible[:,j]=[any(a<=dates[s]<=b for a,b in intervals[symbol]) for s,_,_ in schedule]
            data={}
            for field in ('high','low','volume'):
                values=np.full(len(dates),np.nan)
                try:
                    raw,size=_series(archive,symbol,field,len(original)); read_bytes+=size
                    if read_bytes>256*1024**2: raise ValueError('Native feature reads exceed 256 MiB.')
                    values[present]=raw[positions[present]]
                except KeyError: missing.append({'symbol':symbol,'field':field})
                data[field]=values
            for i,(signal,entry,end) in enumerate(schedule):
                if not eligible[i,j]: continue
                if np.isfinite(prices[signal-20:signal+1,j]).all() and (prices[signal-20:signal+1,j]>0).all():
                    features[i,j]=native_features(*(data[f][signal-19:signal+1] for f in ('high','low','volume')),
                                                  returns[signal-20:signal,j])
                bad[i,j]=not (np.isfinite(prices[entry,j]) and prices[entry,j]>0)
                exit_bad[i,j]=not (np.isfinite(prices[end,j]) and prices[end,j]>0)
                if not bad[i,j] and not exit_bad[i,j]: forward[i,j]=compound_native(returns[entry:end,j])
        dated=[{'signal':labels[s],'entry':labels[a],'exit':labels[b]} for s,a,b in schedule]
    contexts={}; refs=[price_ref,return_ref]
    signals=[d['signal'] for d in dated]; events=sorted({value for row in dated for value in row.values()})
    for key,relative in CONTEXT.items():
        requested=events if key=='restricted' else signals
        values,ref=_context(root/relative,requested,symbols); refs.append(ref)
        if key=='restricted':
            finite=values[np.isfinite(values)]
            if not np.equal(finite,np.floor(finite)).all() or (finite<0).any(): raise ValueError('Invalid restriction flags.')
            lookup={d:i for i,d in enumerate(requested)}; contexts[key]=values[[lookup[d] for d in signals]]
            for i,row in enumerate(dated):
                bad[i]|=values[lookup[row['entry']]]!=0; exit_bad[i]|=values[lookup[row['exit']]]!=0
        else: contexts[key]=values
    contexts['industry']=np.floor(contexts['industry']/10000)
    archive_sha=file_digest(source)
    if any((p.stat().st_size,p.stat().st_mtime_ns)!=stamp for p,stamp in zip(files,stamps)):
        raise ValueError('Source changed during joint native VWAP loading.')
    identity={'provider':'local_native_vwap_and_invariant_amplitude','research_domain':'cn_equity',
              'source_scope':'cn_'+universe+'_vwap_rank_amplitude_v1','return_contract':CONTRACT,
              'archive':{'file':source.name,'bytes':stamps[0][0],'sha256':archive_sha},'context_references':refs,
              'feature_bytes_read':read_bytes,'raw_data_retained':False,'download_bytes':0}
    check={'contract':CONTRACT,'status':'research_contract_checked','archive_sha256':archive_sha,
           'context_sha256':[r['sha256'] for r in refs],'direction':dict(direction),
           'price_repair_applied':False,'execution_certified':False,'input_sha256':None,
           'scope':'Fixed native-return research assumption; no certification of all corporate actions or historical revisions.'}
    audit={'native_vwap':check,'calendar_alignment':alignment,'missing_feature_members':missing,
           'signal_first':signals[0],'signal_last':signals[-1],'last_exit':dated[-1]['exit'],
           'monthly_intervals':len(schedule),'historical_symbols':len(symbols),'raw_data_copied_bytes':0}
    result=ChinaInputs(dated,symbols,features,eligible,forward,bad,exit_bad,contexts,identity,audit)
    check['input_sha256']=input_digest(result); validate_native_summary(identity,audit)
    return result


def run_native_study(inputs,repeats=999):
    validate_native_summary(inputs.identity,inputs.audit)
    if inputs.audit['native_vwap']['input_sha256']!=input_digest(inputs): raise ValueError('Native input matrices changed after validation.')
    record=_run_amplitude(inputs,repeats,protocol(repeats),require_legacy_prices=False)
    record.update(kind='china_vwap_study',candidate_definitions=definitions(),data_kind='cn_native_vwap_research_proxy')
    record['limitations']=[v for v in record['limitations'] if 'next-open' not in v and 'forward-price' not in v]
    record['limitations'][:0]=[
        'This is a VWAP-rank adaptation, not the original closing-price factor or a repair of the old Qlib studies.',
        'Only same-day Qlib high/low ratios and positive-volume presence are used; arbitrary common daily price scaling cancels.',
        'Native adjusted returns are used under an explicit source contract; independent reference coverage is limited and discrepancies remain.',
        'Weighted ex-reference dividends and cent rounding can differ from the cash paid to a holder; native returns are not certified cash total returns.',
        'VWAP outcomes compound every native daily return; endpoint ratios, missing-return filling and Qlib factor bridges are forbidden.',
        'Hypothetical adjusted-return units are not exchange shares, company-action cash accounting or executable VWAP fills.']
    return record


def render_native(record):
    text=render_china(record)
    return text.replace('中国研报：理想振幅与固定改良实验','中国研报：VWAP 排序改写实验')
