"""Read-only checks of native VWAP return timing, adjustments and quote units."""
from collections import Counter
import csv
import hashlib
import html
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

from .china_data import _ordinary, _metadata, _aligned_calendar, monthly_schedule, _series, _context, file_digest
from .china_price_integrity import transition_findings

PROTOCOL = 'cn_vwap_contract_diagnostic_v1'
PRICE_FILE = 'vars/Base/S_DQ_VWAP_0930_1000.csv'
RETURN_FILE = 'vars/Base/S_DQ_RET_VWAP_0930_1000.csv'
DIRECTION_ATOL = 1e-6
ADJUSTMENT_RTOL = 1e-5
RANGE_RTOL = 2e-5
MAX_CELLS = 6000000


def _verify_quote_calendar(path, selected):
    with path.open(encoding='utf-8-sig',newline='') as stream:
        line=stream.readline(256*1024+1)
    if len(line)>256*1024: raise ValueError('Quote calendar header exceeds 256 KiB.')
    try: header=next(csv.reader([line],strict=True))
    except (csv.Error,StopIteration) as exc: raise ValueError('Malformed quote calendar header.') from exc
    if not 2<=len(header)<=10001 or len(set(header))!=len(header):
        raise ValueError('Invalid quote calendar columns.')
    dates=pd.DatetimeIndex(pd.to_datetime(header[1:],format='%Y-%m-%d',errors='raise'))
    if dates.hasnans or dates.has_duplicates or not dates.is_monotonic_increasing:
        raise ValueError('Quote calendar must be chronological and unique.')
    window=dates[(dates>=selected[0]) & (dates<=selected[-1])]
    if not window.equals(selected):
        raise ValueError('Quote calendar disagrees with the selected shared sessions; next-session returns cannot be aligned.')


def quote_return_checks(price, returns):
    """Challenge a declared forward-return convention on the same usable pairs.

    Neither matching raw prices is allowed on corporate-action days; it is not
    automatically a timestamp error. Flat or repeating returns are ambiguous.
    """
    price, returns = [np.asarray(a, dtype=float) for a in (price, returns)]
    if price.ndim != 1 or len(price)<3 or returns.shape != price.shape:
        raise ValueError('Quote and return arrays need matching chronological axes of at least three dates.')
    positive = np.isfinite(price) & (price > 0)
    pair = positive[:-1] & positive[1:]
    gross = np.full(len(price)-1, np.nan)
    with np.errstate(over='ignore',under='ignore'):
        np.divide(price[1:], price[:-1], out=gross, where=pair)
    if (pair & (~np.isfinite(gross) | (gross<=0))).any():
        raise ValueError('Quote ratio overflow or underflow; source units must be reviewed.')
    same = pair & np.isfinite(returns[:-1]) & np.isfinite(returns[1:])
    forward = np.abs(gross-1-returns[:-1]) <= DIRECTION_ATOL
    backward = np.abs(gross-1-returns[1:]) <= DIRECTION_ATOL
    masks = {'forward_only': same & forward & ~backward, 'backward_only': same & backward & ~forward,
             'both_ambiguous': same & forward & backward, 'neither_raw_match': same & ~forward & ~backward}
    usable = pair & np.isfinite(returns[:-1]) & (returns[:-1] > -1)
    adjustment = np.full(len(gross), np.nan)
    with np.errstate(over='ignore',under='ignore'):
        np.divide(1+returns[:-1], gross, out=adjustment, where=usable)
    if (usable & (~np.isfinite(adjustment) | (adjustment<=0))).any():
        raise ValueError('Implied adjustment overflow or underflow; source units must be reviewed.')
    counts = {key: int(mask.sum()) for key, mask in masks.items()}
    counts.update(same_pair_comparisons=int(same.sum()), forward_price_pairs=int((pair & np.isfinite(returns[:-1])).sum()),
                  backward_price_pairs=int((pair & np.isfinite(returns[1:])).sum()),
                  nonpositive_forward_gross=int((pair & np.isfinite(returns[:-1]) & (returns[:-1]<=-1)).sum()))
    return counts, adjustment, masks


def adjustment_checks(implied, factor, resets):
    implied, factor = [np.asarray(a, dtype=float) for a in (implied, factor)]
    resets = np.asarray(resets, dtype=bool)
    if implied.ndim!=1 or factor.shape!=(len(implied)+1,) or resets.shape!=implied.shape:
        raise ValueError('Adjustment comparisons must align consecutive dates and reset markers.')
    valid_factor = np.isfinite(factor) & (factor>0)
    ratio = np.full(len(implied),np.nan)
    paired=valid_factor[1:] & valid_factor[:-1]
    with np.errstate(over='ignore',under='ignore'):
        np.divide(factor[1:],factor[:-1],out=ratio,where=paired)
    if (paired & (~np.isfinite(ratio) | (ratio<=0))).any():
        raise ValueError('Factor ratio overflow or underflow.')
    valid = np.isfinite(implied) & (implied>0) & np.isfinite(ratio) & (ratio>0)
    relative = np.full(len(implied),np.nan)
    with np.errstate(over='ignore',under='ignore'):
        np.divide(implied,ratio,out=relative,where=valid)
    if (valid & (~np.isfinite(relative) | (relative<=0))).any():
        raise ValueError('Adjustment ratio overflow or underflow.')
    relative -= 1
    ordinary = valid & ~resets
    agrees = np.abs(relative)<=ADJUSTMENT_RTOL
    action = ordinary & (np.abs(ratio-1)>1e-4)
    counts = {'ordinary_comparisons':int(ordinary.sum()), 'ordinary_agreements':int((ordinary & agrees).sum()),
              'ordinary_disagreements':int((ordinary & ~agrees).sum()), 'factor_change_comparisons':int(action.sum()),
              'factor_change_agreements':int((action & agrees).sum()),
              'disagreements_above_0_1_percent':int((ordinary & (np.abs(relative)>1e-3)).sum()),
              'resets_with_quote_return_pair':int((resets & valid).sum()),
              'resets_without_quote_return_pair':int((resets & ~valid).sum())}
    return counts, ratio, relative, ordinary & ~agrees, resets & valid


def quote_range_checks(price, high, low, factor):
    price, high, low, factor = [np.asarray(a,dtype=float) for a in (price,high,low,factor)]
    if price.ndim!=1 or any(a.shape!=price.shape for a in (high,low,factor)):
        raise ValueError('Quote-range inputs must share the date axis.')
    valid = np.isfinite(price) & (price>0) & np.isfinite(high) & np.isfinite(low) & np.isfinite(factor)
    valid &= (factor>0) & (low>0) & (high>=low)
    upper=np.full(len(price),np.nan); lower=upper.copy()
    with np.errstate(over='ignore',under='ignore'):
        np.divide(high,factor,out=upper,where=valid); np.divide(low,factor,out=lower,where=valid)
    if (valid & (~np.isfinite(upper) | ~np.isfinite(lower) | (lower<=0))).any():
        raise ValueError('Price range overflow or underflow.')
    outside=valid & ((price<lower*(1-RANGE_RTOL)) | (price>upper*(1+RANGE_RTOL)))
    return {'comparisons':int(valid.sum()),'outside_declared_daily_range':int(outside.sum())},lower,upper,outside


def audit_quote_contract(qlib_zip,context_root,universe='csi500'):
    source=_ordinary(qlib_zip,512*1024**2); before=source.stat()
    context_files=[_ordinary(Path(context_root)/relative,512*1024**2) for relative in (PRICE_FILE,RETURN_FILE)]
    context_stamps=[p.stat() for p in context_files]
    with zipfile.ZipFile(source) as archive:
        original,intervals=_metadata(archive,universe)
        calendar,calendar_audit=_aligned_calendar(original,context_root)
        schedule=monthly_schedule(calendar,intervals)
        first,last=schedule[0][0]-20,schedule[-1][2]
        dates=calendar[first:last+1]; symbols=sorted(intervals)
        if len(dates)*len(symbols)>MAX_CELLS:
            raise ValueError('Quote diagnostic exceeds 6,000,000 projected cells per CSV.')
        for path in context_files: _verify_quote_calendar(path,dates)
        labels=dates.strftime('%Y-%m-%d').tolist()
        prices,price_ref=_context(Path(context_root)/PRICE_FILE,labels,symbols)
        returns,return_ref=_context(Path(context_root)/RETURN_FILE,labels,symbols)
        direction=Counter(); adjustments=Counter(); ranges=Counter(); missing=Counter()
        examples={key:[] for key in ('backward_only','adjustment_disagreement','range_disagreement','reset_evidence')}
        digest=hashlib.sha256(json.dumps(labels,separators=(',',':')).encode()); read_bytes=0; reset_count=0
        date_positions=original.get_indexer(dates); present=date_positions>=0

        def note(row,category):
            if len(examples[category])<8: examples[category].append(row)

        for j,symbol in enumerate(symbols):
            data={}
            for field in ('close','factor','change','high','low'):
                values=np.full(len(dates),np.nan)
                try:
                    all_values,size=_series(archive,symbol,field,len(original)); read_bytes+=size
                    if read_bytes>256*1024**2: raise ValueError('Quote diagnostic exceeds 256 MiB of ZIP feature reads.')
                    values[present]=all_values[date_positions[present]]
                except KeyError: missing[field]+=1
                data[field]=values
            d,g,masks=quote_return_checks(prices[:,j],returns[:,j]); direction.update(d)
            findings,_=transition_findings(data['close'],data['factor'],data['change'])
            resets=np.zeros(len(dates)-1,bool)
            for row in findings:
                if row['reason']=='normalization_reset_signature': resets[row['index']-1]=True
            reset_count+=int(resets.sum())
            a,q,relative,conflict,reset_valid=adjustment_checks(g,data['factor'],resets); adjustments.update(a)
            r,lower,upper,outside=quote_range_checks(prices[:,j],data['high'],data['low'],data['factor']); ranges.update(r)
            # Hash complete diagnostic vectors in C, rather than serializing every
            # conflict as a Python dict. Only bounded examples become JSON.
            digest.update(symbol.encode()+b'\n')
            vectors={'implied_adjustment':g,'qlib_factor_ratio':q,'relative_difference':relative,
                     'lower_range':lower,'upper_range':upper,'vwap':prices[:,j],
                     **masks,'reset':resets,'range_conflict':outside}
            for name,vector in vectors.items():
                values=np.asarray(vector,dtype='<f8').copy(); values[np.isnan(values)]=np.nan
                digest.update(name.encode()+b'\0'); digest.update(values.tobytes())
            for k in np.flatnonzero(masks['backward_only'])[:8-len(examples['backward_only'])]:
                note({'symbol':symbol,'start':labels[k],'end':labels[k+1]},'backward_only')
            for k in np.flatnonzero(conflict)[:8-len(examples['adjustment_disagreement'])]:
                note({'symbol':symbol,'date':labels[k+1],'vwap_implied_adjustment':float(g[k]),
                      'qlib_factor_ratio':float(q[k]),'relative_difference':float(relative[k])},'adjustment_disagreement')
            for k in np.flatnonzero(outside)[:8-len(examples['range_disagreement'])]:
                note({'symbol':symbol,'date':labels[k],'vwap':float(prices[k,j]),
                      'qlib_low_div_factor':float(lower[k]),'qlib_high_div_factor':float(upper[k])},'range_disagreement')
            for k in np.flatnonzero(resets)[:8-len(examples['reset_evidence'])]:
                note({'symbol':symbol,'date':labels[k+1],'quote_return_pair_present':bool(reset_valid[k]),
                      'vwap_implied_adjustment':float(g[k]) if reset_valid[k] else None,
                      'qlib_factor_ratio':float(q[k]) if reset_valid[k] else None,
                      'bridge_application_allowed':False},'reset_evidence')
    sha=file_digest(source); after=source.stat()
    if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
        raise ValueError('Qlib source changed during quote contract diagnosis.')
    for path,stamp in zip(context_files,context_stamps):
        latest=path.stat()
        if (stamp.st_size,stamp.st_mtime_ns)!=(latest.st_size,latest.st_mtime_ns):
            raise ValueError('VWAP context changed during joint quote contract diagnosis.')
    coverage={}
    for name,matrix in (('price',prices),('return',returns)):
        valid=np.isfinite(matrix)
        if name=='price': valid &= matrix>0
        daily=valid.sum(axis=1); observed=np.flatnonzero(daily)
        coverage[name]={'observations':int(daily.sum()),'first_observed':labels[observed[0]] if len(observed) else None,
                        'last_observed':labels[observed[-1]] if len(observed) else None,
                        'all_missing_sessions':int((daily==0).sum()),
                        'yearly':[{'year':int(year),'observations':int(daily[dates.year==year].sum()),
                                   'sessions':int((dates.year==year).sum())} for year in sorted(set(dates.year))]}
    return {'kind':'china_quote_contract_audit','protocol':PROTOCOL,'universe':universe,'status':'diagnosed',
            'data_kind':'source_contract_diagnostic','is_new_market_validation':False,'research_admission':'not_granted',
            'archive':{'file':source.name,'bytes':before.st_size,'sha256':sha},'context_references':[price_ref,return_ref],
            'scope':{'first':labels[0],'last':labels[-1],'sessions':len(labels),'historical_symbols':len(symbols),
                     'cells_per_csv':len(labels)*len(symbols)},
            'observed_coverage':coverage,
            'direction_evidence':dict(direction),'adjustment_evidence':dict(adjustments),'quote_range_evidence':dict(ranges),
            'normalization_reset_count':reset_count,'missing_feature_members':dict(missing),
            'examples':examples,'evidence_sha256':digest.hexdigest(),'feature_bytes_read':read_bytes,
            'calendar_alignment':calendar_audit,'raw_data_copied_bytes':0,'network_calls':0,'llm_calls':0,
            'method':{'declared_return_timing':'row_t_to_next_session','direction_absolute_tolerance':DIRECTION_ATOL,
                      'adjustment_relative_tolerance':ADJUSTMENT_RTOL,'range_relative_tolerance':RANGE_RTOL,
                      'direction_comparison_uses_same_pairs':True,'quote_calendars_match_selected_sessions':True,'changes_source_prices':False},
            'digest_encoding':'Dates as compact JSON; symbol newline; fixed ordered diagnostic names plus NUL and canonical-NaN float64 little-endian vectors.',
            'limitations':['Timing agreement is numerical evidence, not certification of the data production process.',
                           'Raw VWAP and adjusted returns differ on action days; neither raw-direction match alone proves a timestamp error.',
                           'Implied adjustment equals (1+return[t])/(VWAP[t+1]/VWAP[t]); its meaning requires a declared price-unit and return contract.',
                           'Qlib close/factor may retain source-specific share-unit adjustments; a factor ratio alone cannot certify a bridge.',
                           'Range disagreement tests a common-unit hypothesis; it does not prove which provider is wrong.',
                           'All historical identifiers are checked across the scope, including nonmember and missing-lifetime dates.',
                           'No prices, return matrices, candidate corrections or new factor performance are stored or applied.']}


def render_quote_contract(record):
    esc=html.escape
    d=record['direction_evidence']; a=record['adjustment_evidence']; r=record['quote_range_evidence']
    rows=[('同一日期对的方向比较',d['same_pair_comparisons']),('仅匹配当天至下一交易日',d['forward_only']),
          ('仅匹配前一交易日至当天',d['backward_only']),('两个方向都匹配，无法区分',d['both_ambiguous']),
          ('两个原始价格方向均不匹配',d['neither_raw_match']),('非断点复权变化比较',a['ordinary_comparisons']),
          ('非断点复权变化不一致',a['ordinary_disagreements']),('同单位假设下日内价格范围不一致',r['outside_declared_daily_range'])]
    table='<table><tr><th>诊断项目</th><th>数量</th></tr>'+''.join('<tr><td>'+label+'</td><td>'+esc(str(value))+'</td></tr>' for label,value in rows)+'</table>'
    return ('<h2>本地 VWAP 收益契约检查</h2><p class="banner">诊断不批准回测，不修改价格。'
            '时间方向证据与复权、计价单位证据分开判断。</p>'+table+
            '<p>所选范围内首个实际报价日：'+esc(str(record['observed_coverage']['price']['first_observed']))+
            '；首个实际收益日：'+esc(str(record['observed_coverage']['return']['first_observed']))+'。表头日期不等于实际覆盖。</p>'+
            '<p>除权日的复权收益可以与原始价格收益不同；不能把两个方向都不匹配直接解释为错位。'
            '日内范围检查假定两套价格的时点和计价单位可比，冲突需要核查来源。</p>'+
            '<details><summary>来源、方法和有限示例</summary><pre>'+
            esc(json.dumps({k:v for k,v in record.items() if k!='calendar_alignment'},ensure_ascii=False,indent=2))+'</pre></details>')


def validate_quote_summary(record):
    """Validate the projected diagnostic used by the evidence index."""
    def digest(value):
        return isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value)
    refs=record.get('context_references')
    archive=record.get('archive')
    if (record.get('protocol')!=PROTOCOL or record.get('research_admission')!='not_granted'
            or not isinstance(record.get('universe'),str) or record['universe'] not in {'csi300','csi500'}
            or not isinstance(archive,dict) or not digest(archive.get('sha256'))
            or not isinstance(refs,list) or len(refs)!=2
            or any(not isinstance(r,dict) or not isinstance(r.get('file'),str) or not digest(r.get('sha256')) for r in refs)
            or {r['file'] for r in refs}!={Path(PRICE_FILE).name,Path(RETURN_FILE).name}):
        raise ValueError('Invalid saved VWAP contract diagnostic identity or admission.')
    expected={
        'direction_evidence':{'forward_only','backward_only','both_ambiguous','neither_raw_match','same_pair_comparisons',
                              'forward_price_pairs','backward_price_pairs','nonpositive_forward_gross'},
        'adjustment_evidence':{'ordinary_comparisons','ordinary_agreements','ordinary_disagreements','factor_change_comparisons',
                               'factor_change_agreements','disagreements_above_0_1_percent','resets_with_quote_return_pair','resets_without_quote_return_pair'},
        'quote_range_evidence':{'comparisons','outside_declared_daily_range'}}
    for key,keys in expected.items():
        counts=record.get(key)
        if not isinstance(counts,dict) or set(counts)!=keys or any(type(n) is not int or not 0<=n<=MAX_CELLS for n in counts.values()):
            raise ValueError('Invalid bounded VWAP diagnostic counts.')
    d=record['direction_evidence']; a=record['adjustment_evidence']; r=record['quote_range_evidence']
    n=record.get('normalization_reset_count')
    if (sum(d[k] for k in ('forward_only','backward_only','both_ambiguous','neither_raw_match'))!=d['same_pair_comparisons']
            or d['same_pair_comparisons']>min(d['forward_price_pairs'],d['backward_price_pairs'])
            or d['nonpositive_forward_gross']>d['forward_price_pairs']
            or a['ordinary_agreements']+a['ordinary_disagreements']!=a['ordinary_comparisons']
            or not 0<=a['factor_change_agreements']<=a['factor_change_comparisons']<=a['ordinary_comparisons']
            or a['disagreements_above_0_1_percent']>a['ordinary_disagreements']
            or r['outside_declared_daily_range']>r['comparisons']
            or type(n) is not int or not 0<=n<=MAX_CELLS
            or a['resets_with_quote_return_pair']+a['resets_without_quote_return_pair']!=n):
        raise ValueError('Inconsistent VWAP diagnostic count relationships.')
