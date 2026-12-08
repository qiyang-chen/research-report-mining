"""Read existing Qlib ZIP and selected monthly CSV columns without extraction/caches."""
from dataclasses import dataclass
import csv
import hashlib
from pathlib import Path
import re
import zipfile

import numpy as np
import pandas as pd

SYMBOL=re.compile(r'(?:SH|SZ)\d{6}')
FIELDS=('open','high','low','close','volume')
CONTEXT={'size':'vars/DailyDerived/S_DQ_MV.csv','industry':'vars/Base/SW_IND_CODE.csv',
         'restricted':'vars/Base/S_RESTRICT.csv'}


def _ordinary(path,limit):
    path=Path(path)
    if path.is_symlink() or not path.is_file() or not 0<path.stat().st_size<=limit:
        raise ValueError('Expected an existing ordinary bounded local data file: '+path.name)
    return path


def file_digest(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024**2),b''): digest.update(block)
    return digest.hexdigest()


def _read_member(archive,name,limit):
    info=archive.getinfo(name)
    if info.is_dir() or info.file_size>limit or info.flag_bits&1:
        raise ValueError('Unsupported or oversized source ZIP member.')
    with archive.open(info) as stream: payload=stream.read(limit+1)
    if len(payload)>limit: raise ValueError('ZIP member exceeds its declared read bound.')
    return payload


def _metadata(archive,universe):
    if universe not in {'csi300','csi500'}: raise ValueError('Use csi300 or csi500 historical membership.')
    names=archive.namelist()
    if len(names)>60000 or len(set(names))!=len(names): raise ValueError('Oversized or duplicate ZIP member directory.')
    if not {'calendars/day.txt','instruments/'+universe+'.txt'}<=set(names):
        raise ValueError('Qlib archive lacks its required calendar or membership metadata.')
    text=_read_member(archive,'calendars/day.txt',256*1024).decode('utf-8')
    calendar=pd.DatetimeIndex(pd.to_datetime(text.splitlines(),format='%Y-%m-%d',errors='raise'))
    if not 40<=len(calendar)<=10000 or calendar.has_duplicates or not calendar.is_monotonic_increasing:
        raise ValueError('Invalid chronological Qlib trading calendar.')
    rows=_read_member(archive,'instruments/'+universe+'.txt',512*1024).decode().splitlines()
    if not 1<=len(rows)<=5000: raise ValueError('Membership interval count exceeds bound.')
    intervals={}
    for row in rows:
        parts=row.split()
        if len(parts)!=3 or not SYMBOL.fullmatch(parts[0]): raise ValueError('Invalid membership interval schema.')
        name,first,last=parts; a=pd.Timestamp(first); b=pd.Timestamp(last)
        if a>b: raise ValueError('Reversed membership interval.')
        intervals.setdefault(name,[]).append((a,b))
    if len(intervals)>2000: raise ValueError('At most 2000 distinct historical constituents per study.')
    for periods in intervals.values():
        periods.sort()
        if any(periods[i][0]<=periods[i-1][1] for i in range(1,len(periods))):
            raise ValueError('Overlapping membership intervals for one security.')
    return calendar,intervals


def inspect_china_sources(qlib_zip,context_root,universe='csi500'):
    path=_ordinary(qlib_zip,512*1024**2)
    with zipfile.ZipFile(path) as archive: calendar,intervals=_metadata(archive,universe)
    _,calendar_audit=_aligned_calendar(calendar,context_root)
    contexts={}
    for key,relative in CONTEXT.items():
        p=_ordinary(Path(context_root)/relative,512*1024**2)
        with p.open(encoding='utf-8-sig',newline='') as stream: header=next(csv.reader(stream))
        if not 2<=len(header)<=10001 or len(set(header))!=len(header): raise ValueError('Invalid wide CSV columns.')
        contexts[key]={'file':relative,'bytes':p.stat().st_size,'dates':len(header)-1,'first':header[1],'last':header[-1]}
    last=max(b for periods in intervals.values() for _,b in periods)
    return {'kind':'china_source_audit','universe':universe,'price_calendar_first':str(calendar[0].date()),
            'price_calendar_last':str(calendar[-1].date()),'membership_last':str(last.date()),
            'historical_symbols':len(intervals),'membership_intervals':sum(map(len,intervals.values())),
            'context_files':contexts,'calendar_alignment':calendar_audit,'raw_data_copied_bytes':0,'network_calls':0,'llm_calls':0,
            'limitations':['Archive labels are not certification of point-in-time constituent or adjustment vintages.',
                          'Never extend membership beyond its recorded end to match a longer price calendar.',
                          'Financial files are not used in this price-factor experiment.']}


def _aligned_calendar(calendar,context_root):
    reference=None
    for relative in CONTEXT.values():
        path=_ordinary(Path(context_root)/relative,512*1024**2)
        with path.open(encoding='utf-8-sig',newline='') as stream: header=next(csv.reader(stream))
        if not 2<=len(header)<=10001 or len(set(header))!=len(header): raise ValueError('Invalid context calendar columns.')
        dates=pd.DatetimeIndex(pd.to_datetime(header[1:],format='%Y-%m-%d',errors='raise'))
        if dates.hasnans or dates.has_duplicates or not dates.is_monotonic_increasing: raise ValueError('Invalid chronological context calendar.')
        if reference is None: reference=dates
        elif not reference.equals(dates): raise ValueError('Context CSV calendars disagree.')
    overlap=calendar[(calendar>=reference[0])&(calendar<=reference[-1])]
    if len(overlap.difference(reference)): raise ValueError('Qlib sessions conflict with the shared context calendar.')
    reference=reference[(reference>=calendar[0])&(reference<=calendar[-1])]
    missing=reference.difference(calendar)
    aligned=calendar.union(reference).sort_values()
    if len(aligned)>10000: raise ValueError('Aligned calendar exceeds 10000 sessions.')
    audit={'basis':'Union of Qlib and three matching context calendars within source coverage; no price filling.',
           'qlib_sessions':len(calendar),'aligned_sessions':len(aligned),
           'context_dates_absent_from_qlib':[str(d.date()) for d in missing],
           'independently_certified_exchange_calendar':False}
    return aligned,audit


def monthly_schedule(calendar,intervals):
    last=max(b for periods in intervals.values() for _,b in periods)
    ends=np.flatnonzero(calendar.to_period('M')[:-1]!=calendar.to_period('M')[1:])
    rows=[]
    for signal,next_end in zip(ends[:-1],ends[1:]):
        if signal<20 or calendar[signal]<pd.Timestamp('2010-01-01') or calendar[signal]>last: continue
        entry=signal+1; exit_day=next_end+1
        if exit_day>=len(calendar): continue
        rows.append((int(signal),int(entry),int(exit_day)))
    if not 6<=len(rows)<=240: raise ValueError('Study requires 6..240 complete monthly intervals.')
    return rows


def fractional_tail(values,fraction,*,high=False):
    """Allocate a fractional order-statistic tail equally across boundary ties."""
    values=np.asarray(values,dtype=float)
    if values.ndim!=1 or not len(values) or not np.isfinite(values).all() or not 0<fraction<=1:
        raise ValueError('Tail weights require finite one-dimensional values and a valid fraction.')
    ordered=-values if high else values
    target=len(values)*fraction
    cutoff=np.partition(ordered,int(np.ceil(target))-1)[int(np.ceil(target))-1]
    weights=(ordered<cutoff).astype(float); tied=ordered==cutoff
    weights[tied]=(target-weights.sum())/tied.sum()
    return weights/target


def window_features(high,low,close,volume):
    arrays=[np.asarray(a,dtype=float) for a in (high,low,close,volume)]
    if any(a.shape!=(21,) for a in arrays): raise ValueError('Feature window requires 21 daily observations.')
    high,low,close,volume=arrays
    valid=np.isfinite(high[1:])&np.isfinite(low[1:])&np.isfinite(close[1:])&np.isfinite(volume[1:])
    valid &= (low[1:]>0)&(high[1:]>low[1:])&(close[1:]>=low[1:]*(1-2e-6))&(close[1:]<=high[1:]*(1+2e-6))&(volume[1:]>0)
    count=int(valid.sum())
    # Strict complete-window adaptation avoids an ambiguous effective-day denominator.
    if count!=20 or not np.isfinite(close).all() or (close<=0).any():
        return np.full(4,np.nan),count
    amp=high[1:]/low[1:]-1
    upper=fractional_tail(close[1:],.25,high=True)@amp
    lower=fractional_tail(close[1:],.25)@amp
    daily=close[1:]/close[:-1]-1
    return np.array([amp.mean(),upper-lower,np.std(daily,ddof=1),close[-1]/close[0]-1]),count


def _series(archive,symbol,field,calendar_length):
    payload=_read_member(archive,'features/'+symbol.lower()+'/'+field+'.day.bin',4*(10000+1))
    if len(payload)<8 or len(payload)%4: raise ValueError('Malformed Qlib float32 feature file.')
    raw=np.frombuffer(payload,dtype='<f4'); start=float(raw[0])
    if not np.isfinite(start) or start!=int(start) or not 0<=start<calendar_length or int(start)+len(raw)-1>calendar_length:
        raise ValueError('Feature offset/range disagrees with its calendar.')
    result=np.full(calendar_length,np.nan); result[int(start):int(start)+len(raw)-1]=raw[1:]
    if np.isinf(result).any(): raise ValueError('Infinite source price or volume.')
    return result,len(payload)


def _context(path,dates,symbols):
    """Parse only needed columns and bounded row chunks; all source rows are scanned."""
    path=_ordinary(path,512*1024**2); before=path.stat()
    with path.open(encoding='utf-8-sig',newline='') as stream: header=next(csv.reader(stream))
    if len(header)>10001 or len(set(header))!=len(header) or not set(dates)<=set(header):
        raise ValueError('Wide context CSV lacks required dates or has duplicate columns.')
    first=header[0] or 'Unnamed: 0'; output=np.full((len(dates),len(symbols)),np.nan)
    lookup={s[2:]+('.SH' if s[:2]=='SH' else '.SZ'):i for i,s in enumerate(symbols)}
    seen=set(); total=0
    with pd.read_csv(path,usecols=[first,*dates],dtype={first:str},chunksize=256) as reader:
        for chunk in reader:
            total+=len(chunk)
            if total>10000: raise ValueError('Wide context exceeds 10000 securities.')
            for code in chunk[first]:
                if code in seen: raise ValueError('Duplicate security row in wide context.')
                seen.add(code)
            keep=chunk[first].isin(lookup)
            selected=chunk.loc[keep]
            values=selected[dates].to_numpy(dtype=float)
            if np.isinf(values).any(): raise ValueError('Infinite context value.')
            indices=[lookup[code] for code in selected[first]]
            output[:,indices]=values.T
    digest=file_digest(path); after=path.stat()
    if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns): raise ValueError('Source changed while reading.')
    missing=[symbols[index] for code,index in lookup.items() if code not in seen]
    return output,{'file':path.name,'bytes':before.st_size,'sha256':digest,'columns_loaded':len(dates)+1,'rows_scanned':total,
                   'matched_symbols':len(symbols)-len(missing),'missing_symbol_rows':missing}


@dataclass
class ChinaInputs:
    dates: list
    symbols: list
    features: np.ndarray
    eligible: np.ndarray
    forward: np.ndarray
    entry_bad: np.ndarray
    exit_bad: np.ndarray
    contexts: dict
    identity: dict
    audit: dict
    execution: dict | None = None


def load_china_inputs(qlib_zip,context_root,universe='csi500',*,include_execution=False,diagnostic_only=False):
    path=_ordinary(qlib_zip,512*1024**2); before=path.stat()
    from .china_price_integrity import audit_china_prices,require_price_integrity
    price_integrity=audit_china_prices(path,context_root,universe)
    if not diagnostic_only: require_price_integrity(price_integrity)
    with zipfile.ZipFile(path) as archive:
        source_calendar,intervals=_metadata(archive,universe)
        calendar,calendar_audit=_aligned_calendar(source_calendar,context_root); schedule=monthly_schedule(calendar,intervals)
        positions=calendar.get_indexer(source_calendar)
        symbols=sorted(intervals); shape=(len(schedule),len(symbols))
        event_indices=np.array([a for _,a,_ in schedule]+[schedule[-1][2]])
        execution=None
        if include_execution:
            event_shape=(len(event_indices),len(symbols))
            execution={'dates':[str(calendar[k].date()) for k in event_indices],
                       'open':np.full(event_shape,np.nan),'last_close':np.full(event_shape,np.nan),
                       'last_close_age':np.full(event_shape,-1,dtype=np.int32),
                       'gap_code':np.full(event_shape,1,dtype=np.int8)}
        features=np.full((*shape,4),np.nan); eligible=np.zeros(shape,dtype=bool)
        forward=np.full(shape,np.nan); entry_bad=np.ones(shape,dtype=bool); exit_bad=entry_bad.copy()
        entry_priced=np.zeros(shape,dtype=bool); exit_priced=entry_priced.copy()
        bytes_read=0; missing_features=[]; valid_count=np.zeros(shape,dtype=np.int8)
        for j,symbol in enumerate(symbols):
            eligible[:,j]=[any(a<=calendar[s]<=b for a,b in intervals[symbol]) for s,_,_ in schedule]
            try:
                data={}
                for field in FIELDS:
                    source_values,size=_series(archive,symbol,field,len(source_calendar)); bytes_read+=size
                    data[field]=np.full(len(calendar),np.nan); data[field][positions]=source_values
                    if bytes_read+price_integrity['feature_bytes_read']>256*1024**2:
                        raise ValueError('Source feature and integrity scans exceed 256 MiB uncompressed.')
            except KeyError:
                missing_features.append(symbol); continue
            if execution is not None:
                opening=data['open']; finite=np.flatnonzero(np.isfinite(opening)&(opening>0))
                previous=np.maximum.accumulate(np.where(np.isfinite(data['close'])&(data['close']>0),np.arange(len(calendar)),-1))
                for k,event in enumerate(event_indices):
                    execution['open'][k,j]=opening[event]
                    last=int(previous[event-1]) if event else -1
                    if last>=0:
                        execution['last_close'][k,j]=data['close'][last]; execution['last_close_age'][k,j]=event-last
                    if np.isfinite(opening[event]) and opening[event]>0: code=0
                    elif calendar[event] not in source_calendar: code=2
                    elif not len(finite): code=3
                    elif event<finite[0]: code=4
                    elif event>finite[-1]: code=5
                    else: code=6
                    execution['gap_code'][k,j]=code
            for i,(signal,entry,exit_day) in enumerate(schedule):
                if not eligible[i,j]: continue
                features[i,j],valid_count[i,j]=window_features(*(data[f][signal-20:signal+1] for f in ('high','low','close','volume')))
                a,b=data['open'][entry],data['open'][exit_day]
                entry_priced[i,j]=np.isfinite(a) and a>0; exit_priced[i,j]=np.isfinite(b) and b>0
                if np.isfinite(a) and np.isfinite(b) and a>0 and b>0: forward[i,j]=b/a-1
                for index,target in ((entry,entry_bad),(exit_day,exit_bad)):
                    target[i,j]=not (np.isfinite(data['open'][index]) and data['open'][index]>0 and
                                    data['volume'][index]>0 and data['high'][index]>data['low'][index])
    dates=[str(calendar[s].date()) for s,_,_ in schedule]
    execution_dates=sorted(set(dates)|{str(calendar[k].date()) for _,a,b in schedule for k in (a,b)})
    contexts={}; references=[]
    for key,relative in CONTEXT.items():
        requested=execution_dates if key=='restricted' else dates
        values,ref=_context(Path(context_root)/relative,requested,symbols); references.append(ref)
        if key=='restricted':
            finite=values[np.isfinite(values)]
            if not np.equal(finite,np.floor(finite)).all() or (finite<0).any(): raise ValueError('Restriction flags must be nonnegative integers.')
            lookup={d:i for i,d in enumerate(requested)}
            contexts[key]=values[[lookup[d] for d in dates]]
            if execution is not None: execution['restriction']=values[[lookup[d] for d in execution['dates']]]
            for i,(_,a,b) in enumerate(schedule):
                entry_bad[i]|=values[lookup[str(calendar[a].date())]]!=0
                exit_bad[i]|=values[lookup[str(calendar[b].date())]]!=0
        else: contexts[key]=values
    if execution is not None:
        # Independent quote presence only: this is 09:30--10:00 VWAP, not an opening price.
        alternative=Path(context_root)/'vars/Base/S_DQ_VWAP_0930_1000.csv'
        execution['alternative_quote_present']=None
        if alternative.exists():
            values,reference=_context(alternative,execution['dates'],symbols); references.append(reference)
            execution['alternative_quote_present']=np.isfinite(values)&(values>0)
        execution['confirmed_suspension']=np.zeros(execution['open'].shape,dtype=bool)
        execution['status_evidence']='No security-wide, independently timed suspension/delisting status source supplied; restriction is a combined flag.'
    contexts['industry']=np.floor(contexts['industry']/10000)
    digest=file_digest(path); after=path.stat()
    if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns): raise ValueError('Source archive changed while reading.')
    if digest!=price_integrity['archive']['sha256']: raise ValueError('Archive changed since price integrity validation.')
    membership_end=max(b for periods in intervals.values() for _,b in periods)
    identity={'provider':'user_supplied_qlib_zip_and_wide_csv','research_domain':'cn_equity',
              'source_scope':'cn_'+universe+'_ideal_amplitude_v1','archive':{'file':path.name,'bytes':before.st_size,'sha256':digest},
              'context_references':references,'feature_bytes_read':bytes_read,
              'total_feature_bytes_read':bytes_read+price_integrity['feature_bytes_read'],'raw_data_retained':False,'download_bytes':0}
    audit={'price_integrity':price_integrity,'calendar_first':str(calendar[0].date()),'calendar_last':str(calendar[-1].date()),
           'membership_last':str(membership_end.date()),'historical_symbols':len(symbols),'monthly_intervals':len(schedule),
           'missing_feature_symbols':missing_features,'membership_counts':eligible.sum(axis=1).tolist(),
           'complete_window_members':(eligible&(valid_count==20)).sum(axis=1).tolist(),
           'signal_first':dates[0],'signal_last':dates[-1],'raw_data_copied_bytes':0,'calendar_alignment':calendar_audit}
    common=eligible&np.isfinite(features).all(axis=2)&np.isfinite(contexts['size'])&(contexts['size']>0)
    common &= np.isfinite(contexts['industry'])&(contexts['industry']>0)&(contexts['restricted']==0)
    audit['endpoint_coverage']=[{'signal':date,'common_universe':int(common[i].sum()),
                                'missing_entry_open':int((common[i]&~entry_priced[i]).sum()),
                                'missing_exit_open':int((common[i]&~exit_priced[i]).sum()),
                                'missing_either_open':int((common[i]&~(entry_priced[i]&exit_priced[i])).sum())}
                               for i,date in enumerate(dates)]
    dated=[{'signal':dates[i],'entry':str(calendar[a].date()),'exit':str(calendar[b].date())} for i,(_,a,b) in enumerate(schedule)]
    return ChinaInputs(dated,symbols,features,eligible,forward,entry_bad,exit_bad,contexts,identity,audit,execution)
