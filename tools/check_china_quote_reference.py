"""Read bounded existing local reference Parquet files; no downloads or writes.

Optional diagnostic requires an already installed fastparquet reader. It is not
a runtime dependency of the native VWAP research engine. Prints compact JSON.
"""
import argparse
from decimal import Decimal,ROUND_HALF_UP
import json
from pathlib import Path
import sys
import zipfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from digalpha.china_data import _ordinary,_metadata,_aligned_calendar,_context,_series,file_digest
from digalpha.china_quote_contract import PRICE_FILE,RETURN_FILE,quote_range_checks


def rounded_reference_factor(previous_close,reference_factor):
    """Challenge the separate hypothesis of a one-cent rounded ex-reference price.

    This is diagnostic arithmetic, not a company-action correction or cash return.
    """
    values=np.asarray([previous_close,reference_factor],dtype=float)
    if not np.isfinite(values).all() or (values<=0).any(): raise ValueError('Positive finite reference inputs required.')
    ex_price=previous_close/reference_factor
    rounded=float(Decimal(str(ex_price)).quantize(Decimal('.01'),rounding=ROUND_HALF_UP))
    if rounded<=0: raise ValueError('Rounded reference price is nonpositive.')
    return {'previous_close':float(previous_close),'reference_ex_price':float(ex_price),
            'rounded_ex_price':rounded,'factor_after_cent_rounding':float(previous_close/rounded)}


def check_reference(qlib_zip,context_root,reference_root):
    root=Path(reference_root); source=_ordinary(qlib_zip,512*1024**2)
    refs=[_ordinary(root/name,16*1024**2) for name in
          ('prices/ricequant_daily_none.parquet','corporate_actions/ex_factor.parquet','corporate_actions/split.parquet')]
    files=[source,*refs,*[_ordinary(Path(context_root)/f,512*1024**2) for f in (PRICE_FILE,RETURN_FILE)]]
    stamps=[(p.stat().st_size,p.stat().st_mtime_ns) for p in files]
    try:
        import fastparquet
        # Check metadata before allocating reference tables.
        for path in refs:
            metadata=fastparquet.ParquetFile(path)
            if metadata.count()>500000: raise ValueError('Reference exceeds 500000 rows.')
        raw=pd.read_parquet(refs[0],engine='fastparquet',columns=['order_book_id','date','close','low','high'])
        actions=pd.read_parquet(refs[1],engine='fastparquet',columns=['order_book_id','ex_date','ex_factor'])
        splits=pd.read_parquet(refs[2],engine='fastparquet',columns=['order_book_id','ex_dividend_date','split_coefficient_to','split_coefficient_from'])
    except ImportError as exc: raise ValueError('This optional diagnostic requires an existing fastparquet installation; no automatic installation.') from exc
    raw['date']=pd.to_datetime(raw.date,errors='raise'); actions['ex_date']=pd.to_datetime(actions.ex_date,errors='raise')
    splits['ex_dividend_date']=pd.to_datetime(splits.ex_dividend_date,errors='raise')
    ids=sorted(raw.order_book_id.unique())
    if not 1<=len(ids)<=100 or any(not isinstance(s,str) or len(s)!=11 or not s[:6].isdigit() or s[6:] not in {'.XSHG','.XSHE'} for s in ids):
        raise ValueError('Expected at most 100 valid local reference securities.')
    if raw.duplicated(['order_book_id','date']).any() or actions.duplicated(['order_book_id','ex_date']).any():
        raise ValueError('Duplicate reference dates.')
    symbols=[('SH' if s.endswith('XSHG') else 'SZ')+s[:6] for s in ids]
    examples={k:[] for k in ('split_units','factor_disagreement','range_disagreement','reset_continuity')}
    counts={'range_pairs':0,'range_conflicts':0,'action_pairs':0,'factor_difference_gt_1e_5':0,
            'factor_difference_gt_1e_4':0,'factor_difference_gt_1e_3':0,'split_pairs':0,'split_unit_agreements_1e_3':0,
            'qlib_action_difference_gt_1e_3':0,'reset_pairs':0,'reset_raw_close_agreements_1e_3':0,
            'selected_action_events':0,'selected_split_events':0,'factor_disagreements_explained_by_cent_rounding_1e_6':0}
    def example(key,row):
        if len(examples[key])<8: examples[key].append(row)
    with zipfile.ZipFile(source) as archive:
        original,_=_metadata(archive,'csi500'); dates,alignment=_aligned_calendar(original,context_root)
        dates=dates[(dates>='2015-01-01')&(dates<='2022-04-01')]; labels=dates.strftime('%Y-%m-%d').tolist()
        p,pr=_context(files[-2],labels,symbols); r,rr=_context(files[-1],labels,symbols)
        pos=original.get_indexer(dates); present=pos>=0
        for j,(symbol,sid) in enumerate(zip(symbols,ids)):
            reference=raw[raw.order_book_id==sid].set_index('date').reindex(dates)
            q={}
            for field in ('close','factor'):
                values=np.full(len(dates),np.nan)
                values[present]=_series(archive,symbol,field,len(original))[0][pos[present]]; q[field]=values
            base=q['close']/q['factor']; units=reference.close.to_numpy()/base
            ranges,_,_,outside=quote_range_checks(p[:,j],reference.high,reference.low,np.ones(len(dates)))
            counts['range_pairs']+=ranges['comparisons']; counts['range_conflicts']+=ranges['outside_declared_daily_range']
            for k in np.flatnonzero(outside): example('range_disagreement',{'symbol':symbol,'date':labels[k],
                'vwap':float(p[k,j]),'reference_low':float(reference.low.iloc[k]),'reference_high':float(reference.high.iloc[k])})
            for _,event in actions[(actions.order_book_id==sid)&actions.ex_date.isin(dates)].iterrows():
                counts['selected_action_events']+=1
                k=dates.get_loc(event.ex_date)
                if not k or not np.isfinite([p[k,j],p[k-1,j],r[k-1,j]]).all() or min(p[k,j],p[k-1,j])<=0: continue
                g=(1+r[k-1,j])/(p[k,j]/p[k-1,j]); ratio=float(event.ex_factor)
                if not np.isfinite(ratio) or ratio<=0: raise ValueError('Invalid reference action factor.')
                delta=g/ratio-1; counts['action_pairs']+=1
                for cutoff,key in [(1e-5,'factor_difference_gt_1e_5'),(1e-4,'factor_difference_gt_1e_4'),(1e-3,'factor_difference_gt_1e_3')]:
                    counts[key]+=int(abs(delta)>cutoff)
                qg=q['factor'][k]/q['factor'][k-1]
                counts['qlib_action_difference_gt_1e_3']+=int(np.isfinite(qg) and abs(qg/ratio-1)>1e-3)
                if abs(delta)>1e-4:
                    rounding=None
                    previous=reference.close.iloc[k-1]
                    if np.isfinite(previous) and previous>0:
                        rounding=rounded_reference_factor(previous,ratio)
                        rounding['relative_difference_after_rounding']=float(g/rounding['factor_after_cent_rounding']-1)
                        counts['factor_disagreements_explained_by_cent_rounding_1e_6']+=int(abs(rounding['relative_difference_after_rounding'])<=1e-6)
                    example('factor_disagreement',{'symbol':symbol,'date':labels[k],
                        'native_factor':float(g),'reference_factor':ratio,'relative_difference':float(delta),'rounding_hypothesis':rounding})
            for _,event in splits[(splits.order_book_id==sid)&splits.ex_dividend_date.isin(dates)].iterrows():
                counts['selected_split_events']+=1
                k=dates.get_loc(event.ex_dividend_date)
                if not k or not np.isfinite(units[k-1:k+1]).all() or (units[k-1:k+1]<=0).any(): continue
                split=float(event.split_coefficient_to/event.split_coefficient_from); implied=units[k-1]/units[k]
                if not np.isfinite(split) or split<=0: raise ValueError('Invalid split coefficient.')
                counts['split_pairs']+=1; counts['split_unit_agreements_1e_3']+=int(abs(implied/split-1)<=1e-3)
                example('split_units',{'symbol':symbol,'date':labels[k],'reference_split':split,'unit_before':float(units[k-1]),
                                       'unit_after':float(units[k]),'implied_unit_step':float(implied)})
            if '2020-09-28' in labels:
                k=labels.index('2020-09-28')
                if k and np.isfinite(units[k-1:k+1]).all():
                    counts['reset_pairs']+=1
                    counts['reset_raw_close_agreements_1e_3']+=int(np.all(np.abs(units[k-1:k+1]-1)<=1e-3))
                    example('reset_continuity',{'symbol':symbol,'date':labels[k],'unit_before':float(units[k-1]),'unit_after':float(units[k]),
                        'qlib_normalized_close_gross':float(q['close'][k]/q['close'][k-1]),
                        'reference_raw_close_gross':float(reference.close.iloc[k]/reference.close.iloc[k-1])})
    identities=[{'file':p.name,'bytes':p.stat().st_size,'sha256':file_digest(p)} for p in files[:4]]
    if any((p.stat().st_size,p.stat().st_mtime_ns)!=stamp for p,stamp in zip(files,stamps)):
        raise ValueError('Reference inputs changed during the joint audit.')
    return {'kind':'china_local_reference_reconciliation','reference_symbols':symbols,'scope':{'first':labels[0],'last':labels[-1]},
            'sources':identities+[pr,rr],'counts':counts,'examples':examples,'raw_data_copied_bytes':0,'llm_calls':0,
            'network_calls':0,'price_repair_applied':False,'all_symbols_certified':False,
            'limitations':['The 20-name supplied snapshot is limited reference evidence, not full-universe vendor certification.',
                          'Different local source labels do not establish independent upstream provenance.',
                          'A split-unit match explains a pricing difference; it does not authorize applying one multiplier everywhere.',
                          'Remaining small factor differences and quote conflicts are reported, not rounded away.']}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('qlib-zip','context-root','reference-root'): parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    from digalpha.network import network_policy
    with network_policy(False): result=check_reference(args.qlib_zip,args.context_root,args.reference_root)
    print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
