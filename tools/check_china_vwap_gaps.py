"""Explain native-return coverage blockers without filling, clipping or copying data."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import zipfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from digalpha.china_vwap import load_native_inputs
from digalpha.china_data import CONTEXT,_ordinary,_metadata,_aligned_calendar,_context
from digalpha.china_quote_contract import PRICE_FILE,RETURN_FILE


def summarize_gaps(inputs,labels,prices,returns):
    expected=(len(labels),len(inputs.symbols))
    if prices.shape!=expected or returns.shape!=expected or len(set(labels))!=len(labels) or labels!=sorted(labels):
        raise ValueError('Gap inputs need aligned chronological quote and return axes.')
    lookup={d:i for i,d in enumerate(labels)}; counts=Counter(); stock=Counter(); examples=[]; periods=[]
    for i,dates in enumerate(inputs.dates):
        common=inputs.eligible[i]&np.isfinite(inputs.features[i]).all(axis=1)
        common &= np.isfinite(inputs.contexts['size'][i])&(inputs.contexts['size'][i]>0)
        common &= np.isfinite(inputs.contexts['industry'][i])&(inputs.contexts['industry'][i]>0)&(inputs.contexts['restricted'][i]==0)
        a,b=lookup[dates['entry']],lookup[dates['exit']]
        if not 1<=b-a<=40: raise ValueError('Invalid native holding interval.')
        incomplete=common&~np.isfinite(inputs.forward[i]); periods.append({'signal':dates['signal'],'common_names':int(common.sum()),'incomplete_names':int(incomplete.sum())})
        for j in np.flatnonzero(incomplete):
            entry=not(np.isfinite(prices[a,j]) and prices[a,j]>0); exit_bad=not(np.isfinite(prices[b,j]) and prices[b,j]>0)
            missing=np.flatnonzero(~np.isfinite(returns[a:b,j])|(returns[a:b,j]<=-1))+a
            counts['incomplete_security_months']+=1;counts['missing_entry_quote']+=int(entry);counts['missing_exit_quote']+=int(exit_bad)
            counts['missing_daily_return']+=int(len(missing)>0);counts['both_endpoints_present_but_daily_path_missing']+=int(not entry and not exit_bad and len(missing)>0)
            if not entry and not exit_bad and not len(missing): raise ValueError('Unexplained outcome gap.')
            stock[inputs.symbols[j]]+=1
            positive=lambda k:np.isfinite(prices[k,j]) and prices[k,j]>0
            for k in missing:
                counts['missing_daily_cells']+=1
                counts['missing_return_with_two_quotes']+=int(positive(k) and positive(k+1))
            if len(examples)<10:
                examples.append({'symbol':inputs.symbols[j],'signal':dates['signal'],'entry':dates['entry'],'exit':dates['exit'],
                    'missing_entry_quote':entry,'missing_exit_quote':exit_bad,'missing_return_days':len(missing),
                    'first_missing_return_start':labels[missing[0]] if len(missing) else None,
                    'first_missing_return_end':labels[missing[0]+1] if len(missing) else None})
    return {'counts':dict(counts),'periods':periods,'top_blocking_symbols':[{'symbol':s,'months':n} for s,n in stock.most_common(12)],'examples':examples,
            'reason_status':'Missing observations, not certified suspension/delisting causes. Combined restriction flags cannot establish ownership cash flows.',
            'automatic_fill_allowed':False}


def check_gaps(source,context,universe='csi500'):
    files=[_ordinary(source,512*1024**2),*[_ordinary(Path(context)/f,512*1024**2) for f in (PRICE_FILE,RETURN_FILE,*CONTEXT.values())]]
    stamps=[(p.stat().st_size,p.stat().st_mtime_ns) for p in files]
    inputs=load_native_inputs(source,context,universe)
    with zipfile.ZipFile(source) as archive:
        dates,_=_metadata(archive,universe);dates,_=_aligned_calendar(dates,context)
    labels=dates[(dates>=inputs.dates[0]['entry'])&(dates<=inputs.dates[-1]['exit'])].strftime('%Y-%m-%d').tolist()
    p,pr=_context(Path(context)/PRICE_FILE,labels,inputs.symbols);r,rr=_context(Path(context)/RETURN_FILE,labels,inputs.symbols)
    if any(a['sha256']!=b['sha256'] for a,b in zip((pr,rr),inputs.identity['context_references'])): raise ValueError('Quote inputs changed after native validation.')
    if any((path.stat().st_size,path.stat().st_mtime_ns)!=stamp for path,stamp in zip(files,stamps)):
        raise ValueError('Sources changed during joint native gap diagnosis.')
    return {'kind':'china_native_vwap_gap_diagnostic','universe':universe,'data_identity':inputs.identity,
            **summarize_gaps(inputs,labels,p,r),'raw_data_copied_bytes':0,'llm_calls':0,'network_calls':0}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--qlib-zip',type=Path,required=True);parser.add_argument('--context-root',type=Path,required=True)
    parser.add_argument('--universe',choices=['csi300','csi500'],default='csi500');args=parser.parse_args()
    from digalpha.network import network_policy
    with network_policy(False):result=check_gaps(args.qlib_zip,args.context_root,args.universe)
    print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
