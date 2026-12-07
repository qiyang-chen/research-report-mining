"""Bounded quote-gap evidence. Retrospective labels are never execution inputs."""
from collections import Counter
import hashlib
import json

import numpy as np

GAPS={1:'missing_feature_member',2:'calendar_date_absent',3:'no_positive_open_history',
      4:'before_first_observed_open',5:'after_last_observed_open_not_verified_delisting',
      6:'internal_quote_gap'}


def common_universe(inputs,index):
    size=inputs.contexts['size'][index]; industry=inputs.contexts['industry'][index]
    return (inputs.eligible[index]&np.isfinite(inputs.features[index]).all(axis=1)&np.isfinite(size)&(size>0)
            &np.isfinite(industry)&(industry>0)&(inputs.contexts['restricted'][index]==0))


def gap_audit(inputs,example_limit=40):
    if type(example_limit) is not int or not 0<=example_limit<=100: raise ValueError('Gap example limit must be 0..100.')
    e=inputs.execution
    if e is None: raise ValueError('Load execution observations before diagnosing quote gaps.')
    totals=Counter(); symbols=Counter(); monthly=[]; examples=[]; digest=hashlib.sha256(); observations=0
    paired=Counter(); insufficient=[]; example_counts=Counter()
    for i,date in enumerate(inputs.dates):
        common=common_universe(inputs,i); selected=np.flatnonzero(common); counts=Counter()
        if len(selected)<40: insufficient.append(date['signal'])
        for side,k in [('entry',i),('exit',i+1)]:
            for j in selected:
                code=int(e['gap_code'][k,j])
                if not code: continue
                flag=e['restriction'][k,j]
                flag_state='unknown' if not np.isfinite(flag) else 'restricted' if flag!=0 else 'unrestricted'
                other=e['alternative_quote_present']
                other_state='not_supplied' if other is None else 'present' if other[k,j] else 'absent'
                key=GAPS[code]; counts[side+':'+key]+=1; totals[key]+=1; symbols[inputs.symbols[j]]+=1
                paired[flag_state+':alternative_'+other_state]+=1; observations+=1
                evidence={'signal':date['signal'],'side':side,'date':e['dates'][k],'symbol':inputs.symbols[j],
                          'gap':key,'restriction':flag_state,'alternative_vwap':other_state,
                          'last_close_age_sessions':int(e['last_close_age'][k,j])}
                digest.update(json.dumps(evidence,sort_keys=True,separators=(',',':')).encode())
                case=(key,flag_state,other_state)
                if len(examples)<example_limit and example_counts[case]<3:
                    examples.append(evidence); example_counts[case]+=1
        monthly.append({'signal':date['signal'],'common_universe':len(selected),'missing_endpoints':dict(sorted(counts.items()))})
    return {'kind':'china_gap_audit','scope':'All signal-qualified stock/entry-or-exit observations, including insufficient cross-sections.',
            'missing_endpoint_observations':observations,'cause_counts':dict(sorted(totals.items())),
            'restriction_alternative_crosscheck':dict(sorted(paired.items())),
            'affected_symbols':len(symbols),'top_symbols':[list(item) for item in symbols.most_common(20)],
            'examples':examples,'example_limit':example_limit,'example_selection':'First three per cause/restriction/alternative-quote category, subject to total cap.',
            'examples_truncated':observations>len(examples),
            'all_observations_sha256':digest.hexdigest(),'monthly':monthly,
            'insufficient_signal_months':insufficient,'missing_feature_symbols':inputs.audit['missing_feature_symbols'],
            'confirmed_suspension_count':int(e['confirmed_suspension'].sum()),'confirmed_delisting_count':0,
            'classification_is_retrospective':True,'used_to_form_targets_or_fills':False,
            'limitations':['A combined restriction flag does not identify suspension or price-limit reasons.',
                           'A last observed quote is not proof of delisting; missing quotes are never assigned zero returns.',
                           'Alternative VWAP presence corroborates data disagreement only; its price/time/adjustment basis differs.',
                           'Counts describe endpoint observations, not unique halted stocks or confirmed root causes.']}
