#!/usr/bin/env python3
"""Dev-only diagnostic matched-grid comparison, NOT the official HABS scorer.

CSV required: query_key,recorded_id,video_id,modality,feature,y_true,y_pred,split_role
Use only non-sensitive development aggregates; refuse any non-development role.
"""
import argparse, csv, math, random, sys
from collections import defaultdict
from pathlib import Path

FIELDS=('query_key','recorded_id','video_id','modality','feature','y_true','y_pred','split_role')
ALLOWED_ROLES={'dev','development','validation'}

def read_rows(path):
    out={}
    with open(path, encoding='utf-8-sig', newline='') as f:
        reader=csv.DictReader(f)
        if not set(FIELDS).issubset(set(reader.fieldnames or [])):
            raise ValueError('Missing required CSV fields')
        for r in reader:
            if r['split_role'].strip().lower() not in ALLOWED_ROLES:
                raise ValueError('Refusing non-development/validation role; never score protected or inspected holdout data for selection')
            k=tuple(r[z].strip() for z in ('query_key','modality','feature'))
            if any(not x for x in k): raise ValueError('Empty query key component')
            if k in out: raise ValueError('Duplicate query/modality/feature key')
            for col in ('y_true','y_pred'):
                r[col]=float(r[col])
                if not math.isfinite(r[col]): raise ValueError('Non-finite target or prediction')
            out[k]=r
    if not out: raise ValueError('No rows')
    return out

def paired_score(baseline,candidate):
    if set(baseline)!=set(candidate): raise ValueError('Baseline and candidate key sets differ')
    by_id=defaultdict(lambda: defaultdict(lambda: [[],[]]))
    for k,r in baseline.items():
        c=candidate[k]
        for col in ('recorded_id','video_id','split_role'):
            if r[col]!=c[col]: raise ValueError('Mismatch '+col+' at key '+str(k))
        if abs(r['y_true']-c['y_true'])>1e-10: raise ValueError('Target drift across arms')
        by_id[r['recorded_id']][r['modality']][0].append(abs(r['y_pred']-r['y_true']))
        by_id[r['recorded_id']][r['modality']][1].append(abs(c['y_pred']-c['y_true']))
    per_id=[]
    for i, modalities in sorted(by_id.items()):
        # Equal modality average inside each recorded ID. DIAGNOSTIC ONLY.
        b=sum(sum(v[0])/len(v[0]) for v in modalities.values())/len(modalities)
        c=sum(sum(v[1])/len(v[1]) for v in modalities.values())/len(modalities)
        per_id.append((b,c))
    bmean=sum(x for x,_ in per_id)/len(per_id)
    cmean=sum(x for _,x in per_id)/len(per_id)
    diffs=[b-c for b,c in per_id]
    ci=None
    if len(diffs)>=3:
        rng=random.Random(20261123); n=len(diffs)
        bs=sorted(sum(diffs[rng.randrange(n)] for _ in range(n))/n for _ in range(1000))
        ci=[round(bs[24],6), round(bs[975],6)]
    return {'scope':'development only; diagnostic score, not official HABS evaluation','num_rows':len(baseline),
            'num_ids':len(per_id),'baseline_diagnostic_mae':round(bmean,6),
            'candidate_diagnostic_mae':round(cmean,6),
            'paired_gain_positive_is_better':round(bmean-cmean,6),
            'paired_id_bootstrap_95pct_ci':ci}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--candidate',type=Path,required=True)
    a=p.parse_args()
    try:
        import json
        print(json.dumps(paired_score(read_rows(a.baseline),read_rows(a.candidate)),indent=2))
    except (OSError,ValueError) as e:
        print('ERROR:',e,file=sys.stderr); return 2
    return 0
if __name__=='__main__':sys.exit(main())
