"""Independent chronological position and GLIM probability verification."""
import collections
import hashlib
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
A=ROOT/'_glim_natural_relation_coverage_20260929'
B1=ROOT/'_glim_relation_family_b_20260929'
B2=ROOT/'_glim_causal_relation_router_b2_20260929'
B3=ROOT/'_glim_relation_history_screen_b3_20260929'


def read(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def independent_positions():
    occ=read(A/'EVAL_OCCURRENCES.json')
    groups=collections.defaultdict(list)
    for x in occ:groups[(x['document_id'],x['paragraph_id'])].append(x)
    values={}
    for row in (ROOT/'_glim_context_routes_20260919'/'TEST.jsonl').read_text(encoding='utf8').splitlines():
        r=json.loads(row);d,p=r['document_id'],r['paragraph_id']
        prior=None;count=0
        for o in sorted(groups.pop((d,p),[]),key=lambda z:z['start']):
            if prior is not None and any(ch in '.?!' for ch in r['text'][prior:o['start']]):count=0
            assert r['text'][o['start']:o['end']]==o['word']
            k=(d,p,o['start'],o['end'])
            values[k]='0' if count==0 else '1-2' if count<3 else '3+'
            count+=1;prior=o['end']
    assert not groups and len(values)==len(occ)
    return values


def main():
    lock=read(HERE/'MODEL_LOCK.json')
    for rel,digest in lock['files'].items():assert sha(ROOT/rel)==digest,rel
    model=read(HERE/'FIT_POSITION_MODEL.json')
    result=read(HERE/'RESULT.json')
    rows=read(HERE/'EVAL_POSITION_EVENTS.json')
    b1=read(B1/'FIT_MODEL.json')
    router=read(B2/'ROUTER_MODEL.json')
    fit=read(B3/'FIT_CONTEXT_EVENTS.json')
    counts={p:collections.Counter() for p in ('0','1-2','3+')}
    global_counts=collections.Counter()
    for e in fit:
        if e['route']=='REL':
            counts[e['history']['position']][e['target_family']]+=1
            global_counts[e['target_family']]+=1
    assert {p:dict(c) for p,c in counts.items()}==model['position_counts']
    assert dict(global_counts)==model['global_counts']
    pmap=independent_positions()
    assert len(rows)==result['input_events']==849
    assert len({(r['document_id'],r['paragraph_id'],r['start'],r['end'],r['root']) for r in rows})==len(rows)
    fam_by_suffix={s:'|'.join(p['suffixes']) for p in b1['pairs'] for s in p['suffixes']}
    def smoothed(table,key,prior,labels):
        x=table.get(key,{})
        den=sum(x.get(l,0) for l in labels)+8
        return {l:(x.get(l,0)+8*prior[l])/den for l in labels}
    routes=router['routes']
    rt_total=sum(router['route_global'].values())+len(routes)
    rt_prior={x:(router['route_global'].get(x,0)+1)/rt_total for x in routes}
    f_total=sum(global_counts.values())+len(model['families'])
    f_prior={x:(global_counts.get(x,0)+1)/f_total for x in model['families']}
    original_events=read(B2/'EVAL_EVENTS.json')
    eventmap={(e['document_id'],e['paragraph_id'],e['start'],e['end'],e['root']):e for e in original_events}
    maxerr=0.0
    for row in rows:
        key=(row['document_id'],row['paragraph_id'],row['start'],row['end'])
        assert row['position']==pmap[key]
        original=eventmap[key+(row['root'],)]
        assert original['label']==row['label'] and original['strict_new_raw_root']==row['strict_new_raw_root']
        route=smoothed(router['route_table'],original['features']['gate'],rt_prior,routes)
        family=smoothed(model['position_counts'],row['position'],f_prior,model['families'])
        label=row['label']
        if label in ('STOP','OTHER'):
            p=route[label]
        else:
            suffix=label[2:];fam=fam_by_suffix[suffix]
            j=int((ord(row['root'][-1])-0xAC00)%28!=0)
            a,b=b1['models'][fam]['tables']['glim58_jong'][str(j)]
            p0=(a+1)/(a+b+2)
            variant=p0 if suffix==b1['models'][fam]['suffixes'][0] else 1-p0
            p=route['REL']*family[fam]*variant
        actual=row['new_score']['POSITION_GLIM']['p_true']
        maxerr=max(maxerr,abs(p-actual))
        assert math.isclose(p,actual,abs_tol=1e-12)
        for item in row['new_score'].values():
            assert math.isclose(item['bits'],-math.log2(item['p_true']),abs_tol=1e-12)
            assert math.isclose(item['normalization'],1,abs_tol=1e-12)
        assert row['new_score']['POSITION_GLIM']['bits']==row['new_score']['POSITION_JAMO']['bits']==row['new_score']['POSITION_UNICODE']['bits']
    strict=[r for r in rows if r['strict_new_raw_root']]
    assert (len(strict),len({r['root'] for r in strict}),len({r['document_id'] for r in strict}))==(293,148,17)
    for name,metric in result['new_scores'].items():
        assert math.isclose(sum(r['new_score'][name]['bits'] for r in strict),metric['bits_total'],abs_tol=1e-10)
    out={'status':'PASS','locked_files':len(lock['files']),
         'eval_events_rebuilt':len(rows),'strict_events_verified':len(strict),
         'max_probability_error':maxerr,'past_only_position_verified':True}
    (HERE/'INDEPENDENT_AUDIT.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,sort_keys=True),encoding='utf8')
    print(json.dumps(out,ensure_ascii=False))


if __name__=='__main__':main()
