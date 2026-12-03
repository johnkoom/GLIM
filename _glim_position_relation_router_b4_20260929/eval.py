"""Locked B-4 position selector on the same causal events as B-2."""
import collections
import hashlib
import json
import math
import sys
import time
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
A=ROOT/'_glim_natural_relation_coverage_20260929'
B1=ROOT/'_glim_relation_family_b_20260929'
B2=ROOT/'_glim_causal_relation_router_b2_20260929'
sys.path.insert(0,str(B2))
from common import distribution,shuffle_map,variant_probs  # noqa: E402

NAMES=['POSITION_GLIM','POSITION_NO_STRUCT','POSITION_JAMO',
       'POSITION_UNICODE','POSITION_SHUFFLE']


def read(p):return json.loads(p.read_text(encoding='utf8'))
def write(p,o):p.write_text(json.dumps(o,ensure_ascii=False,sort_keys=True,separators=(',',':')),encoding='utf8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def check_lock():
    lock=read(HERE/'MODEL_LOCK.json')
    for rel,value in lock['files'].items():
        if sha(ROOT/rel)!=value:raise RuntimeError('LOCK_MISMATCH '+rel)
    return lock


def positions():
    occ=read(A/'EVAL_OCCURRENCES.json')
    by_para=collections.defaultdict(list)
    for x in occ:by_para[(x['document_id'],x['paragraph_id'])].append(x)
    pmap={}
    lines=[json.loads(x) for x in (ROOT/'_glim_context_routes_20260919'/'TEST.jsonl').read_text(encoding='utf8').splitlines()]
    assert len({x['document_id'] for x in lines})==17
    assert sum(len(x['text']) for x in lines)<=100000
    for line in lines:
        d,pid=line['document_id'],line['paragraph_id']
        pos=0;previous_end=None
        for x in sorted(by_para.pop((d,pid),[]),key=lambda v:v['start']):
            if previous_end is not None and set(line['text'][previous_end:x['start']])&set('.?!'):
                pos=0
            assert line['text'][x['start']:x['end']]==x['word']
            key=(d,pid,x['start'],x['end'])
            assert key not in pmap
            pmap[key]='0' if pos==0 else '1-2' if pos<=2 else '3+'
            pos+=1;previous_end=x['end']
    assert not by_para and len(pmap)==len(occ)
    return pmap


def family_probs(model,pos):
    fam=model['families'];tot=sum(model['global_counts'].values())+len(fam)
    parent={f:(model['global_counts'].get(f,0)+1)/tot for f in fam}
    counts=model['position_counts'][pos]
    den=sum(counts.values())+8
    out={f:(counts.get(f,0)+8*parent[f])/den for f in fam}
    assert abs(sum(out.values())-1)<1e-12
    return out


def new_distribution(router,b1,position_model,event,pos,name,perm):
    base=distribution(router,b1,event,'NO_CONTEXT',perm)
    route_relation=1-base['STOP']-base['OTHER']
    result={'STOP':base['STOP'],'OTHER':base['OTHER']}
    fp=family_probs(position_model,pos)
    vname={'POSITION_GLIM':'TRUE','POSITION_NO_STRUCT':'NO_STRUCT',
           'POSITION_JAMO':'JAMO','POSITION_UNICODE':'UNICODE',
           'POSITION_SHUFFLE':'SHUFFLE'}[name]
    for family in position_model['families']:
        vp=variant_probs(b1,family,event['root'],vname,perm)
        for suffix,p in vp.items():result['R:'+suffix]=route_relation*fp[family]*p
    assert set(result)==set(router['labels'])
    assert all(p>0 and math.isfinite(p) for p in result.values())
    assert abs(sum(result.values())-1)<1e-12
    return result


def metrics(events,names):
    if not events:return None
    return {name:{'bits_total':sum(x['new_score'][name]['bits'] for x in events),
                  'bits_per_event':sum(x['new_score'][name]['bits'] for x in events)/len(events),
                  'correct':sum(x['new_score'][name]['top1_correct'] for x in events)}
            for name in names}


def main():
    start=time.perf_counter()
    lock=check_lock()
    posmodel=read(HERE/'FIT_POSITION_MODEL.json')
    assert lock['fit_position_model_sha256']==sha(HERE/'FIT_POSITION_MODEL.json')
    b1=read(B1/'FIT_MODEL.json')
    router=read(B2/'ROUTER_MODEL.json')
    b2events=read(B2/'EVAL_EVENTS.json')
    pmap=positions()
    perm=shuffle_map()
    out=[]
    for e in b2events:
        assert len(out)<10000
        key=(e['document_id'],e['paragraph_id'],e['start'],e['end'])
        pos=pmap[key]
        base=distribution(router,b1,e,'NO_CONTEXT',perm)
        assert math.isclose(base[e['label']],e['score']['NO_CONTEXT']['probability'],abs_tol=1e-12)
        row={'document_id':e['document_id'],'paragraph_id':e['paragraph_id'],
             'start':e['start'],'end':e['end'],'root':e['root'],'word':e['word'],
             'label':e['label'],'strict_new_raw_root':e['strict_new_raw_root'],
             'position':pos,'b2_bits':{n:e['score'][n]['bits'] for n in
                                       ('NO_CONTEXT','TRUE','FLAT_GATE','GLOBAL')},
             'new_score':{}}
        for name in NAMES:
            dist=new_distribution(router,b1,posmodel,e,pos,name,perm)
            p=dist[e['label']]
            top=max(router['labels'],key=lambda x:(dist[x],-router['labels'].index(x)))
            row['new_score'][name]={'p_true':p,'bits':-math.log2(p),
                                    'top1_correct':int(top==e['label']),
                                    'normalization':sum(dist.values())}
        assert row['new_score']['POSITION_GLIM']['bits']==row['new_score']['POSITION_JAMO']['bits']==row['new_score']['POSITION_UNICODE']['bits']
        out.append(row)
    strict=[e for e in out if e['strict_new_raw_root']]
    rel=[e for e in strict if e['label'].startswith('R:')]
    assert (len(out),len(strict),len({e['root'] for e in strict}),len({e['document_id'] for e in strict}),len(rel),len({e['document_id'] for e in rel}))==(849,293,148,17,48,13)
    baseline=read(B2/'RESULT.json')['strict_scores']
    scores=metrics(strict,NAMES)
    relscores=metrics(rel,NAMES)
    rel_docs=sorted({e['document_id'] for e in rel})
    docwins=sum(sum(e['new_score']['POSITION_GLIM']['bits'] for e in rel if e['document_id']==d)<
                sum(e['b2_bits']['NO_CONTEXT'] for e in rel if e['document_id']==d)
                for d in rel_docs)
    base_rel=sum(e['b2_bits']['NO_CONTEXT'] for e in rel)/len(rel)
    signal=(baseline['NO_CONTEXT']['bits_per_event']-scores['POSITION_GLIM']['bits_per_event']>=.03 and
            base_rel-relscores['POSITION_GLIM']['bits_per_event']>=.10 and docwins>len(rel_docs)/2)
    glim_specific=(scores['POSITION_JAMO']['bits_per_event']-scores['POSITION_GLIM']['bits_per_event']>=.03 and
                   scores['POSITION_UNICODE']['bits_per_event']-scores['POSITION_GLIM']['bits_per_event']>=.03)
    result={'status':'LIMITED_SIGNAL' if signal else 'NO_GAIN_IN_SCOPE',
            'execution_status':'COMPLETED_PENDING_AUDIT',
            'scope':'B-2 10-way aggregate completion; exposed development evaluation',
            'input_events':len(out),'strict_events':len(strict),'strict_unique_roots':148,
            'strict_documents':17,'strict_relation_events':48,'strict_relation_documents':13,
            'position_counts_strict':dict(collections.Counter(e['position'] for e in strict)),
            'new_scores':scores,'new_relation_scores':relscores,
            'b2_baseline_scores':baseline,'b2_no_context_relation_bits':base_rel,
            'relation_document_wins_vs_no_context':docwins,
            'gates':{'position_selection':signal,'glim_specific':glim_specific},
            'position_model_bytes':(HERE/'FIT_POSITION_MODEL.json').stat().st_size,
            'eval_wall_seconds':time.perf_counter()-start}
    write(HERE/'EVAL_POSITION_EVENTS.json',out)
    write(HERE/'RESULT.json',result)
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
