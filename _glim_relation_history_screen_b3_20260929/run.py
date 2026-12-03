"""FIT-only chronological relation-history screen with document-heldout scoring."""
import collections
import json
import math
import random
import time
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
A=ROOT/'_glim_natural_relation_coverage_20260929'
B1=ROOT/'_glim_relation_family_b_20260929'
B2=ROOT/'_glim_causal_relation_router_b2_20260929'
SEED=20260929
TAU=8.0
FAMILY_MODELS=['GLOBAL','PREV_2BIT','POSITION','MASK','LAST','MASK_POSITION','PERMUTED_MASK']
ROUTE_MODELS=['GATE','GATE_POSITION','GATE_MASK','GATE_LAST','GATE_PERMUTED_MASK']


def read(path):return json.loads(path.read_text(encoding='utf8'))
def write(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(',',':')),encoding='utf8')


def events_with_state():
    b1=read(B1/'FIT_MODEL.json')
    suffix_to_family={s:a+'|'+b for a,b in [p['suffixes'] for p in b1['pairs']] for s in (a,b)}
    families=[a+'|'+b for a,b in [p['suffixes'] for p in b1['pairs']]]
    base_events=read(B2/'FIT_EVENTS.json')
    by_word=collections.defaultdict(list)
    for e in base_events:
        key=(e['document_id'],e['paragraph_id'],e['start'],e['end'])
        by_word[key].append(e)
    occ=read(A/'FIT_OCCURRENCES.json')
    by_para=collections.defaultdict(list)
    for x in occ:by_para[(x['document_id'],x['paragraph_id'])].append(x)
    textrows=[json.loads(x) for x in (ROOT/'_glim_relation_replication_20260912'/'TRAIN.jsonl').read_text(encoding='utf8').splitlines()]
    assert len({r['document_id'] for r in textrows})==51
    assert sum(len(r['text']) for r in textrows)<=70000
    enriched=[]
    for line in textrows:
        doc,pid=line['document_id'],line['paragraph_id']
        mask=0;last='NONE';position=0;previous_end=None
        for x in sorted(by_para.pop((doc,pid),[]),key=lambda y:y['start']):
            if previous_end is not None and any(mark in line['text'][previous_end:x['start']] for mark in '.?!'):
                mask=0;last='NONE';position=0
            assert line['text'][x['start']:x['end']]==x['word']
            key=(doc,pid,x['start'],x['end'])
            bucket='0' if position==0 else '1-2' if position<=2 else '3+'
            for e in by_word.pop(key,[]):
                item=dict(e)
                item['history']={'mask':str(mask),'last':last,'position':bucket,
                                 'mask_position':str(mask)+'|'+bucket,
                                 'prev_2bit':e['features']['family_context']}
                item['route']='REL' if e['label'].startswith('R:') else e['label']
                item['target_family']=suffix_to_family[e['label'][2:]] if item['route']=='REL' else None
                enriched.append(item)
            if len(x['word'])>=3 and x['word'][-1] in suffix_to_family:
                last=suffix_to_family[x['word'][-1]]
                mask |= 1<<families.index(last)
            position+=1
            previous_end=x['end']
    assert not by_para and not by_word
    assert len(enriched)==len(base_events)<=5000
    # Deterministic within-document event shuffle: null feature, not a causal input.
    by_doc=collections.defaultdict(list)
    for i,e in enumerate(enriched):by_doc[e['document_id']].append(i)
    rng=random.Random(SEED)
    for doc in sorted(by_doc):
        positions=by_doc[doc]
        values=[enriched[i]['history']['mask'] for i in positions]
        rng.shuffle(values)
        for i,v in zip(positions,values):enriched[i]['history']['permuted_mask']=v
    return enriched,families


def prior(counts,labels):
    z=sum(counts.get(x,0) for x in labels)+len(labels)
    return {x:(counts.get(x,0)+1)/z for x in labels}


def smooth(table,key,parent,labels):
    counts=table.get(key,{})
    z=sum(counts.get(x,0) for x in labels)+TAU
    out={x:(counts.get(x,0)+TAU*parent[x])/z for x in labels}
    assert abs(sum(out.values())-1)<1e-12 and all(0<v<1 for v in out.values())
    return out


def lookup_table(train,field,target,filter_relation=False,gate=False):
    table=collections.defaultdict(collections.Counter)
    for e in train:
        if filter_relation and e['route']!='REL':continue
        key=e['features']['gate'] if gate and field is None else (
            e['features']['gate']+'|'+e['history'][field] if gate else e['history'][field])
        table[key][e[target]]+=1
    return table


def score():
    started=time.perf_counter()
    events,families=events_with_state()
    write(HERE/'FIT_CONTEXT_EVENTS.json',events)
    docs=sorted({e['document_id'] for e in events})
    assert len(docs)==51
    route_labels=['STOP','REL','OTHER']
    predictions=[]
    for doc in docs:
        train=[e for e in events if e['document_id']!=doc]
        held=[e for e in events if e['document_id']==doc]
        fg=collections.Counter(e['target_family'] for e in train if e['route']=='REL')
        rg=collections.Counter(e['route'] for e in train)
        fprior=prior(fg,families);rprior=prior(rg,route_labels)
        ftables={key:lookup_table(train,key,'target_family',True) for key in
                 ('prev_2bit','position','mask','last','mask_position','permuted_mask')}
        gate=lookup_table(train,None,'route',gate=True)
        rtables={key:lookup_table(train,key,'route',gate=True) for key in
                 ('position','mask','last','permuted_mask')}
        for e in held:
            family_score=None
            if e['route']=='REL':
                family_score={}
                for name in FAMILY_MODELS:
                    p=fprior if name=='GLOBAL' else smooth(
                        ftables[{'PREV_2BIT':'prev_2bit','POSITION':'position',
                                 'MASK':'mask','LAST':'last','MASK_POSITION':'mask_position',
                                 'PERMUTED_MASK':'permuted_mask'}[name]],
                        e['history'][{'PREV_2BIT':'prev_2bit','POSITION':'position',
                                      'MASK':'mask','LAST':'last','MASK_POSITION':'mask_position',
                                      'PERMUTED_MASK':'permuted_mask'}[name]],fprior,families)
                    assert abs(sum(p.values())-1)<1e-12
                    family_score[name]=-math.log2(p[e['target_family']])
            rp=smooth(gate,e['features']['gate'],rprior,route_labels)
            route_score={'GATE':-math.log2(rp[e['route']])}
            for name,field in [('GATE_POSITION','position'),('GATE_MASK','mask'),
                               ('GATE_LAST','last'),('GATE_PERMUTED_MASK','permuted_mask')]:
                p=smooth(rtables[field],e['features']['gate']+'|'+e['history'][field],rp,route_labels)
                route_score[name]=-math.log2(p[e['route']])
            predictions.append({'document_id':doc,'root':e['root'],'label':e['label'],
                                'route':e['route'],'target_family':e['target_family'],
                                'history':e['history'],'gate_feature':e['features']['gate'],
                                'family_bits':family_score,'route_bits':route_score,
                                'paragraph_id':e['paragraph_id'],'start':e['start']})
    return events,predictions,families,time.perf_counter()-started


def metrics(rows,field,names):
    return {name:{'bits_total':sum(r[field][name] for r in rows),
                  'bits_per_event':sum(r[field][name] for r in rows)/len(rows)}
            for name in names} if rows else None


def main():
    events,preds,families,elapsed=score()
    rel=[x for x in preds if x['route']=='REL']
    other=[x for x in preds if x['route']=='OTHER']
    fam_metrics=metrics(rel,'family_bits',FAMILY_MODELS)
    route_metrics=metrics(preds,'route_bits',ROUTE_MODELS)
    rel_route=metrics(rel,'route_bits',ROUTE_MODELS)
    other_route=metrics(other,'route_bits',ROUTE_MODELS)
    control_f=min(('GLOBAL','PREV_2BIT','POSITION','PERMUTED_MASK'),key=lambda x:fam_metrics[x]['bits_per_event'])
    candidate_f=min(('MASK','LAST','MASK_POSITION'),key=lambda x:fam_metrics[x]['bits_per_event'])
    control_r=min(('GATE','GATE_POSITION','GATE_PERMUTED_MASK'),key=lambda x:route_metrics[x]['bits_per_event'])
    candidate_r=min(('GATE_MASK','GATE_LAST'),key=lambda x:route_metrics[x]['bits_per_event'])
    rel_docs=sorted({e['document_id'] for e in rel})
    family_wins=sum(sum(x['family_bits'][candidate_f] for x in rel if x['document_id']==d)<
                    sum(x['family_bits'][control_f] for x in rel if x['document_id']==d)
                    for d in rel_docs)
    enough=len(rel_docs)>=30
    family_signal=(enough and
                   fam_metrics[control_f]['bits_per_event']-fam_metrics[candidate_f]['bits_per_event']>=.05 and
                   family_wins>len(rel_docs)/2)
    route_signal=(enough and
                  route_metrics[control_r]['bits_per_event']-route_metrics[candidate_r]['bits_per_event']>=.02 and
                  rel_route[control_r]['bits_per_event']-rel_route[candidate_r]['bits_per_event']>=.05 and
                  other_route[candidate_r]['bits_per_event']-other_route[control_r]['bits_per_event']<=.02)
    status='INCONCLUSIVE_SAMPLE' if not enough else 'SCREEN_SIGNAL' if family_signal or route_signal else 'NO_GAIN_IN_SCOPE'
    result={'status':status,'scope':'FIT-only 51-fold LODO relation-history screen',
            'events':len(preds),'relation_events':len(rel),'relation_documents':len(rel_docs),
            'families':families,'family_metrics':fam_metrics,'route_metrics':route_metrics,
            'relation_route_metrics':rel_route,'other_route_metrics':other_route,
            'best_family_control':control_f,'best_family_candidate':candidate_f,
            'family_candidate_doc_wins':family_wins,
            'best_route_control':control_r,'best_route_candidate':candidate_r,
            'gates':{'sample':enough,'family_signal':family_signal,'route_signal':route_signal},
            'wall_seconds':elapsed}
    write(HERE/'PREDICTIONS.json',preds)
    write(HERE/'RESULT.json',result)
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
