"""Independent causal state, fold exclusion and probability checks for B-3."""
import collections
import hashlib
import json
import math
import random
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
A=ROOT/'_glim_natural_relation_coverage_20260929'
B1=ROOT/'_glim_relation_family_b_20260929'
B2=ROOT/'_glim_causal_relation_router_b2_20260929'


def load(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def rebuild_history():
    b1=load(B1/'FIT_MODEL.json')
    families=['|'.join(p['suffixes']) for p in b1['pairs']]
    sf={s:'|'.join(p['suffixes']) for p in b1['pairs'] for s in p['suffixes']}
    occurrences=load(A/'FIT_OCCURRENCES.json')
    events=load(B2/'FIT_EVENTS.json')
    by_para=collections.defaultdict(list)
    by_word=collections.defaultdict(list)
    for x in occurrences:by_para[(x['document_id'],x['paragraph_id'])].append(x)
    for e in events:by_word[(e['document_id'],e['paragraph_id'],e['start'],e['end'])].append(e)
    out=[]
    for rawline in (ROOT/'_glim_relation_replication_20260912'/'TRAIN.jsonl').read_text(encoding='utf8').splitlines():
        line=json.loads(rawline)
        d,p=line['document_id'],line['paragraph_id']
        mask=0;last='NONE';position=0;prior_end=None
        for x in sorted(by_para.pop((d,p),[]),key=lambda v:v['start']):
            if prior_end is not None and set(line['text'][prior_end:x['start']]) & set('.?!'):
                mask=0;last='NONE';position=0
            assert line['text'][x['start']:x['end']]==x['word']
            bucket='0' if position==0 else '1-2' if position in (1,2) else '3+'
            for e in by_word.pop((d,p,x['start'],x['end']),[]):
                out.append((d,p,x['start'],e['root'],e['label'],str(mask),last,bucket,
                            str(mask)+'|'+bucket,e['features']['family_context']))
            if len(x['word'])>=3 and x['word'][-1] in sf:
                last=sf[x['word'][-1]]
                mask|=1<<families.index(last)
            position+=1;prior_end=x['end']
    assert not by_para and not by_word
    return out


def smooth(counts,base,labels):
    den=sum(counts.get(y,0) for y in labels)+8
    return {y:(counts.get(y,0)+8*base[y])/den for y in labels}


def prior(counts,labels):
    z=sum(counts.get(y,0) for y in labels)+len(labels)
    return {y:(counts.get(y,0)+1)/z for y in labels}


def main():
    lock=load(HERE/'MODEL_LOCK.json')
    for rel,value in lock['files'].items():assert sha(ROOT/rel)==value,rel
    events=load(HERE/'FIT_CONTEXT_EVENTS.json')
    preds=load(HERE/'PREDICTIONS.json')
    result=load(HERE/'RESULT.json')
    rebuilt=rebuild_history()
    actual=[(e['document_id'],e['paragraph_id'],e['start'],e['root'],e['label'],
             e['history']['mask'],e['history']['last'],e['history']['position'],
             e['history']['mask_position'],e['history']['prev_2bit']) for e in events]
    assert rebuilt==actual
    assert len(events)==len(preds)==result['events']==3060
    b1=load(B1/'FIT_MODEL.json')
    families=['|'.join(p['suffixes']) for p in b1['pairs']]
    relation_docs={x['document_id'] for x in events if x['route']=='REL'}
    assert len(relation_docs)==result['relation_documents']
    rng=random.Random(20260929)
    by_doc=collections.defaultdict(list)
    for i,e in enumerate(events):by_doc[e['document_id']].append(i)
    for d in sorted(by_doc):
        indices=by_doc[d]
        original=[events[i]['history']['mask'] for i in indices]
        rng.shuffle(original)
        assert original==[events[i]['history']['permuted_mask'] for i in indices]
    # Rebuild each fold from all other documents for the key models, independently.
    predmap={(x['document_id'],x['paragraph_id'],x['start'],x['root']):x for x in preds}
    assert len(predmap)==len(preds)
    maxerr=0.0
    for d in sorted(by_doc):
        train=[e for e in events if e['document_id']!=d]
        fg=collections.Counter(e['target_family'] for e in train if e['route']=='REL')
        rg=collections.Counter(e['route'] for e in train)
        fb=prior(fg,families);rb=prior(rg,['STOP','REL','OTHER'])
        family_mask=collections.defaultdict(collections.Counter)
        family_prev=collections.defaultdict(collections.Counter)
        route_gate=collections.defaultdict(collections.Counter)
        route_mask=collections.defaultdict(collections.Counter)
        for e in train:
            g=e['features']['gate'];r=e['route'];h=e['history']
            route_gate[g][r]+=1
            route_mask[(g,h['mask'])][r]+=1
            if r=='REL':
                family_mask[h['mask']][e['target_family']]+=1
                family_prev[h['prev_2bit']][e['target_family']]+=1
        for e in (events[i] for i in by_doc[d]):
            p=predmap[(d,e['paragraph_id'],e['start'],e['root'])]
            assert p['route']==e['route'] and p['target_family']==e['target_family']
            g=e['features']['gate'];h=e['history'];y=e['route']
            gate=smooth(route_gate[g],rb,['STOP','REL','OTHER'])
            mask=smooth(route_mask[(g,h['mask'])],gate,['STOP','REL','OTHER'])
            maxerr=max(maxerr,abs(-math.log2(gate[y])-p['route_bits']['GATE']),
                       abs(-math.log2(mask[y])-p['route_bits']['GATE_MASK']))
            assert math.isclose(-math.log2(gate[y]),p['route_bits']['GATE'],abs_tol=1e-12)
            assert math.isclose(-math.log2(mask[y]),p['route_bits']['GATE_MASK'],abs_tol=1e-12)
            if y=='REL':
                z=e['target_family']
                pm=smooth(family_mask[h['mask']],fb,families)
                pp=smooth(family_prev[h['prev_2bit']],fb,families)
                maxerr=max(maxerr,abs(-math.log2(pm[z])-p['family_bits']['MASK']),
                           abs(-math.log2(pp[z])-p['family_bits']['PREV_2BIT']))
                assert math.isclose(-math.log2(pm[z]),p['family_bits']['MASK'],abs_tol=1e-12)
                assert math.isclose(-math.log2(pp[z]),p['family_bits']['PREV_2BIT'],abs_tol=1e-12)
    for name,m in result['route_metrics'].items():
        assert math.isclose(sum(p['route_bits'][name] for p in preds),m['bits_total'],abs_tol=1e-9)
    rel=[p for p in preds if p['route']=='REL']
    for name,m in result['family_metrics'].items():
        assert math.isclose(sum(p['family_bits'][name] for p in rel),m['bits_total'],abs_tol=1e-9)
    out={'status':'PASS','locked_files':len(lock['files']),
         'causal_events_rebuilt':len(events),'folds_verified':len(by_doc),
         'max_probability_loss_error':maxerr,'future_word_write_leak':False}
    (HERE/'INDEPENDENT_AUDIT.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,sort_keys=True),encoding='utf8')
    print(json.dumps(out,ensure_ascii=False))


if __name__=='__main__':main()
