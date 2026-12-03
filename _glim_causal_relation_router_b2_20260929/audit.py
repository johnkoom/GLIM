"""Separate chronological event and probability audit for B-2."""
import collections
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
A = ROOT/'_glim_natural_relation_coverage_20260929'
B1 = ROOT/'_glim_relation_family_b_20260929'


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def independently_rebuild(raw_path, occ_path, suffixes):
    occ = read(occ_path)
    grouped = collections.defaultdict(list)
    for x in occ:
        grouped[(x['document_id'],x['paragraph_id'])].append(x)
    seen = collections.defaultdict(collections.Counter)
    previous = {}
    rows = []
    for textline in raw_path.read_text(encoding='utf8').splitlines():
        line = json.loads(textline)
        doc,pid = line['document_id'],line['paragraph_id']
        for o in sorted(grouped.pop((doc,pid),[]),key=lambda z:z['start']):
            word=o['word']
            assert line['text'][o['start']:o['end']] == word
            for length in range(2,len(word)+1):
                root=word[:length]
                n=seen[doc][root]
                if n==0:continue
                label=('STOP' if length==len(word) else
                       'R:'+word[-1] if length+1==len(word) and word[-1] in suffixes
                       else 'OTHER')
                rows.append((doc,pid,o['start'],o['end'],word,root,label,n,previous.get(doc)))
            seen[doc][word]+=1
            previous[doc]=word
    assert not grouped
    return rows


def smoothed(table,key,global_count,labels):
    den0=sum(global_count.get(x,0) for x in labels)+len(labels)
    prior={x:(global_count.get(x,0)+1)/den0 for x in labels}
    row=table.get(key,{})
    den=sum(row.get(x,0) for x in labels)+8
    return {x:(row.get(x,0)+8*prior[x])/den for x in labels}


def main():
    lock=read(HERE/'MODEL_LOCK.json')
    for rel,expected in lock['files'].items():
        assert sha(ROOT/rel)==expected,rel
    b1=read(B1/'FIT_MODEL.json')
    model=read(HERE/'ROUTER_MODEL.json')
    result=read(HERE/'RESULT.json')
    eval_events=read(HERE/'EVAL_EVENTS.json')
    fit_events=read(HERE/'FIT_EVENTS.json')
    suffixes={s for pair in b1['pairs'] for s in pair['suffixes']}
    assert len(suffixes)==8
    paths=[(ROOT/'_glim_relation_replication_20260912'/'TRAIN.jsonl',
            A/'FIT_OCCURRENCES.json',fit_events),
           (ROOT/'_glim_context_routes_20260919'/'TEST.jsonl',
            A/'EVAL_OCCURRENCES.json',eval_events)]
    for raw,occs,events in paths:
        rebuilt=independently_rebuild(raw,occs,suffixes)
        actual=[(e['document_id'],e['paragraph_id'],e['start'],e['end'],
                 e['word'],e['root'],e['label'],e['prior_count'],e['previous'])
                for e in events]
        assert rebuilt==actual,(len(rebuilt),len(actual))
    assert len(fit_events)==model['train_events']==3060
    label_counts=collections.Counter(e['label'] for e in fit_events)
    assert dict(label_counts)==model['global_labels']
    fit_text=[json.loads(line)['text'] for line in
              (ROOT/'_glim_relation_replication_20260912'/'TRAIN.jsonl')
              .read_text(encoding='utf8').splitlines()]
    assert all(e['strict_new_raw_root']==(not any(e['root'] in t for t in fit_text))
               for e in eval_events)
    strict=[e for e in eval_events if e['strict_new_raw_root']]
    assert len(strict)==result['strict_events']
    assert len({e['root'] for e in strict})==result['strict_unique_roots']
    assert len({e['document_id'] for e in strict})==result['strict_documents']
    fam_map={s:a+'|'+b for a,b in [p['suffixes'] for p in b1['pairs']] for s in (a,b)}
    max_error=0.0
    for e in eval_events:
        for name in result['strict_scores']:
            s=e['score'][name]
            assert math.isclose(s['bits'],-math.log2(s['probability']),abs_tol=1e-12)
            assert math.isclose(s['normalization'],1,abs_tol=1e-12)
        expected_global=(model['global_labels'].get(e['label'],0)+1)/(
            model['train_events']+len(model['labels']))
        max_error=max(max_error,abs(e['score']['GLOBAL']['probability']-expected_global))
        assert math.isclose(e['score']['GLOBAL']['probability'],expected_global,abs_tol=1e-12)
        routes=['STOP','REL','OTHER']
        rp=smoothed(model['route_table'],e['features']['gate'],model['route_global'],routes)
        if e['label']=='STOP' or e['label']=='OTHER':
            p=rp[e['label']]
        else:
            suffix=e['label'][2:]
            fam=fam_map[suffix]
            fp=smoothed(model['family_table'],e['features']['family_context'],
                        model['family_global'],model['families'])
            idx=int((ord(e['root'][-1])-0xAC00)%28!=0)
            counts=b1['models'][fam]['tables']['glim58_jong'][str(idx)]
            p0=(counts[0]+1)/(sum(counts)+2)
            vp=p0 if suffix==b1['models'][fam]['suffixes'][0] else 1-p0
            p=rp['REL']*fp[fam]*vp
        max_error=max(max_error,abs(p-e['score']['TRUE']['probability']))
        assert math.isclose(p,e['score']['TRUE']['probability'],abs_tol=1e-12)
        assert e['score']['TRUE']['bits']==e['score']['JAMO']['bits']==e['score']['UNICODE']['bits']
    for name,metrics in result['strict_scores'].items():
        bits=sum(e['score'][name]['bits'] for e in strict)
        assert math.isclose(bits,metrics['bits_total'],abs_tol=1e-10)
    evidence={'status':'PASS','locked_files':len(lock['files']),
              'fit_events_rebuilt':len(fit_events),'eval_events_rebuilt':len(eval_events),
              'strict_events_verified':len(strict),'max_probability_error':max_error,
              'chronological_prefix_eligibility_verified':True}
    (HERE/'INDEPENDENT_AUDIT.json').write_text(
        json.dumps(evidence,ensure_ascii=False,sort_keys=True,indent=2),encoding='utf8')
    print(json.dumps(evidence,ensure_ascii=False))


if __name__=='__main__':
    main()
