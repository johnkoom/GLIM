"""Independent Unicode binding and probability regression; no training."""
import json
import math
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import run as impl

def reference(pattern,text):
    # Independently enumerate variable lengths and assemble complete text.
    answers = []
    literals = [x for x in pattern if isinstance(x,str)]
    assert sum(not isinstance(x,str) for x in pattern) == 1
    before = ''
    for x in pattern:
        if not isinstance(x,str): break
        before += x
    for n in range(1,7):
        binding = text[len(before):len(before)+n]
        if len(binding)!=n: continue
        candidate = ''.join(x if isinstance(x,str) else binding for x in pattern)
        if candidate == text: answers.append(binding)
    return answers

def predict_unicode(groups,logs,prefix,target,base):
    words,ps = {},[]
    b = base.prob(tuple(prefix),target)
    for g,ls in zip(groups,logs):
        ds=[]
        for rule in g['rules']:
            values=reference(rule['prefix'],prefix)
            dist={}
            for v in values:
                completion=''.join(x if isinstance(x,str) else v for x in rule['suffix'])
                dist[completion]=dist.get(completion,0)+1/len(values)
            ds.append(dist)
        if not any(ds): continue
        mx=max(ls)
        w=[math.exp(x-mx) for x in ls]
        norm=sum(w)
        w=[x/norm for x in w]
        p=w[-1]*b
        for weight,dist in zip(w,ds):
            first=sum(v for seq,v in dist.items() if seq[0]==target)
            p+=weight*(.95*first+.05*b if dist else b)
            for seq,v in dist.items(): words[seq]=words.get(seq,0)+.95*weight*v
        ps.append(p)
    if not ps: return b,'',0.
    words={s:p/len(ps) for s,p in words.items()}
    best=max(words,key=words.get) if words else ''
    mass=words.get(best,0.)
    return .5*b+.5*sum(ps)/len(ps),best if mass>=.5 else '',mass

def main():
    model=impl.read(impl.PARENT/'MODEL.json')
    docs=[d for name in impl.FILES for d in impl.read(impl.PARENT/name)]
    readable=[r['prefix'] for g in model['TRUE']['readable'] for r in g['rules']]
    total=0
    negatives=0
    for rep in impl.REPS:
        for method in impl.METHODS:
            engine=impl.Engine(model,rep,method)
            for doc in docs:
                seq=engine.encode(doc)
                for pos in range(len(doc)):
                    expected=tuple(tuple((engine.encode(v),) for v in reference(p,doc[:pos])) for p in readable)
                    assert engine.match_all(seq[:pos])==expected,(rep,method,pos)
                    total+=len(expected)
            # Mutate exactly one role of a literal; all are conjunctions, not unions.
            synthetic=json.loads(json.dumps(model))
            for r in impl.REPS:
                enc=impl.Engine(model,r,'DIRECT_BLOCK')
                rule=dict(prefix=[['L',list(enc.encode('각'))],['V',0],['L',list(enc.encode('간'))]],
                          suffix=[['V',0]],target=0)
                synthetic[r]['roots']=[dict(rules=[rule])]
            check=impl.Engine(synthetic,rep,method)
            for text in ('각민간','각민수간','낙민간','걱민간','간민간','각민난','각민건','각민각','각간','각가나다라마바사간','각A간'):
                expect=reference(['각',{'var':0},'간'],text)
                got=check.match_all(check.encode(text))[0]
                assert got==tuple((check.encode(v),) for v in expect),(rep,method,text)
                negatives+=1
    base=impl.core.Base([tuple(d) for d in impl.read(impl.PARENT/'TRAIN.json')])
    saved=impl.read(impl.PARENT/'PREDICTIONS.json')['TRUE']
    metadata={r['id']:r for r in impl.read(impl.PARENT/'TEST_META.json')}
    maxerr=0.
    for row in saved:
        prefix=metadata[row['id']]['prompt']
        p,completion,mass=predict_unicode(model['TRUE']['readable'],model['TRUE']['logs'][row['world']],prefix,row['answer'][0],base)
        old=row['arms']['LEARNED']
        maxerr=max(maxerr,abs(p-old['probability']),abs(mass-old['copy_mass']))
        assert completion==old['completion'] and maxerr<=1e-12
    lock=impl.read(impl.HERE/'LOCK.json')
    assert all(impl.sha(p)==h for p,h in lock['protected'].items())
    assert all(impl.sha(impl.HERE/n)==h for n,h in lock['scripts'].items())
    audit=dict(status='PASS',independent_binding_comparisons=total,component_cases=negatives,
               original_prediction_rows=len(saved),max_probability_or_mass_error=maxerr,protected_unchanged=True)
    impl.dump('INDEPENDENT_AUDIT.json',audit)
    impl.dump('COMPLETION.json',dict(status='COMPLETE',hashes={p.name:impl.sha(p) for p in impl.HERE.iterdir() if p.is_file() and p.suffix in ('.py','.md','.json')}))
    print(json.dumps(audit),flush=True)

if __name__=='__main__': main()
