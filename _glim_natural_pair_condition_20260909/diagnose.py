"""Fixed-setting post-result ablations, using independent audit evaluator."""
import hashlib
import json
import math
import time
from collections import Counter
from pathlib import Path
import audit as a
np=a.np
HERE=Path(__file__).resolve().parent


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    start=time.perf_counter()
    protected={p:sha(HERE/p) for p in ('RESULT.json','MODEL_LOCK.json','TEST_PROBABILITIES.npz','TRAIN.jsonl','CAL.jsonl','TEST.jsonl')}
    lock=a.load('MODEL_LOCK.json');result=a.load('RESULT.json');train=a.lines('TRAIN.jsonl');te=a.events(a.lines('TEST.jsonl'))
    raw=np.array([y!=a.EOS for x,z,y,doc in te]);docs=result['test_documents'];di=np.array([docs.index(t[3]) for t in te])
    docchars=np.bincount(di[raw],minlength=len(docs))
    samples=np.random.default_rng(97204).integers(0,len(docs),size=(2000,len(docs)))
    rows=[];max_original_error=0.
    with np.load(HERE/'CODEBOOKS.npz') as z:books={name:z[name] for name in lock['columns']}
    with np.load(HERE/'TEST_PROBABILITIES.npz') as pp:
        for row in result['scales']:
            target=row['target'];state=lock['scales'][str(target)];m=state['models']['TRUE58_PAIR']
            rr,_=a.prefix(train,target);ev=a.events(rr);counts=a.base_counts(ev);p0,context=a.priors(counts)
            pooled=Counter(y for x,z,y,doc in ev if a.h(x) and a.h(z))
            merged=Counter()
            for branch in m['counts']:merged.update(dict(branch))
            assert pooled==merged and sum(pooled.values())==sum(m['totals'])
            n=sum(pooled.values());beta=state['beta'];lam=m['lam']
            original,_,_=a.evaluate(te,state,books,context,False)
            max_original_error=max(max_original_error,float(np.max(np.abs(original-pp[str(target)]))))
            true=original[result['names'].index('TRUE58_PAIR')];base=original[0]
            removed=[];global_only=[];categories=[]
            for x,z,y,doc in te:
                p,p1,cy,total=context(x,z,y)
                q=(cy+beta*p1)/(total+beta)
                if a.h(x) and a.h(z):
                    rn=(pooled.get(y,0)+32*p)/(n+32)
                    removed.append(q+lam*beta/(total+beta)*(rn-p1))
                    global_only.append(q+lam*beta/(total+beta)*(p-p1))
                    category=('unseen_output' if y not in counts[0] else 'seen_pair_target' if cy else
                              'seen_context_unseen_target' if total else 'unseen_context_seen_prev' if z in counts[2] else 'unseen_prev')
                else:
                    removed.append(q);global_only.append(q);category='outside_HH'
                categories.append(category)
            probs=dict(TOKEN2=base,TRUE58_PAIR=true,NO_CONDITION=np.array(removed),GLOBAL_PRIOR=np.array(global_only))
            bb={name:-np.log2(p) for name,p in probs.items()}
            scores={name:float(bits[raw].sum()/raw.sum()) for name,bits in bb.items()}
            comparisons={}
            true_doc=np.bincount(di[raw],weights=bb['TRUE58_PAIR'][raw],minlength=len(docs))
            for name in ('TOKEN2','NO_CONDITION','GLOBAL_PRIOR'):
                diff=np.bincount(di[raw],weights=bb[name][raw],minlength=len(docs))-true_doc
                boot=diff[samples].sum(1)/docchars[samples].sum(1)
                comparisons[name]=dict(true_gain_bpc=float(diff.sum()/raw.sum()),ci95=np.quantile(boot,[.025,.975]).tolist())
            split={}
            for cat in sorted(set(categories)):
                mask=raw&np.array([x==cat for x in categories])
                split[cat]=dict(positions=int(mask.sum()),true_gain_whole_bpc=float((bb['TOKEN2'][mask]-bb['TRUE58_PAIR'][mask]).sum()/raw.sum()),
                                condition_gain_whole_bpc=float((bb['NO_CONDITION'][mask]-bb['TRUE58_PAIR'][mask]).sum()/raw.sum()))
            rows.append(dict(target=target,scores=scores,comparisons=comparisons,position_decomposition=split,
                             retained_gain_fraction=(scores['TOKEN2']-scores['NO_CONDITION'])/(scores['TOKEN2']-scores['TRUE58_PAIR'])))
    assert {p:sha(HERE/p) for p in protected}==protected and max_original_error<1e-12
    out=dict(status='COMPLETE_POSTHOC_FIXED_ABLATIONS',posthoc=True,cal_retuned=False,
             primary_results_unchanged=True,scales=rows,max_primary_probability_error=max_original_error,
             elapsed_internal_seconds=time.perf_counter()-start)
    with (HERE/'POSTHOC_RESULT.json').open('x',encoding='utf8') as f:json.dump(out,f,ensure_ascii=False,indent=2)
    print(json.dumps(out,ensure_ascii=False))


if __name__=='__main__':main()
