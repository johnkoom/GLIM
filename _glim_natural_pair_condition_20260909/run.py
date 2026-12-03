"""Train/calibrate four scales, lock all models, then open final natural test."""
import hashlib
import json
import time
from pathlib import Path
import core as c
np=c.np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
SCALES=(8192,16384,32768,65536)
NAMES=['TOKEN2']+[f'{a}_{m}' for a in c.ARMS for m in ('SINGLE','PAIR')]
PROTECTED=[ROOT/'glim_encoder.py',ROOT/'GLIM_DEFAULT_GOAL.md',
           ROOT/'_glim_pair_condition_20260909/RESULT.json',
           ROOT/'_glim_natural_soft_rules_20260909/RESULT.json']


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def write(name,data):
    with (HERE/name).open('x',encoding='utf8') as f:json.dump(data,f,ensure_ascii=False,separators=(',',':'))


def main():
    start=time.perf_counter()
    assert not (HERE/'START.json').exists()
    protected={str(p):sha(p) for p in PROTECTED}
    write('START.json',dict(protected=protected,code={p:sha(HERE/p) for p in ('core.py','run.py','CONTRACT.md')},
                            manifest_sha256=sha(HERE/'MANIFEST.json')))
    train=c.rows(HERE/'TRAIN.jsonl');cal=c.rows(HERE/'CAL.jsonl')
    ce,_,_=c.events(cal)
    books,columns=c.codebooks()
    np.savez_compressed(HERE/'CODEBOOKS.npz',**books)
    lock=dict(scales={},columns=columns,names=NAMES,cal_events=len(ce))
    common={}
    for target in SCALES:
        t=time.perf_counter()
        rr,n=c.prefix(train,target)
        ev,_,docs=c.events(rr)
        base=c.Base(ev)
        parts=base.parts(ce)
        beta_losses={str(beta):c.bits_loss(c.combine(parts,parts[2],beta,0)) for beta in (4,16,64)}
        beta=min((4,16,64),key=lambda b:beta_losses[str(b)])
        state=dict(actual_train_chars=n,train_events=len(ev),train_documents=len(docs),
                   eligible_train_events=int(c.eligible(ev).sum()),beta=beta,beta_cal_bits=beta_losses,models={})
        for arm in c.ARMS:
            t_fit=time.perf_counter()
            models=c.fit_conditions(ev,base,books[arm],columns[arm])
            fit_time=time.perf_counter()-t_fit
            for mode,model in models.items():
                r=c.expert(model,ce,books[arm],parts[0],parts[2])
                losses=[c.bits_loss(c.combine(parts,r,beta,lam)) for lam in c.LAMBDAS]
                index=min(range(len(losses)),key=lambda i:losses[i])
                model.update(lam=c.LAMBDAS[index],cal_bits=losses,arm_fit_seconds=fit_time)
                state['models'][f'{arm}_{mode}']=model
            print(target,arm,'fit',round(fit_time,3),flush=True)
        state['train_cal_seconds']=time.perf_counter()-t
        common[str(target)]=base.state()
        lock['scales'][str(target)]=state
        del base
    write('COMMON_COUNTS.json',common)
    write('MODEL_LOCK.json',lock)
    locked_hash=sha(HERE/'MODEL_LOCK.json')
    del common
    lock=json.loads((HERE/'MODEL_LOCK.json').read_text(encoding='utf8'))
    # First predictive access to the held-out test happens only after all models are locked.
    test=c.rows(HERE/'TEST.jsonl')
    te,docindex,docs=c.events(test)
    raw=te[:,2]!=c.EOS
    docchars=np.bincount(docindex[raw],minlength=len(docs))
    outputs={};rows=[]
    rng=np.random.default_rng(97203)
    resamples=rng.integers(0,len(docs),size=(2000,len(docs)))
    for target in SCALES:
        t=time.perf_counter()
        rr,_=c.prefix(train,target);ev,_,_=c.events(rr)
        base=c.Base(ev);parts=base.parts(te)
        state=lock['scales'][str(target)];beta=state['beta']
        probs=[c.combine(parts,parts[2],beta,0)]
        for name in NAMES[1:]:
            model=state['models'][name];arm=name.rsplit('_',1)[0]
            r=c.expert(model,te,books[arm],parts[0],parts[2])
            probs.append(c.combine(parts,r,beta,model['lam']))
        probs=np.stack(probs)
        assert np.all(probs>0) and np.all(probs<=1+1e-14)
        outputs[str(target)]=probs
        bb=-np.log2(probs)
        scores={name:dict(bpc=float(bb[i,raw].sum()/raw.sum()),
                         raw_bits=float(bb[i,raw].sum()),eos_bits=float(bb[i,~raw].sum()),
                         total_bits_per_raw_char=float(bb[i].sum()/raw.sum())) for i,name in enumerate(NAMES)}
        auxiliary={name:float(-np.log2(parts[i,raw]).sum()/raw.sum()) for i,name in enumerate(('P0','PCLASS','TOKEN1'))}
        docbits=np.stack([np.bincount(docindex[raw],weights=b[raw],minlength=len(docs)) for b in bb])
        ci={}
        true_i=NAMES.index('TRUE58_PAIR')
        for other in ('TOKEN2','TRUE58_SINGLE','JAMO15_PAIR','ID14_PAIR','SHUFFLE58_PAIR'):
            oi=NAMES.index(other)
            diff=docbits[oi]-docbits[true_i]
            boot=diff[resamples].sum(1)/docchars[resamples].sum(1)
            gain=float(diff.sum()/raw.sum())
            lo,hi=np.quantile(boot,[.025,.975])
            ci[other]=dict(gain_bpc=gain,ci95=[float(lo),float(hi)],pass_gate=bool(gain>=.01 and lo>0))
        rows.append(dict(target=target,actual_train_chars=state['actual_train_chars'],scores=scores,
                         auxiliary_bpc=auxiliary,true_pair_comparisons=ci,doc_raw_bits=docbits.tolist(),
                         combined_evaluation_and_reconstruction_seconds=time.perf_counter()-t))
    np.savez_compressed(HERE/'TEST_PROBABILITIES.npz',**outputs)
    assert sha(HERE/'MODEL_LOCK.json')==locked_hash
    assert {str(p):sha(p) for p in PROTECTED}==protected
    result=dict(status='COMPLETE_NATURAL_PAIR_CONDITION',scales=rows,names=NAMES,
                test_documents=docs,test_document_chars=docchars.tolist(),test_raw_chars=int(raw.sum()),
                test_eos_events=int((~raw).sum()),test_eligible_events=int(c.eligible(te).sum()),
                test_eligible_raw_chars=int((c.eligible(te)&raw).sum()),
                bootstrap_seed=97203,bootstrap_repeats=2000,multiple_comparison_correction=False,
                model_lock_sha256=locked_hash,elapsed_internal_seconds=time.perf_counter()-start,
                transformer_compared=False,scale_order_replicates=1)
    write('RESULT.json',result)
    print(json.dumps(dict(seconds=result['elapsed_internal_seconds'],test_chars=result['test_raw_chars'],
                          final_comparisons=rows[-1]['true_pair_comparisons'])),flush=True)


if __name__=='__main__':main()
