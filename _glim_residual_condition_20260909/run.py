import hashlib
import json
import time
from pathlib import Path
import learner as l
b=l.b;np=b.np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
SCALES=(8192,16384,32768,65536)
NAMES=['TOKEN2','STRONG']+[f'{arm}_RESIDUAL_{mode}' for arm in b.ARMS for mode in ('SINGLE','PAIR')]+['TRUE58_EXPERT_PAIR']
PROTECTED=[ROOT/'glim_encoder.py',ROOT/'GLIM_DEFAULT_GOAL.md',
           ROOT/'_glim_natural_pair_condition_20260909/RESULT.json',
           ROOT/'_glim_natural_pair_condition_20260909/POSTHOC_RESULT.json',
           ROOT/'_glim_natural_pair_condition_20260909/core.py']


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(n,v):
    with (HERE/n).open('x',encoding='utf8') as f:json.dump(v,f,ensure_ascii=False,separators=(',',':'))


def main():
    start=time.perf_counter();assert not (HERE/'START.json').exists()
    protected={str(p):sha(p) for p in PROTECTED}
    write('START.json',dict(protected=protected,code={n:sha(HERE/n) for n in ('base.py','learner.py','run.py','CONTRACT.md')},
                            manifest_sha256=sha(HERE/'MANIFEST.json')))
    train=b.rows(HERE/'TRAIN.jsonl');ce,_,_=b.events(b.rows(HERE/'CAL.jsonl'))
    books,columns=b.codebooks();np.savez_compressed(HERE/'CODEBOOKS.npz',**books)
    lock=dict(scales={},names=NAMES,columns=columns,configs=l.CONFIGS,cal_events=len(ce));common={}
    for target in SCALES:
        t=time.perf_counter();rr,n=b.prefix(train,target);folds,sides=l.folds(rr)
        oof_config=l.choose_config([(f['val'],f['parts'],f['pool']) for f in folds])
        proposals={};fit_times={}
        for arm in b.ARMS:
            t0=time.perf_counter();proposals[arm]=l.proposal(folds,oof_config['config'],books[arm],columns[arm]);fit_times[arm]=time.perf_counter()-t0
            print(target,arm,'OOF search',round(fit_times[arm],3),flush=True)
        fold_stats=[dict(fit_events=len(f['fit']),val_events=len(f['val']),fit_hh=int(b.eligible(f['fit']).sum()),val_hh=int(b.eligible(f['val']).sum())) for f in folds]
        del folds
        ev,_,docs=b.events(rr);base=b.Base(ev);pool=l.pooled(ev);parts=base.parts(ce)
        config=l.choose_config([(ce,parts,pool)])
        state=dict(actual_train_chars=n,train_events=len(ev),train_documents=len(docs),folds=sides,fold_stats=fold_stats,
                   oof_baseline=oof_config,final_baseline=config,proposals=proposals,fit_seconds=fit_times,models={})
        specs=[(arm,'RESIDUAL',mode) for arm in b.ARMS for mode in ('SINGLE','PAIR')]+[('TRUE58','EXPERT','PAIR')]
        for arm,objective,mode in specs:
            model=l.refit(ev,books[arm],columns[arm],mode,proposals[arm][mode][objective])
            losses=[b.bits_loss(l.predict(ce,parts,pool,config['config'],model,books[arm],eta)) for eta in b.LAMBDAS]
            selected=0
            for i in range(1,len(losses)):
                if losses[i]<losses[selected]-1e-9:selected=i
            model.update(eta=b.LAMBDAS[selected],cal_bits=losses,arm=arm,objective=objective)
            state['models'][f'{arm}_{objective}_{mode}']=model
        state['train_select_cal_seconds']=time.perf_counter()-t
        common[str(target)]=dict(base=base.state(),pool=sorted(pool.items()))
        lock['scales'][str(target)]=state
    write('COMMON_COUNTS.json',common);write('MODEL_LOCK.json',lock)
    lock_hash=sha(HERE/'MODEL_LOCK.json');del common
    lock=json.loads((HERE/'MODEL_LOCK.json').read_text(encoding='utf8'))
    te,di,docs=b.events(b.rows(HERE/'TEST.jsonl'));raw=te[:,2]!=b.EOS
    docchars=np.bincount(di[raw],minlength=len(docs));nraw=int(raw.sum())
    samples=np.random.default_rng(97303).integers(0,len(docs),size=(2000,len(docs)))
    records=[];arrays={}
    for target in SCALES:
        t=time.perf_counter();rr,_=b.prefix(train,target);ev,_,_=b.events(rr);base=b.Base(ev);pool=l.pooled(ev);parts=base.parts(te)
        state=lock['scales'][str(target)];cfg=state['final_baseline']['config'];weak=state['final_baseline']['weak_config']
        pp=[l.probability(parts,parts[2],weak),l.probability(parts,l.backoff(te,parts,pool,cfg),cfg)]
        for name in NAMES[2:]:
            m=state['models'][name];pp.append(l.predict(te,parts,pool,cfg,m,books[m['arm']],m['eta']))
        pp=np.stack(pp);assert np.all(pp>0) and np.all(pp<=1+1e-14)
        arrays[str(target)]=pp;bb=-np.log2(pp)
        scores={name:dict(bpc=float(bb[i,raw].sum()/nraw),raw_bits=float(bb[i,raw].sum()),eos_bits=float(bb[i,~raw].sum())) for i,name in enumerate(NAMES)}
        db=np.stack([np.bincount(di[raw],weights=row[raw],minlength=len(docs)) for row in bb]);ti=NAMES.index('TRUE58_RESIDUAL_PAIR')
        comparisons={}
        for other in ('TOKEN2','STRONG','TRUE58_RESIDUAL_SINGLE','TRUE58_EXPERT_PAIR','JAMO15_RESIDUAL_PAIR','ID14_RESIDUAL_PAIR','SHUFFLE58_RESIDUAL_PAIR'):
            diff=db[NAMES.index(other)]-db[ti];gain=float(diff.sum()/nraw)
            boot=diff[samples].sum(1)/docchars[samples].sum(1);lo,hi=np.quantile(boot,[.025,.975])
            comparisons[other]=dict(gain_bpc=gain,ci95=[float(lo),float(hi)],pass_gate=bool(gain>=.01 and lo>0))
        records.append(dict(target=target,actual_train_chars=state['actual_train_chars'],scores=scores,comparisons=comparisons,
                            doc_raw_bits=db.tolist(),reconstruct_and_evaluate_seconds=time.perf_counter()-t))
    np.savez_compressed(HERE/'TEST_PROBABILITIES.npz',**arrays)
    assert sha(HERE/'MODEL_LOCK.json')==lock_hash and {str(p):sha(p) for p in PROTECTED}==protected
    result=dict(status='COMPLETE_RESIDUAL_CONDITION_NATURAL',scales=records,names=NAMES,test_documents=docs,
                test_document_chars=docchars.tolist(),test_raw_chars=nraw,test_eos_events=int((~raw).sum()),
                test_hh_raw_chars=int((b.eligible(te)&raw).sum()),bootstrap_seed=97303,bootstrap_repeats=2000,
                multiple_comparison_correction=False,model_lock_sha256=lock_hash,
                elapsed_internal_seconds=time.perf_counter()-start,transformer_compared=False)
    write('RESULT.json',result)
    print(json.dumps(dict(seconds=result['elapsed_internal_seconds'],test_chars=nraw,last_comparisons=records[-1]['comparisons'])),flush=True)


if __name__=='__main__':main()
