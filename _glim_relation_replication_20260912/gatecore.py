import json,time,hashlib
from pathlib import Path
import learner as l
b=l.b;np=b.np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
SCALES=(8192,16384,32768,65536);NAMES=('STRONG','GLOBAL','RUN','FREQ','HASH');ALPHAS=(0.,.25,.5,1.)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(name,value):
    with (HERE/name).open('x',encoding='utf8') as f:json.dump(value,f,ensure_ascii=False,separators=(',',':'))
def states(rr):
    runs=[];hashes=[]
    for row in rr:
        run=0;hashed=97502
        for y in [*map(ord,row['text']),b.EOS]:
            runs.append(min(run,4));hashes.append(hashed)
            run=min(run+1,4) if b.hangul(y) else 0
            hashed=((hashed^(y+1))*1099511628211)&((1<<64)-1)
    return np.asarray(runs),np.asarray(hashes,dtype=np.uint64)
def groupings(ev,parts,ss,thresholds):
    run,hashed=ss
    return dict(GLOBAL=np.zeros(len(ev),dtype=np.int64),RUN=np.clip(run-2,0,2),
                FREQ=np.where(parts[4]==0,0,np.where(parts[4]<=3,1,2)),
                HASH=(hashed>=thresholds[0]).astype(np.int64)+(hashed>=thresholds[1]).astype(np.int64))
def expert(ev,codes):return l.refit(ev,codes,[10,15],'PAIR',dict(indices=[0,1],source='prior fixed bits, no new feature search'))
def components(ev,parts,pool,cfg,model,codes):
    bb=l.backoff(ev,parts,pool,cfg);q=l.probability(parts,bb,cfg)
    r=b.expert(model,ev,codes,parts[0],parts[2]);d=cfg['beta']/(parts[4]+cfg['beta'])*(r-bb)
    return q,d
def choose(losses):
    best=0
    for i in range(1,len(losses)):
        if losses[i]<losses[best]-1e-9:best=i
    return best
def main():
    t0=time.perf_counter()
    protection=[ROOT/'glim_encoder.py',ROOT/'GLIM_DEFAULT_GOAL.md',ROOT/'_glim_residual_condition_20260909/RESULT.json',ROOT/'_glim_context_error_audit_20260909/RESULT.json']
    protected={str(p):sha(p) for p in protection}
    write('START.json',dict(protected=protected,code={n:sha(HERE/n) for n in ('run.py','base.py','learner.py','CONTRACT.md')},manifest_sha256=sha(HERE/'MANIFEST.json')))
    train=b.rows(HERE/'TRAIN.jsonl');cal=b.rows(HERE/'CAL.jsonl');ce,_,_=b.events(cal);cs=states(cal)
    codes=np.asarray([int(b.encode_syllable(chr(0xac00+i)),2) for i in range(b.H)],dtype=np.uint64)
    codes.tofile(HERE/'TRUE58_CODEBOOK.bin')
    lock=dict(names=NAMES,alphas=ALPHAS,scales={});common={}
    for target in SCALES:
        t=time.perf_counter();rr,n=b.prefix(train,target);ev,_,docs=b.events(rr);ss=states(rr)
        mask=b.eligible(ev);counts=np.bincount(np.clip(ss[0][mask]-2,0,2),minlength=3)
        thresholds=[int(sum(map(int,counts[:i]))*(1<<64)//int(counts.sum())) for i in (1,2)]
        # No category is absent in these fixtures; avoid an unrepresentable 2^64 threshold.
        assert 0<thresholds[0]<thresholds[1]<(1<<64)
        folds,sides=l.folds(rr);cfg=l.choose_config([(f['val'],f['parts'],f['pool']) for f in folds])
        buffers=[]
        for fold,side in zip(folds,(0,1)):
            vr=[row for row in rr if sides[row['document_id']]==side]
            mdl=expert(fold['fit'],codes);q,d=components(fold['val'],fold['parts'],fold['pool'],cfg['config'],mdl,codes)
            gg=groupings(fold['val'],fold['parts'],states(vr),thresholds)
            buffers.append((q,d,gg,b.eligible(fold['val'])))
        gates={}
        for name in NAMES[1:]:
            count=1 if name=='GLOBAL' else 3;eta=[];lossgrid=[];occupancy=[]
            for k in range(count):
                losses=[sum(b.bits_loss((q+value*d)[hh&(gg[name]==k)]) for q,d,gg,hh in buffers) for value in b.LAMBDAS]
                eta.append(b.LAMBDAS[choose(losses)]);lossgrid.append(losses)
                occupancy.append(sum(int((hh&(gg[name]==k)).sum()) for _,_,gg,hh in buffers))
            gates[name]=dict(eta=eta,oof_bits_grid=lossgrid,oof_group_counts=occupancy)
        del folds,buffers
        baseline=b.Base(ev);pool=l.pooled(ev);mdl=expert(ev,codes);parts=baseline.parts(ce)
        calconfig=l.choose_config([(ce,parts,pool)]);q,d=components(ce,parts,pool,calconfig['config'],mdl,codes)
        gg=groupings(ce,parts,cs,thresholds)
        for name in NAMES[1:]:
            eta=np.asarray(gates[name]['eta'])[gg[name]]
            losses=[b.bits_loss(q+alpha*eta*d) for alpha in ALPHAS]
            gates[name].update(alpha=ALPHAS[choose(losses)],cal_bits_grid=losses)
        state=dict(actual_train_chars=n,train_events=len(ev),train_documents=docs,folds=sides,
                   run_train_counts=counts.tolist(),hash_thresholds=thresholds,oof_config=cfg,cal_config=calconfig,
                   expert=mdl,gates=gates,fit_cal_seconds=time.perf_counter()-t)
        lock['scales'][str(target)]=state
        common[str(target)]=dict(base=baseline.state(),pool=sorted(pool.items()))
        print(target,n,{name:(g['eta'],g['alpha']) for name,g in gates.items()},flush=True)
    write('COMMON_COUNTS.json',common);write('MODEL_LOCK.json',lock);locked=sha(HERE/'MODEL_LOCK.json')
    del common
    test=b.rows(HERE/'TEST.jsonl');te,di,docs=b.events(test);ts=states(test);raw=te[:,2]!=b.EOS
    dc=np.bincount(di[raw],minlength=len(docs));N=int(raw.sum());draw=np.random.default_rng(97403).integers(0,len(docs),size=(2000,len(docs)))
    result=[];arrays={}
    for target in SCALES:
        rr,_=b.prefix(train,target);ev,_,_=b.events(rr);baseline=b.Base(ev);parts=baseline.parts(te);pool=l.pooled(ev)
        state=lock['scales'][str(target)];q,d=components(te,parts,pool,state['cal_config']['config'],state['expert'],codes)
        groups=groupings(te,parts,ts,state['hash_thresholds']);pp=[q]
        for name in NAMES[1:]:
            gate=state['gates'][name];eta=np.asarray(gate['eta'])[groups[name]]*gate['alpha'];pp.append(q+eta*d)
        pp=np.stack(pp);assert np.all(pp>0) and np.all(pp<=1+1e-14);arrays[str(target)]=pp;bb=-np.log2(pp)
        scores={name:dict(bpc=float(bb[i,raw].sum()/N),raw_bits=float(bb[i,raw].sum()),eos_bits=float(bb[i,~raw].sum())) for i,name in enumerate(NAMES)}
        db=np.stack([np.bincount(di[raw],weights=v[raw],minlength=len(docs)) for v in bb]);comp={}
        for other in ('STRONG','GLOBAL','FREQ','HASH'):
            diff=db[NAMES.index(other)]-db[2];gain=float(diff.sum()/N)
            boot=diff[draw].sum(1)/dc[draw].sum(1);lo,hi=np.quantile(boot,[.025,.975])
            comp[other]=dict(gain_bpc=gain,ci95=[float(lo),float(hi)],pass_gate=bool(gain>=.01 and lo>0))
        byrun={str(k):dict(chars=int((raw&(ts[0]==k)).sum()),run_vs_global_bits=float((bb[1]-bb[2])[raw&(ts[0]==k)].sum())) for k in range(5)}
        result.append(dict(target=target,actual_train_chars=state['actual_train_chars'],scores=scores,comparisons=comp,doc_raw_bits=db.tolist(),byrun=byrun))
    np.savez_compressed(HERE/'TEST_PROBABILITIES.npz',**arrays)
    assert sha(HERE/'MODEL_LOCK.json')==locked
    assert protected=={str(p):sha(p) for p in protection}
    write('RESULT.json',dict(status='COMPLETE_PROGRESS_GATE_CPU',scales=result,names=NAMES,test_raw_chars=N,
          test_eos_events=int((~raw).sum()),test_document_chars=dc.tolist(),test_documents=docs,bootstrap_seed=97403,
          bootstrap_repeats=2000,model_lock_sha256=locked,elapsed_internal_seconds=time.perf_counter()-t0))
    print(json.dumps(result[-1]['comparisons']),flush=True)
if __name__=='__main__':main()
