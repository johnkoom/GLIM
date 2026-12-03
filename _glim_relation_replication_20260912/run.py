import gatecore as g
import json,time
from collections import Counter
from pathlib import Path
b=g.b;l=g.l;np=g.np;HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
SCALES=g.SCALES;NAMES=('STRONG','PARENT','CHILD_RUN','CHILD_HASH','CHILD_FREQ');ALPHAS=g.ALPHAS
write=g.write;sha=g.sha
def branches(ev,codes):
    mask=b.eligible(ev);e=ev[mask];out=np.zeros(len(ev),dtype=np.int64)
    out[mask]=2*((codes[e[:,0]-0xac00]>>10)&1)+((codes[e[:,1]-0xac00]>>15)&1)
    return out
def fit(ev,ss,baseline,thresholds,codes):
    parent=g.expert(ev,codes);mask=b.eligible(ev);parts=baseline.parts(ev)
    groups=g.groupings(ev,parts,ss,thresholds);branch=branches(ev,codes);children={}
    for name in ('RUN','HASH','FREQ'):
        state=4*groups[name]+branch
        counts=[Counter(map(int,ev[mask&(state==i),2])) for i in range(12)]
        children['CHILD_'+name]=dict(counts=[sorted(c.items()) for c in counts],totals=[sum(c.values()) for c in counts])
    return dict(parent=parent,children=children)
def component(ev,parts,ss,pool,cfg,model,codes,thresholds):
    bb=l.backoff(ev,parts,pool,cfg);q=l.probability(parts,bb,cfg)
    parent=b.expert(model['parent'],ev,codes,parts[0],parts[2]);pred=dict(PARENT=parent)
    groups=g.groupings(ev,parts,ss,thresholds);branch=branches(ev,codes);mask=b.eligible(ev)
    for name,mdl in model['children'].items():
        state=4*groups[name[6:]]+branch;cs=[dict(x) for x in mdl['counts']]
        cy=np.array([cs[int(s)].get(int(y),0) for s,y in zip(state[mask],ev[mask,2])])
        value=parts[2].copy();value[mask]=(cy+32*parent[mask])/(np.array(mdl['totals'])[state[mask]]+32)
        pred[name]=value
    d={name:cfg['beta']/(parts[4]+cfg['beta'])*(value-bb) for name,value in pred.items()}
    return q,d,groups['RUN']
def main():
    t0=time.perf_counter();protection=[ROOT/'glim_encoder.py',ROOT/'GLIM_DEFAULT_GOAL.md',ROOT/'_glim_progress_gate_20260910/RESULT.json',ROOT/'_glim_context_error_audit_20260909/RESULT.json']
    protected={str(p):sha(p) for p in protection}
    write('START.json',dict(protected=protected,code={n:sha(HERE/n) for n in ('run.py','gatecore.py','base.py','learner.py','CONTRACT.md')},manifest_sha256=sha(HERE/'MANIFEST.json')))
    train=b.rows(HERE/'TRAIN.jsonl');cal=b.rows(HERE/'CAL.jsonl');ce,_,_=b.events(cal);cs=g.states(cal)
    codes=np.array([int(b.encode_syllable(chr(0xac00+i)),2) for i in range(b.H)],dtype=np.uint64);codes.tofile(HERE/'TRUE58_CODEBOOK.bin')
    lock=dict(names=NAMES,scales={});common={}
    for target in SCALES:
        t=time.perf_counter();rr,n=b.prefix(train,target);ev,_,docs=b.events(rr);ss=g.states(rr);mask=b.eligible(ev)
        c=np.bincount(np.clip(ss[0][mask]-2,0,2),minlength=3)
        thresholds=[int(sum(map(int,c[:i]))*(1<<64)//int(c.sum())) for i in (1,2)]
        assert 0<thresholds[0]<thresholds[1]<(1<<64)
        folds,sides=l.folds(rr);cfg=l.choose_config([(f['val'],f['parts'],f['pool']) for f in folds]);buffers=[]
        for f,side in zip(folds,(0,1)):
            fr=[row for row in rr if sides[row['document_id']]!=side];vr=[row for row in rr if sides[row['document_id']]==side]
            mdl=fit(f['fit'],g.states(fr),f['base'],thresholds,codes)
            q,d,run=component(f['val'],f['parts'],g.states(vr),f['pool'],cfg['config'],mdl,codes,thresholds)
            buffers.append((q,d,run,b.eligible(f['val'])))
        gates={}
        for name in NAMES[1:]:
            losses=[[sum(b.bits_loss((q+eta*d[name])[hh&(run==k)]) for q,d,run,hh in buffers) for eta in b.LAMBDAS] for k in range(3)]
            gates[name]=dict(eta=[b.LAMBDAS[g.choose(x)] for x in losses],oof_bits_grid=losses)
        del folds,buffers
        baseline=b.Base(ev);pool=l.pooled(ev);mdl=fit(ev,ss,baseline,thresholds,codes);parts=baseline.parts(ce)
        cc=l.choose_config([(ce,parts,pool)]);q,d,run=component(ce,parts,cs,pool,cc['config'],mdl,codes,thresholds)
        for name in NAMES[1:]:
            eta=np.array(gates[name]['eta'])[run];losses=[b.bits_loss(q+alpha*eta*d[name]) for alpha in ALPHAS]
            gates[name].update(alpha=ALPHAS[g.choose(losses)],cal_bits_grid=losses)
        state=dict(actual_train_chars=n,train_events=len(ev),train_documents=docs,folds=sides,run_train_counts=c.tolist(),
                   hash_thresholds=thresholds,oof_config=cfg,cal_config=cc,model=mdl,gates=gates,fit_cal_seconds=time.perf_counter()-t)
        lock['scales'][str(target)]=state;common[str(target)]=dict(base=baseline.state(),pool=sorted(pool.items()))
        print(target,n,{name:(v['eta'],v['alpha']) for name,v in gates.items()},flush=True)
    write('COMMON_COUNTS.json',common);write('MODEL_LOCK.json',lock);locked=sha(HERE/'MODEL_LOCK.json');del common
    test=b.rows(HERE/'TEST.jsonl');te,di,docs=b.events(test);ts=g.states(test);raw=te[:,2]!=b.EOS;N=int(raw.sum())
    dc=np.bincount(di[raw],minlength=len(docs));draw=np.random.default_rng(97503).integers(0,len(docs),size=(2000,len(docs)))
    records=[];arrays={}
    for target in SCALES:
        rr,_=b.prefix(train,target);ev,_,_=b.events(rr);baseline=b.Base(ev);pool=l.pooled(ev);parts=baseline.parts(te);state=lock['scales'][str(target)]
        q,d,run=component(te,parts,ts,pool,state['cal_config']['config'],state['model'],codes,state['hash_thresholds']);pp=[q]
        for name in NAMES[1:]:
            gate=state['gates'][name];eta=np.array(gate['eta'])[run]*gate['alpha'];pp.append(q+eta*d[name])
        pp=np.stack(pp);assert np.all(pp>0) and np.all(pp<=1+1e-14);arrays[str(target)]=pp;bb=-np.log2(pp)
        scores={name:dict(bpc=float(bb[i,raw].sum()/N),raw_bits=float(bb[i,raw].sum()),eos_bits=float(bb[i,~raw].sum())) for i,name in enumerate(NAMES)}
        db=np.stack([np.bincount(di[raw],weights=v[raw],minlength=len(docs)) for v in bb]);comp={}
        for other in ('STRONG','PARENT','CHILD_HASH','CHILD_FREQ'):
            diff=db[NAMES.index(other)]-db[2];gain=float(diff.sum()/N);boot=diff[draw].sum(1)/dc[draw].sum(1);lo,hi=np.quantile(boot,[.025,.975])
            comp[other]=dict(gain_bpc=gain,ci95=[float(lo),float(hi)],pass_gate=bool(gain>=.01 and lo>0))
        diff=bb[1]-bb[2];byrun={str(k):dict(chars=int((raw&(ts[0]==k)).sum()),gain_bits=float(diff[raw&(ts[0]==k)].sum())) for k in range(5)}
        seen={str(k):dict(chars=int((raw&((parts[4]>0)==k)).sum()),gain_bits=float(diff[raw&((parts[4]>0)==k)].sum())) for k in (0,1)}
        records.append(dict(target=target,actual_train_chars=state['actual_train_chars'],scores=scores,comparisons=comp,doc_raw_bits=db.tolist(),byrun=byrun,context_seen=seen))
    np.savez_compressed(HERE/'TEST_PROBABILITIES.npz',**arrays)
    assert sha(HERE/'MODEL_LOCK.json')==locked and protected=={str(p):sha(p) for p in protection}
    write('RESULT.json',dict(status='COMPLETE_PROGRESS_RELATION_CPU',scales=records,names=NAMES,test_raw_chars=N,test_eos_events=int((~raw).sum()),
                            test_document_chars=dc.tolist(),test_documents=docs,bootstrap_seed=97503,bootstrap_repeats=2000,model_lock_sha256=locked,elapsed_internal_seconds=time.perf_counter()-t0))
    print(json.dumps(records[-1]['comparisons']),flush=True)
if __name__=='__main__':main()
