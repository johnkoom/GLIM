import sys,json,hashlib,time
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
SRC=ROOT/'_glim_relation_replication_20260912';sys.path.insert(0,str(SRC))
import run as m
b=m.b;g=m.g;np=m.np
BUNDLES=['_glim_progress_relation_20260910','_glim_relation_replication_20260912']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf8'))
def write(n,x):
    with (HERE/n).open('x',encoding='utf8') as f:json.dump(x,f,ensure_ascii=False,indent=2)
def optimize(q,d,run,mask):
    eta=[];diagnostic=[]
    for k in range(3):
        ix=mask&(run==k);qq=q[ix];dd=d[ix]
        def derivative(t):return float(-np.sum(dd/(qq+t*dd)))
        first,last=derivative(0.),derivative(1.)
        if first>=0:value=0.;kind='LEFT'
        elif last<=0:value=1.;kind='RIGHT'
        else:
            lo,hi=0.,1.
            for _ in range(80):
                mid=(lo+hi)/2
                if derivative(mid)<0:lo=mid
                else:hi=mid
            value=(lo+hi)/2;kind='INTERIOR'
        eta.append(value);diagnostic.append(dict(kind=kind,n=int(ix.sum()),derivative0=first,derivative1=last,derivative_at_eta=derivative(value)))
    return eta,diagnostic
def stats(q,d,run,eta,raw):
    pp=q+np.array(eta)[run]*d;assert np.all(pp>0)
    bits=-np.log2(pp)
    return dict(bpc=float(bits[raw].sum()/int(raw.sum())),raw_bits=float(bits[raw].sum()),eos_bits=float(bits[~raw].sum()))
def main():
    started=time.perf_counter();protected={}
    for folder in BUNDLES:
        for name in ('TRAIN.jsonl','CAL.jsonl','TEST.jsonl','MODEL_LOCK.json','RESULT.json','TEST_PROBABILITIES.npz','TRUE58_CODEBOOK.bin','run.py'):
            p=ROOT/folder/name;protected[str(p)]=sha(p)
    write('START.json',dict(protected=protected,contract_sha256=sha(HERE/'CONTRACT.md'),code_sha256=sha(HERE/'diagnose.py')))
    arrays={};result=[];maxerr=0.
    for j,folder in enumerate(BUNDLES):
        src=ROOT/folder;lk=load(src/'MODEL_LOCK.json');r=load(src/'RESULT.json');state=lk['scales']['65536']
        train=b.rows(src/'TRAIN.jsonl');rr,n=b.prefix(train,65536);ev,_,_=b.events(rr);baseline=b.Base(ev);pool=m.l.pooled(ev);codes=np.fromfile(src/'TRUE58_CODEBOOK.bin',dtype=np.uint64)
        buffers={};out=dict(bundle=folder,actual_train_chars=n,oof_config=state['oof_config']['config'],final_config=state['cal_config']['config'],models={})
        for split in ('CAL','TEST'):
            rows=b.rows(src/(split+'.jsonl'));ee,_,_=b.events(rows);ss=g.states(rows);pp=baseline.parts(ee)
            q,d,run=m.component(ee,pp,ss,pool,state['cal_config']['config'],state['model'],codes,state['hash_thresholds']);raw=ee[:,2]!=b.EOS;hh=b.eligible(ee)
            buffers[split]=(q,d,run,raw,hh)
            arrays[f'{j}_{split}_q']=q;arrays[f'{j}_{split}_run']=run;arrays[f'{j}_{split}_raw']=raw;arrays[f'{j}_{split}_hh']=hh
            for name in ('PARENT','CHILD_RUN'):arrays[f'{j}_{split}_{name}_d']=d[name]
        original=np.load(src/'TEST_PROBABILITIES.npz')['65536'];q,dd,run,raw,hh=buffers['TEST']
        for name in ('PARENT','CHILD_RUN'):
            gate=state['gates'][name];lockedeta=[x*gate['alpha'] for x in gate['eta']]
            actual=q+np.array(lockedeta)[run]*dd[name];maxerr=max(maxerr,float(np.max(np.abs(actual-original[r['names'].index(name)]))))
            record=dict(locked_eta=lockedeta,locked=stats(q,dd[name],run,lockedeta,raw),optimized={})
            for split,mode in (('CAL','ALL'),('TEST','ALL'),('TEST','RAW')):
                qq,d,rrun,rraw,hhh=buffers[split];mask=hhh if mode=='ALL' else hhh&rraw
                eta,kkt=optimize(qq,d[name],rrun,mask)
                evaluated=stats(q,dd[name],run,eta,raw)
                record['optimized'][split+'_'+mode]=dict(eta=eta,kkt=kkt,evaluated_on_test=evaluated)
            out['models'][name]=record
        p=out['models']['PARENT'];c=out['models']['CHILD_RUN']
        out['summary']=dict(locked_gain_bpc=p['locked']['bpc']-c['locked']['bpc'],
            child_cal_tuned_gain_vs_locked_parent=p['locked']['bpc']-c['optimized']['CAL_ALL']['evaluated_on_test']['bpc'],
            both_cal_tuned_gain=p['optimized']['CAL_ALL']['evaluated_on_test']['bpc']-c['optimized']['CAL_ALL']['evaluated_on_test']['bpc'],
            oracle_child_gain_vs_locked_parent=p['locked']['bpc']-c['optimized']['TEST_RAW']['evaluated_on_test']['bpc'],
            both_oracle_gain=p['optimized']['TEST_RAW']['evaluated_on_test']['bpc']-c['optimized']['TEST_RAW']['evaluated_on_test']['bpc'])
        result.append(out);print(folder,json.dumps(out['summary']),flush=True)
    assert maxerr<1e-12 and protected=={p:sha(Path(p)) for p in protected}
    np.savez_compressed(HERE/'COMPONENTS.npz',**arrays)
    write('RESULT.json',dict(status='COMPLETE_POSTHOC_GATE_CAPACITY',records=result,max_original_probability_error=maxerr,seconds=time.perf_counter()-started,stage2_percent=83,adopted_new_model=False))
if __name__=='__main__':main()
