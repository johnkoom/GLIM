import sys,json,time,math,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'_glim_relation_replication_20260912'))
import audit as ref
z=ref.z;r=ref.r;np=ref.np
def load(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def golden(q,d):
    def loss(t):return float(-np.log2(q+t*d).sum())
    lo,hi=0.,1.;ratio=(math.sqrt(5)-1)/2
    x=hi-ratio*(hi-lo);y=lo+ratio*(hi-lo);fx=loss(x);fy=loss(y)
    for _ in range(72):
        if fx>fy:
            lo=x;x=y;fx=fy;y=lo+ratio*(hi-lo);fy=loss(y)
        else:
            hi=y;y=x;fy=fx;x=hi-ratio*(hi-lo);fx=loss(x)
    candidates=[0.,(lo+hi)/2,1.]
    return min(candidates,key=loss)
def main():
    t=time.perf_counter();records=load(HERE/'RESULT.json')['records'];arrays=np.load(HERE/'COMPONENTS.npz')
    maxprob=maxbits=maxobj=0.;checks=roots=0
    for j,out in enumerate(records):
        src=ROOT/out['bundle'];state=load(src/'MODEL_LOCK.json')['scales']['65536'];cfg=state['cal_config']['config']
        rr,n=r.prefix([json.loads(x) for x in (src/'TRAIN.jsonl').read_text(encoding='utf8').splitlines()],65536)
        ev=r.events(rr);f=ref.fit(ev,z.inputstates(rr),state['hash_thresholds']);allbuffers={}
        for split in ('CAL','TEST'):
            rows=[json.loads(x) for x in (src/(split+'.jsonl')).read_text(encoding='utf8').splitlines()]
            events=r.events(rows);ss=z.inputstates(rows);p,ex=ref.parts(f,events,ss)
            q=z.prob(p,cfg);raw=np.array([x[2]!=r.EOS for x in events]);hh=p[6]>0;run=np.array([max(0,min(2,x[0]-2)) for x in ss]);dd={}
            maxprob=max(maxprob,float(np.max(np.abs(q-arrays[f'{j}_{split}_q']))));assert np.array_equal(raw,arrays[f'{j}_{split}_raw']) and np.array_equal(hh,arrays[f'{j}_{split}_hh']) and np.array_equal(run,arrays[f'{j}_{split}_run'])
            for name in ('PARENT','CHILD_RUN'):
                dd[name]=cfg['beta']*(ex[name]-z.back(p,cfg))/(p[3]+cfg['beta'])
                maxprob=max(maxprob,float(np.max(np.abs(dd[name]-arrays[f'{j}_{split}_{name}_d']))));checks+=len(q)
                eta=np.array(out['models'][name]['locked_eta'])[run]
                locked=ref.prob(p,ex,cfg,name,eta)
                if split=='TEST':
                    score=out['models'][name]['locked'];maxbits=max(maxbits,abs(float(-np.log2(locked[raw]).sum())-score['raw_bits']),abs(float(-np.log2(locked[~raw]).sum())-score['eos_bits']))
                else:
                    original=state['gates'][name];idx=z.ALPHAS.index(original['alpha'])
                    maxbits=max(maxbits,abs(float(-np.log2(locked).sum())-original['cal_bits_grid'][idx]))
            allbuffers[split]=(q,dd,run,raw,hh,p,ex)
        for name in ('PARENT','CHILD_RUN'):
            for label in ('CAL_ALL','TEST_ALL','TEST_RAW'):
                split,mode=label.split('_');q,d,run,raw,hh,p,ex=allbuffers[split];mask=hh if mode=='ALL' else hh&raw
                expected=out['models'][name]['optimized'][label];etas=[]
                for k in range(3):
                    ix=mask&(run==k);qq=q[ix];diff=d[name][ix];eta=golden(qq,diff);etas.append(eta);other=expected['eta'][k]
                    obj=float(-np.log2(qq+eta*diff).sum());obj_other=float(-np.log2(qq+other*diff).sum())
                    maxobj=max(maxobj,abs(obj-obj_other));roots+=1
                    der=float(-np.sum(diff/(qq+other*diff)));second=float(np.sum((diff/(qq+other*diff))**2));assert second>=0
                    if other==0:assert der>=-1e-8
                    elif other==1:assert der<=1e-8
                    else:assert abs(der)<1e-7
                tq,td,tr,raw,hh,tp,tex=allbuffers['TEST'];ps=ref.prob(tp,tex,cfg,name,np.array(expected['eta'])[tr]);bs=-np.log2(ps)
                score=expected['evaluated_on_test'];maxbits=max(maxbits,abs(float(bs[raw].sum())-score['raw_bits']),abs(float(bs[~raw].sum())-score['eos_bits']))
        print(out['bundle'],'independent optimum PASS',flush=True)
    assert maxprob<1e-12 and maxbits<1e-7 and maxobj<1e-7
    assert all(sha(Path(p))==v for p,v in load(HERE/'START.json')['protected'].items())
    result=dict(status='PASS',independent_counter_probability_components=checks,independent_golden_optima=roots,max_component_error=maxprob,
                max_score_bits_error=maxbits,max_minimum_bits_error=maxobj,convex_first_second_derivative_checks=True,source_unchanged=True,seconds=time.perf_counter()-t)
    with (HERE/'INDEPENDENT_AUDIT.json').open('x',encoding='utf8') as f:json.dump(result,f,indent=2)
    print(json.dumps(result))
if __name__=='__main__':main()
