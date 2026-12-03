import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import sys,json,gzip,pickle,time,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
from typed_edges import Features,compile_document,objective,cache_objective,read
from checkpoint import save,load,fixed_for
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'_glim_sparse_belief_20261020'))
from belief import FrozenBelief
start=time.perf_counter();cpu=time.process_time()
out=HERE/'resource_output';out.mkdir(exist_ok=False)
c=json.loads((ROOT/'_glim_distribution_memory_20261021/CONTRACT.json').read_text(encoding='utf-8'))
book=json.loads(Path(c['codec']).read_text(encoding='utf-8'))
docs=[json.loads(line) for line in Path(c['documents']).read_text(encoding='utf-8').splitlines()]
ids={i for fold in c['folds']['1103'] for i in fold}
docs=[d for d in docs if d['pageid'] in ids]
assert len(docs)==128 and all(d['partition']=='TRAIN' for d in docs)
ordered=sorted(docs,key=lambda d:(len(d['text']),d['pageid']))
selected={ordered[i]['pageid']:ordered[i] for i in (len(docs)//2,int(.9*(len(docs)-1)),len(docs)-1)}
inventory=[]
for doc in docs:
    values=[-1,-1]+list(doc['text'])+[-2]
    inventory.append({'id':doc['pageid'],'characters':len(doc['text']),
                      'edges':len({tuple(values[t-2:t+1]) for t in range(2,len(values))})})
(out/'INPUT_SELECTION.json').write_text(json.dumps({'inventory':inventory,'selected':list(selected),
    'documents_sha256':hashlib.sha256(Path(c['documents']).read_bytes()).hexdigest()},indent=2),encoding='utf-8')
results=[]
for identity,doc in selected.items():
    fold=next(k for k,group in enumerate(c['folds']['1103']) if identity in group)
    prior=Path(c['meta_priors'][f'1103_{fold}'])
    with gzip.open(prior,'rb') as file:saved=pickle.load(file)
    engine=FrozenBelief(book,'GLIM',saved,'EXACT_ACTIVE')
    feature=Features(book);d=compile_document(doc['text'],feature)
    t=time.perf_counter();_,p0,_=engine.predict([(identity,d['values'])]);base_time=time.perf_counter()-t
    row={'id':identity,'events':len(p0),'edges':len(d['u']),'fold_exclusion':fold,'prior_sha256':hashlib.sha256(prior.read_bytes()).hexdigest(),'base_seconds':base_time,'arms':{}}
    for kind in ('NATIVE','FREE'):
        t=time.perf_counter();f=Features(book,kind);data=compile_document(doc['text'],f)
        prepare=time.perf_counter()-t
        theta=np.random.default_rng(1701).normal(0,.03,f.width+1);theta[-1]=-2
        t=time.perf_counter();loss,g,_=objective(theta,data,p0);elapsed=time.perf_counter()-t
        assert np.isfinite(loss) and np.all(np.isfinite(g))
        row['arms'][kind]={'prepare_seconds':prepare,'loss_gradient_seconds':elapsed,
                          'csr_bytes':sum(a.nbytes for a in (data['F'].data,data['F'].indices,data['F'].indptr))}
    t=time.perf_counter();_,_,ps=cache_objective(-2,d,p0,True);row['cache_seconds']=time.perf_counter()-t
    n=np.zeros(len(d['u']));maxerr=0.;lam=1/(1+np.exp(2))
    for t,(u,y,e) in enumerate(zip(d['query'],d['targets'],d['writes'])):
        old=read(n,np.full(len(n),.5),d,u,y,'CACHE')
        expected=p0[t] if old is None else (1-lam)*p0[t]+lam*old[0][y]
        maxerr=max(maxerr,abs(expected-ps[t]));n[e]+=1
    assert maxerr<1e-12;row['cache_reference_error']=maxerr
    results.append(row)
    (out/'PROGRESS.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    del saved,engine
# Persist a general rule, then use it on a different document without saved edges.
checkpoint_results={}
for kind in ('NATIVE','SHUFFLE','FREE','NO_BIT'):
    f=Features(book,kind);theta=np.zeros(f.width+1);theta[-1]=-2
    for variant in ('FBF','UNTYPED','RANDOM'):
        path=out/f'{kind}_{variant}.npz';save(path,theta,book,kind,variant)
        restored,meta,random_theta=load(path,book)
        assert np.array_equal(theta,restored)
        d=compile_document('힣나 다가! A',f);p0=np.full(len(d['values']),1/1112065.)
        fixed=fixed_for(meta,random_theta,d)
        _,_,ps=objective(restored,d,p0,fixed=fixed,trace=True)
        assert all(0<p<=1 for p in ps)
        checkpoint_results[f'{kind}_{variant}']=path.stat().st_size
result={'status':'RESOURCE_REHEARSAL_PASS','rows':results,'checkpoint_bytes':checkpoint_results,
        'wall_seconds':time.perf_counter()-start,'cpu_seconds':time.process_time()-cpu,
        'natural_fit_count':0,'quality_scores_disclosed':False,'independent_prior_audit':False}
(out/'RESULT.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))
