import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import sys,json,gzip,pickle,time,math,importlib.util,gc
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from scipy.special import expit
from typed_edges import Features,compile_document,objective,EPS
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'_glim_sparse_belief_20261020'))
from belief import FrozenBelief
from check_v2 import dense_reference
oldpath=ROOT/'_glim_field_credit_campaign_20261014/case.py'
sys.path.insert(0,str(oldpath.parent))
spec=importlib.util.spec_from_file_location('raw_reference_case',oldpath)
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
start=time.perf_counter();cpu=time.process_time()
c=json.loads((ROOT/'_glim_distribution_memory_20261021/CONTRACT.json').read_text(encoding='utf-8'))
book=json.loads(Path(c['codec']).read_text(encoding='utf-8'))
docs={d['pageid']:d for d in map(json.loads,Path(c['documents']).read_text(encoding='utf-8').splitlines())}
chosen=json.loads((HERE/'resource_output/INPUT_SELECTION.json').read_text(encoding='utf-8'))['selected']
all_train={i for fold in c['folds']['1103'] for i in fold};rows=[];exclusions=[]
out=HERE/'raw_audit_output';out.mkdir(exist_ok=False)

def dict_read(counts,rhos,query,target):
    ra=Counter();ca=Counter();rb=Counter();global_counts=Counter();a={};b={}
    for (u,v),n in counts.items():
        a[u,v]=n*rhos[u,v];b[u,v]=n*(1-rhos[u,v])
        ra[u]+=a[u,v];ca[v]+=a[u,v];rb[u]+=b[u,v];global_counts[v]+=n
    alpha=Counter()
    if ra[query]:
        for (u,v),weight in a.items():
            if u==query:alpha[v]+=weight/ra[query]
    else:
        total=sum(global_counts.values())
        for v,n in global_counts.items():alpha[v]=n/total
    beta=Counter()
    for (u,v),weight in a.items():beta[u]+=alpha[v]*weight/ca[v]
    return math.fsum(beta[u]*weight/rb[u] for (u,v),weight in b.items() if v==target)

for fold,held in enumerate(c['folds']['1103']):
    with gzip.open(c['meta_priors'][f'1103_{fold}'],'rb') as file:saved=pickle.load(file)
    assert len(held)==32 and set(held).issubset(all_train)
    background=all_train-set(held);counts=Counter()
    for i in background:counts.update([*map(ord,docs[i]['text']),0x110000])
    actual,total=saved['parent']['U'][()]
    assert counts==actual and sum(counts.values())==total
    resultpath=ROOT/f'_glim_bound_transform_20261021/output/FOLD_1103_{fold}/RESULT.json'
    manifest=json.loads(resultpath.read_text(encoding='utf-8'))
    assert set(manifest['background_ids'])==background
    exclusions.append({'fold':fold,'held':len(held),'background':len(background),'unigram_match':True})
    for identity in chosen:
        if identity not in held:continue
        doc=docs[identity];text=doc['text'];feature=Features(book);d=compile_document(text,feature)
        assert len(d['values'])==len(text)+1 and d['values'][-1]==feature.codec.eos
        raw=[(identity,[*map(ord,text),0x110000])]
        prepared=old.records(raw,saved['parent'],saved['relations'],old.DirectCodec(book,'JAMO'),old.namespace(book,'JAMO'))
        compiled=old.compile_set(prepared,'JAMO','SPARSE',book,old.FieldPlan(book))
        ref,_,_=dense_reference(compiled,np.asarray(saved['theta']),0)
        engine=FrozenBelief(book,'GLIM',saved,'EXACT_ACTIVE')
        _,p0,_=engine.predict([(identity,d['values'])])
        error=float(np.max(np.abs(np.asarray(ref)-p0)));assert error<1e-12
        theta=np.random.default_rng(20261022).normal(0,.03,feature.width+1);theta[-1]=-2
        _,_,pred=objective(theta,d,p0,trace=True)
        rho=EPS+(1-2*EPS)*expit(d['F']@theta[:-1])
        rhos={(int(u),int(v)):float(r) for u,v,r in zip(d['u'],d['v'],rho)}
        prefix=Counter();maximum=0.;lam=float(expit(theta[-1]));bits=[]
        for t,(u,v) in enumerate(zip(d['query'],d['targets'])):
            q=dict_read(prefix,rhos,u,v) if prefix else None
            p=ref[t] if q is None else (1-lam)*ref[t]+lam*q
            maximum=max(maximum,abs(p-pred[t]));bits.append(-math.log2(p));prefix[u,v]+=1
        assert maximum<1e-12
        biterror=abs(math.fsum(bits)-float(-np.log2(pred).sum()));assert biterror<1e-8
        # Reusing a prior instance must reset the per-document recurrent state.
        assert np.max(np.abs(np.asarray(engine.predict([(identity,d['values'])])[1])-p0))<1e-12
        rows.append({'id':identity,'events':len(p0),'prior_error':error,'final_probability_error':maximum,'total_bits_error':biterror})
        (out/'PROGRESS.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
        del prepared,compiled,engine;gc.collect()
result={'status':'SCOPED_RAW_AUDIT_PASS','exclusions':exclusions,'rows':rows,'fits':0,
        'quality_scores_disclosed':False,'wall_seconds':time.perf_counter()-start,'cpu_seconds':time.process_time()-cpu,
        'independent_retraining':False,'feature_extraction_independent':False}
(out/'RESULT.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))
