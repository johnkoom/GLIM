"""One integrated development campaign; no execution occurs on import."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
import sys,json,time,gzip,pickle,math,hashlib,importlib.util,gc
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from typed_edges import Features,compile_document,objective,EPS
from checkpoint import save,load,fixed_for
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'campaign_output'
ARMS=['NATIVE_FBF','SHUFFLE_FBF','FREE_FBF','NO_BIT_FBF','NATIVE_DIRECT','CACHE','UNTYPED_FBF','RANDOM_FBF']
sys.path.insert(0,str(ROOT/'_glim_sparse_belief_20261020'))
from belief import FrozenBelief

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):
    with Path(path).open('x',encoding='utf-8') as file:json.dump(value,file,indent=2,allow_nan=False)
def bundle(path,value):
    with Path(path).open('xb') as raw:
        with gzip.GzipFile(fileobj=raw,mode='wb',mtime=0,compresslevel=3) as file:pickle.dump(value,file,protocol=5)
def unbundle(path):
    with gzip.open(path,'rb') as file:return pickle.load(file)
def config():
    c=json.loads((HERE/'CONTRACT.json').read_text(encoding='utf-8'))
    lock=json.loads((HERE/'LOCK.json').read_text(encoding='utf-8'))
    assert sha(HERE/'CONTRACT.json')==lock['contract_sha256']
    assert all(sha(HERE/p)==h for p,h in c['sources'].items())
    assert all(sha(p)==h for p,h in c['inputs'].items())
    return c
def spec(arm):
    kind='SHUFFLE' if arm.startswith('SHUFFLE') else 'FREE' if arm.startswith('FREE') else 'NO_BIT' if arm.startswith('NO_BIT') else 'NATIVE'
    variant='UNTYPED' if arm.startswith('UNTYPED') else 'RANDOM' if arm.startswith('RANDOM') else 'CACHE' if arm=='CACHE' else 'DIRECT' if arm.endswith('DIRECT') else 'FBF'
    return kind,variant

def prepare(c):
    b=json.loads(Path(c['codec']).read_text(encoding='utf-8'))
    docs=[json.loads(line) for line in Path(c['documents']).read_text(encoding='utf-8').splitlines()]
    byid={d['pageid']:d for d in docs};alltrain={i for group in c['folds'] for i in group};train=[]
    for fold,held in enumerate(c['folds']):
        saved=unbundle(c['meta_priors'][fold]);background=alltrain-set(held);counts=Counter()
        for i in background:counts.update([*map(ord,byid[i]['text']),0x110000])
        actual,total=saved['parent']['U'][()]
        assert counts==actual and sum(counts.values())==total
        assert set(json.loads(Path(c['fold_manifests'][fold]).read_text(encoding='utf-8'))['background_ids'])==background
        engine=FrozenBelief(b,'GLIM',saved,'EXACT_ACTIVE')
        for i in held:
            d=byid[i];values=engine.codec.encode(d['text']);_,p0,_=engine.predict([(i,values)])
            assert len(p0)==len(d['text'])+1 and values[-1]==engine.codec.eos
            train.append({'id':i,'text':d['text'],'p0':np.asarray(p0),'fold':fold})
        del engine,saved;gc.collect()
    assert len(train)==128
    saved=unbundle(c['final_prior']);counts=Counter()
    for i in alltrain:counts.update([*map(ord,byid[i]['text']),0x110000])
    assert counts==saved['parent']['U'][()][0]
    engine=FrozenBelief(b,'GLIM',saved,'EXACT_ACTIVE');evaluation=[]
    for d in docs:
        if d['pageid'] in alltrain:continue
        assert d['partition']!='TRAIN'
        values=engine.codec.encode(d['text']);_,p0,_=engine.predict([(d['pageid'],values)])
        evaluation.append({'id':d['pageid'],'text':d['text'],'p0':np.asarray(p0)})
    assert len(evaluation)==88 and sum(len(d['p0']) for d in evaluation)==106147
    bundle(OUT/'TRAIN.pkl.gz',train);bundle(OUT/'EVAL.pkl.gz',evaluation)
    write(OUT/'PREPARE.json',{'train':len(train),'evaluation':len(evaluation),'events':106147})

def fit(c,arm):
    start=time.perf_counter();book=json.loads(Path(c['codec']).read_text(encoding='utf-8'));kind,variant=spec(arm)
    feature=Features(book,kind);docs=unbundle(OUT/'TRAIN.pkl.gz');data=[];total=0
    for doc in docs:
        d=compile_document(doc['text'],feature,variant!='CACHE');total+=len(doc['p0'])
        fixed=.5 if variant=='UNTYPED' else EPS+(1-2*EPS)*expit(d['F']@np.random.default_rng(1701).normal(0,.1,feature.width)) if variant=='RANDOM' else None
        data.append((d,doc['p0'],fixed))
    scalar=variant in ('CACHE','UNTYPED','RANDOM');calls=0;best_value=float('inf');best_x=None
    initial=np.array([-4.]) if scalar else np.r_[np.zeros(feature.width),-4.]
    def expand(x):return np.r_[np.zeros(feature.width),x[0]] if scalar else x
    def fun(x):
        nonlocal calls,best_value,best_x
        if calls>=40:raise RuntimeError('FUNCTION_EVALUATION_CAP')
        calls+=1
        full=expand(x);value=0.;grad=np.zeros_like(full)
        for d,p0,fixed in data:
            v,g,_=objective(full,d,p0,'DIRECT' if variant=='DIRECT' else 'CACHE' if variant=='CACHE' else 'FBF',fixed)
            value+=v*len(p0)/total;grad+=g*len(p0)/total
        if not scalar:
            value+=1e-5*float(np.mean(x[:-1]**2));grad[:-1]+=2e-5*x[:-1]/len(x[:-1])
        if value<best_value:best_value=value;best_x=x.copy()
        # Monotone progress journal; contains no held evaluation results.
        with (OUT/f'{arm}.progress.jsonl').open('a',encoding='utf-8') as file:
            file.write(json.dumps({'call':calls,'elapsed':time.perf_counter()-start})+'\n')
        return value,grad[-1:] if scalar else grad
    try:
        result=minimize(fun,initial,jac=True,method='L-BFGS-B',options={'maxiter':24,'maxfun':40,'maxls':20})
        iterations=int(result.nit);success=bool(result.success);message=str(result.message)
    except RuntimeError as error:
        if str(error)!='FUNCTION_EVALUATION_CAP':raise
        iterations=None;success=False;message=str(error)
    assert best_x is not None and np.isfinite(best_value)
    save(OUT/f'{arm}.npz',expand(best_x),book,kind,variant)
    write(OUT/f'{arm}.FIT.json',{'iterations':iterations,'calls':calls,'success':success,'message':message,'checkpoint_rule':'lowest evaluated training objective','elapsed':time.perf_counter()-start})

def evaluate(c,arm):
    book=json.loads(Path(c['codec']).read_text(encoding='utf-8'));theta,meta,random_theta=load(OUT/f'{arm}.npz',book)
    feature=Features(book,meta['kind']);variant=meta['variant'];rows=[];probabilities={}
    for doc in unbundle(OUT/'EVAL.pkl.gz'):
        d=compile_document(doc['text'],feature,variant!='CACHE')
        _,_,p=objective(theta,d,doc['p0'],'DIRECT' if variant=='DIRECT' else 'CACHE' if variant=='CACHE' else 'FBF',fixed_for(meta,random_theta,d),True)
        bits=math.fsum(-math.log2(x) for x in p);rows.append({'id':doc['id'],'events':len(p),'bits':bits})
        probabilities[doc['id']]=p
    bundle(OUT/f'{arm}.PRED.pkl.gz',probabilities);write(OUT/f'{arm}.EVAL.json',rows)

def audit(c):
    from raw_audit_helpers import reference_probabilities,dict_probability
    book=json.loads(Path(c['codec']).read_text(encoding='utf-8'));docs=unbundle(OUT/'EVAL.pkl.gz')
    saved=unbundle(c['final_prior']);errors={};original=[]
    for doc in docs:
        ref=reference_probabilities(book,saved,doc['id'],doc['text'])
        error=float(np.max(np.abs(ref-doc['p0'])));assert error<1e-12
        original.append(error)
    for arm in ARMS:
        theta,meta,random_theta=load(OUT/f'{arm}.npz',book);variant=meta['variant'];maximum=0.;biterror=0.;codecerror=0.
        predictions=unbundle(OUT/f'{arm}.PRED.pkl.gz')
        eval_rows=json.loads((OUT/f'{arm}.EVAL.json').read_text(encoding='utf-8'))
        assert [r['id'] for r in eval_rows]==[d['id'] for d in docs]
        assert set(predictions)=={d['id'] for d in docs}
        eval_byid={r['id']:r for r in eval_rows}
        for doc in docs:
            d=compile_document(doc['text'],Features(book,meta['kind']),variant!='CACHE')
            fixed=fixed_for(meta,random_theta,d)
            rho=np.broadcast_to(fixed,(len(d['u']),)) if fixed is not None else EPS+(1-2*EPS)*expit(d['F']@theta[:-1])
            ref=dict_probability(d,rho,theta[-1],doc['p0'],variant)
            p=predictions[doc['id']];maximum=max(maximum,float(np.max(np.abs(np.asarray(ref)-p))))
            reference_bits=math.fsum(-math.log2(x) for x in ref)
            assert len(p)==len(doc['text'])+1==eval_byid[doc['id']]['events']
            biterror=max(biterror,abs(reference_bits-math.fsum(-math.log2(x) for x in p)),abs(reference_bits-eval_byid[doc['id']]['bits']))
            for codec in ('PACKED','INTEGER'):
                alt=compile_document(doc['text'],Features(book,meta['kind'],codec),variant!='CACHE')
                _,_,ap=objective(theta,alt,doc['p0'],'DIRECT' if variant=='DIRECT' else 'CACHE' if variant=='CACHE' else 'FBF',fixed_for(meta,random_theta,alt),True)
                codecerror=max(codecerror,float(np.max(np.abs(np.asarray(ap)-p))))
        assert maximum<1e-12 and biterror<1e-8 and codecerror<1e-12
        errors[arm]={'independent_prediction_error':maximum,'raw_bits_error':biterror,'codec_error':codecerror}
        write(OUT/f'{arm}.AUDIT.json',errors[arm])
    write(OUT/'AUDIT.json',{'status':'PASS','prior_max_error':max(original),'arms':errors})

def report(c):
    assert json.loads((OUT/'AUDIT.json').read_text())['status']=='PASS'
    docs=unbundle(OUT/'EVAL.pkl.gz');events=np.asarray([len(d['p0']) for d in docs])
    scores={'BASE':np.asarray([float(-np.log2(d['p0']).sum()) for d in docs])}
    for arm in ARMS:
        rows=json.loads((OUT/f'{arm}.EVAL.json').read_text());assert [r['id'] for r in rows]==[d['id'] for d in docs]
        scores[arm]=np.asarray([r['bits'] for r in rows])
    draws=np.random.default_rng(2026102201).integers(0,len(docs),(5000,len(docs)));comparisons={}
    for name,bits in scores.items():
        if name=='NATIVE_FBF':continue
        delta=bits-scores['NATIVE_FBF'];boot=delta[draws].sum(1)/events[draws].sum(1)
        point=float(delta.sum()/events.sum());low=float(np.quantile(boot,.05/8))
        comparisons[name]={'improvement':point,'simultaneous_lower':low,'pass':bool(point>=.02 and low>0)}
    passed=all(v['pass'] for v in comparisons.values())
    result={'verdict':'DEVELOPMENT_SIGNAL_REQUIRES_UNSEEN_CONFIRMATION' if passed else 'NO_GAIN_IN_REGISTERED_DEVELOPMENT_SCOPE',
            'bpc':{k:float(v.sum()/events.sum()) for k,v in scores.items()},'comparisons':comparisons,'unseen_confirmation':False,'breakthrough':False}
    write(OUT/'RESULT.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':
    c=config();phase=sys.argv[1]
    if phase=='prepare':prepare(c)
    elif phase=='fit':fit(c,sys.argv[2])
    elif phase=='evaluate':evaluate(c,sys.argv[2])
    elif phase=='audit':audit(c)
    elif phase=='report':report(c)
