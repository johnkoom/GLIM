import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
import sys,time,json,hashlib,gc,math
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'output'
sys.path.append(str(ROOT/'_glim_bound_transform_20261021'))
from pipeline import load
from snapshots import SnapshotEngine
from records import document
from learning import PairFeatures,parameters,objective,predictions
from archive import write_document,read_document,pack,single

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024**2),b''):h.update(block)
    return h.hexdigest()

def write(path,data):
    with Path(path).open('x',encoding='utf-8') as f:json.dump(data,f,indent=2,allow_nan=False)

def book(c):return json.loads(Path(c['codec']).read_text(encoding='utf-8'))
def documents(c):return [json.loads(line) for line in Path(c['documents']).read_text(encoding='utf-8').splitlines()]

def canonicalize(records,engine,b):
    if engine.codec.kind=='GLIM':return
    cache={}
    def canonical(value):
        if value not in cache:
            c,v,t=engine.fields(value);cache[value]=b['native58'][c*588+v*28+t]
        return cache[value]
    for record in records:
        record['anchor']=canonical(record['anchor'])
        for donor in record['donors']:donor['anchor']=canonical(donor['anchor'])

def prepare_set(c,saved,selected,folder,kind):
    folder.mkdir(exist_ok=False);b=book(c);engine=SnapshotEngine(b,saved,kind);del saved;gc.collect()
    rows=[];manifest=[]
    for d in selected:
        values=engine.codec.encode(d['text']);records,constant,p0,diagnostic=document(engine,values)
        canonicalize(records,engine,b);path=folder/f'DOC_{d["pageid"]}.npz'
        write_document(path,records,constant,p0,diagnostic,d['pageid'])
        rows.append({'id':d['pageid'],'events':len(values),'frozen_bits':float(-np.log2(p0).sum()),**diagnostic})
        manifest.append({'file':path.name,'sha256':sha(path),'bytes':path.stat().st_size})
        del records,p0,values
    return {'documents':rows,'manifest':manifest,'groups':sum(r['groups'] for r in rows),'events':sum(r['events'] for r in rows)}

def meta(c,seed,index):
    ids=c['folds'][str(seed)][index];by_id={d['pageid']:d for d in documents(c)}
    saved=load(c['meta_priors'][f'{seed}_{index}']);folder=OUT/f'META_{seed}_{index}'
    result=prepare_set(c,saved,[by_id[i] for i in ids],folder,'GLIM')
    result.update({'held_ids':ids,'background_ids':[i for row in c['folds'][str(seed)] for i in row if i not in ids],'prior_sha256':sha(c['meta_priors'][f'{seed}_{index}'])})
    return result

def final(c):
    selected=[d for d in documents(c) if d['partition']!='TRAIN'];result={}
    for kind in ('GLIM','PACKED','INTEGER'):
        saved=load(c['final_prior']);result[kind]=prepare_set(c,saved,selected,OUT/f'DATA_{kind}',kind)
        del saved;gc.collect()
    return result

def specification(name):
    label,seed=name.rsplit('_',1);seed=int(seed)
    kind=label if label in ('NATIVE','SHUFFLE','FREE','NO_BIT') else 'NATIVE'
    mechanism={'CURRENT':'current','IDENTITY':'identity','POINT':'point_with_predictive_fallback'}.get(label,'full')
    return kind,mechanism,seed

def fit(c,name):
    folder=OUT/f'FIT_{name}';folder.mkdir(exist_ok=False)
    kind,mechanism,seed=specification(name);features=PairFeatures(book(c),kind,seed)
    files=[OUT/f'META_{seed}_{index}'/f'DOC_{identity}.npz' for index in range(4) for identity in c['folds'][str(seed)][index]]
    data=pack(files,features,mechanism);trace=[]
    def fn(theta):
        loss,gradient=objective(theta,data,c['ridge'])
        if not np.isfinite(gradient).all() or not math.isfinite(loss):raise ArithmeticError('NONFINITE_FIT')
        trace.append({'call':len(trace)+1,'loss':loss,'gradient_norm':float(np.linalg.norm(gradient))})
        return loss,gradient
    initial=np.zeros(parameters(data));initial[-1]=math.log(.05/.95)
    optimized=minimize(fn,initial,jac=True,method='L-BFGS-B',bounds=[(None,None)]*(len(initial)-1)+[(-25,math.log(19))],options={'maxiter':c['fit_iterations'],'maxfun':c['fit_evaluations'],'maxls':12,'maxcor':10,'ftol':1e-10,'gtol':1e-7})
    loss,gradient=fn(optimized.x);null=loss>=data['null_loss']
    model={'name':name,'kind':kind,'mechanism':mechanism,'seed':seed,'theta':optimized.x.tolist(),'lambda':0. if null else float(expit(optimized.x[-1])),'null':bool(null),'parameters':len(initial)}
    write(folder/'MODEL.json',model)
    return {'name':name,'null':bool(null),'lambda':model['lambda'],'parameters':len(initial),'events':data['events'],'groups':len(data['base']),'source_rows':len(data['pair_index']),'unique_pairs':data['F'].shape[0],'feature_nnz':data['F'].nnz,'null_loss':data['null_loss'],'final_penalized_loss':loss,'optimizer_success':bool(optimized.success),'optimizer_message':str(optimized.message),'iterations':int(optimized.nit),'gradient_calls':len(trace),'trace':trace,'model_sha256':sha(folder/'MODEL.json')}

def evaluate(c,name,codec):
    folder=OUT/f'EVAL_{name}_{codec}';folder.mkdir(exist_ok=False);model=None;features=None
    if name!='FROZEN':
        model=json.loads((OUT/f'FIT_{name}/MODEL.json').read_text(encoding='utf-8-sig'));features=PairFeatures(book(c),model['kind'],model['seed'])
    rows=[];probabilities=[]
    for d in documents(c):
        if d['partition']=='TRAIN':continue
        path=OUT/f'DATA_{codec}'/f'DOC_{d["pageid"]}.npz'
        mechanism='full' if model is None else model['mechanism'];record=read_document(path,mechanism);q=record['p0'].copy()
        if model is not None and not model['null'] and len(record['base']):
            data=single(record,features,mechanism);q[record['positions']]=predictions(np.asarray(model['theta']),data)
        assert np.all(q>0) and np.all(q<=1+1e-10)
        rows.append({'id':d['pageid'],'events':len(q),'bits':float(-np.log2(q).sum())});probabilities.extend(q)
    with (folder/'PROBABILITIES.npy').open('xb') as f:np.save(f,np.asarray(probabilities),allow_pickle=False)
    return {'name':name,'codec':codec,'rows':rows,'events':sum(r['events'] for r in rows),'bits':sum(r['bits'] for r in rows),'bpc':sum(r['bits'] for r in rows)/sum(r['events'] for r in rows),'probabilities_sha256':sha(folder/'PROBABILITIES.npy'),'scope':'quality replay after charged common exact snapshot preparation; evaluation time alone is not whole-LM cost'}

def main():
    started=time.perf_counter();phase=sys.argv[1]
    c=json.loads((HERE/'CONTRACT.json').read_text(encoding='utf-8-sig'));OUT.mkdir(exist_ok=True)
    if phase=='meta':
        seed,index=int(sys.argv[2]),int(sys.argv[3]);result=meta(c,seed,index);path=OUT/f'META_{seed}_{index}/RESULT.json'
    elif phase=='final':result=final(c);path=OUT/'FINAL_RESULT.json'
    elif phase=='fit':result=fit(c,sys.argv[2]);path=OUT/f'FIT_{sys.argv[2]}/RESULT.json'
    elif phase=='evaluate':result=evaluate(c,sys.argv[2],sys.argv[3]);path=OUT/f'EVAL_{sys.argv[2]}_{sys.argv[3]}/RESULT.json'
    else:raise ValueError(phase)
    result.update({'wall_seconds':time.perf_counter()-started,'cpu_self_seconds':time.process_time()});write(path,result)
    print(json.dumps({'phase':phase,'wall_seconds':result['wall_seconds']}))
if __name__=='__main__':main()
