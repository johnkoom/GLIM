import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import sys,time,json,hashlib,math,gc
from pathlib import Path
START=time.perf_counter()
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from programs import COPY,discover,Language,matrix,objective
from pipeline import load,save,learn_prior,traces,words,examples,filtered_groups,write_shard,read_shard,evaluate_trace
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'output'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(path,value):
    with Path(path).open('x',encoding='utf-8') as f:json.dump(value,f,indent=2,allow_nan=False)
def source(c):return [json.loads(s) for s in Path(c['documents']).read_text(encoding='utf-8').splitlines()]
def book(c):return json.loads(Path(c['codec']).read_text(encoding='utf-8'))
def fold(c,seed,index):
    documents={d['pageid']:d for d in source(c)};held_ids=c['folds'][str(seed)][index]
    held=[documents[i] for i in held_ids];background=[documents[i] for row in c['folds'][str(seed)] for i in row if i not in held_ids]
    assert len(background)==96 and len(held)==32 and not set(held_ids)&{d['pageid'] for d in background}
    folder=OUT/f'FOLD_{seed}_{index}';folder.mkdir(exist_ok=False);b=book(c)
    prior,fit=learn_prior(background,b,c['prior_fit_soft_seconds']);save(folder/'PRIOR.pkl.gz',prior)
    from belief import FrozenBelief
    codec=FrozenBelief.__init__.__globals__['Codec']('GLIM',b)
    discovery_input=[(d['pageid'],words({'values':codec.encode(d['text'])})) for d in background]
    catalogue,discovery=discover(discovery_input);save(folder/'CATALOGUE.pkl.gz',catalogue)
    trace,diagnostic=traces(prior,b,held);save(folder/'TRACES.pkl.gz',trace)
    for item in trace:save(folder/f'DOC_{item["id"]}.pkl.gz',examples(item,catalogue))
    write(folder/'RESULT.json',{'background_ids':[d['pageid'] for d in background],'held_ids':held_ids,'prior_fit':fit,'discovery':discovery,'held_events':sum(len(t['values']) for t in trace),'prior_sha256':sha(folder/'PRIOR.pkl.gz'),'catalogue_sha256':sha(folder/'CATALOGUE.pkl.gz'),'cpu_self_seconds':time.process_time(),'wall_seconds':time.perf_counter()-START})

def final_prepare(c):
    documents=source(c);training=[d for d in documents if d['partition']=='TRAIN'];evaluation=[d for d in documents if d['partition']!='TRAIN'];b=book(c)
    from belief import FrozenBelief
    codec=FrozenBelief.__init__.__globals__['Codec']('GLIM',b)
    catalogue,discovery=discover([(d['pageid'],words({'values':codec.encode(d['text'])})) for d in training])
    save(OUT/'FINAL_CATALOGUE.pkl.gz',catalogue)
    if not catalogue:
        write(OUT/'INPUT_FAILURE.json',{'status':'NO_SUPPORTED_NONCOPY_RULE','discovery':discovery});raise RuntimeError('INPUT_NO_TRANSFORMATION_OPPORTUNITY')
    saved=load(c['final_prior']);trace,diagnostic=traces(saved,b,evaluation)
    save(OUT/'EVALUATION_TRACES.pkl.gz',trace)
    rule_keys={COPY,*catalogue.keys()}
    for seed in c['seeds']:
        for index in range(4):rule_keys.update(load(OUT/f'FOLD_{seed}_{index}/CATALOGUE.pkl.gz'))
    rule_ids={key:i for i,key in enumerate(sorted(rule_keys))};assert COPY in rule_ids
    save(OUT/'RULE_IDS.pkl.gz',rule_ids)
    write(OUT/'FINAL_PREPARE.json',{'evaluation_documents':len(trace),'evaluation_events':sum(len(t['values']) for t in trace),'catalogue':discovery,'rule_ids':len(rule_ids),'cpu_self_seconds':time.process_time(),'wall_seconds':time.perf_counter()-START,'diagnostic':diagnostic})

def fit(c,kind,seed):
    name=f'{kind}_{seed}';folder=OUT/name;folder.mkdir(exist_ok=False)
    scratch=OUT/f'SCRATCH_{name}';scratch.mkdir(exist_ok=False)
    language=Language(book(c),kind,seed,load(OUT/'RULE_IDS.pkl.gz'));files=[];total_events=0;null_bits=0.;scratch_manifest=[]
    for index,ids in enumerate(c['folds'][str(seed)]):
        for identity in ids:
            record=load(OUT/f'FOLD_{seed}_{index}/DOC_{identity}.pkl.gz');groups,constant=filtered_groups(record,kind=='CACHE_FREE')
            data=matrix(groups,language,record['events'],constant);path=scratch/f'DOC_{identity}.npz';write_shard(path,data)
            files.append((path,record['events']));total_events+=record['events'];null_bits+=record['frozen_bits']
            scratch_manifest.append({'file':path.name,'sha256':sha(path),'bytes':path.stat().st_size,'rows':data['X'].shape[0],'nonzeros':data['X'].nnz})
            del data,record,groups
    gc.collect();calls=[]
    def fn(theta):
        loss=0.;gradient=np.zeros_like(theta)
        for path,n in files:
            data=read_shard(path);value,g=objective(theta,data,c['ridge']);fraction=n/total_events
            loss+=fraction*value;gradient+=fraction*g
            del data
        if not math.isfinite(loss) or not np.isfinite(gradient).all():raise ArithmeticError('NONFINITE_OBJECTIVE')
        calls.append({'call':len(calls)+1,'loss':loss,'gradient_norm':float(np.linalg.norm(gradient))})
        return loss,gradient
    initial=np.zeros(language.parameters+1);initial[-1]=math.log(.05/.95)
    result=minimize(fn,initial,jac=True,method='L-BFGS-B',bounds=[(None,None)]*language.parameters+[(-25.,math.log(.95/.05))],options={'maxiter':c['fit_iterations'],'maxfun':c['fit_evaluations'],'maxls':12,'ftol':1e-10,'gtol':1e-7,'maxcor':10})
    final_loss,final_gradient=fn(result.x);null_loss=null_bits/total_events
    null=final_loss>=null_loss
    model={'kind':kind,'seed':seed,'theta':result.x,'lambda':0. if null else float(expit(result.x[-1])),'null':bool(null),'rule_ids':language.rule_ids,'parameters':language.parameters,'training_events':total_events}
    save(folder/'MODEL.pkl.gz',model)
    write(folder/'SHARD_MANIFEST.json',scratch_manifest)
    # Only this process's explicitly created scratch files are removed; models and raw examples remain.
    assert scratch.resolve().parent==OUT.resolve() and scratch.name==f'SCRATCH_{name}'
    for path,n in files:
        assert path.resolve().parent==scratch.resolve() and path.suffix=='.npz';path.unlink()
    scratch.rmdir()
    write(folder/'FIT.json',{'null':bool(null),'lambda':model['lambda'],'parameters':language.parameters,'events':total_events,'null_loss':null_loss,'final_penalized_loss':final_loss,'optimizer_success':bool(result.success),'optimizer_message':str(result.message),'iterations':int(result.nit),'gradient_calls':len(calls),'trace':calls,'scratch_bytes':sum(r['bytes'] for r in scratch_manifest),'model_sha256':sha(folder/'MODEL.pkl.gz'),'cpu_self_seconds':time.process_time(),'wall_seconds':time.perf_counter()-START})

def evaluate(c,name,input_kind):
    folder=OUT/f'EVAL_{name}_{input_kind}';folder.mkdir(exist_ok=False);b=book(c)
    trace=load(OUT/'EVALUATION_TRACES.pkl.gz');catalogue=load(OUT/'FINAL_CATALOGUE.pkl.gz')
    raw={d['pageid']:d for d in source(c) if d['partition']!='TRAIN'}
    from belief import FrozenBelief
    Codec=FrozenBelief.__init__.__globals__['Codec'];codec=Codec(input_kind,b)
    fragments=[[(v>>shift)&((1<<width)-1) for v in [b['native58'][i] for i in indices]] for (shift,width),indices in zip(((37,21),(23,14),(0,23)),([i*588 for i in range(19)],[i*28 for i in range(21)],range(28)))]
    if name!='FROZEN':model=load(OUT/name/'MODEL.pkl.gz');language=Language(b,model['kind'],model['seed'],model['rule_ids']);save(folder/'DEPLOY.pkl.gz',model);model=load(folder/'DEPLOY.pkl.gz')
    rows=[];probabilities=[];diagnostics=[]
    for item in trace:
        input_values=codec.encode(raw[item['id']]['text']);canonical=[]
        for y in input_values:
            if codec.han(y):
                if input_kind=='GLIM':canonical.append(y)
                else:
                    fields=codec.fields(y);canonical.append(sum(fragments[f][i]<<s for f,(i,s) in enumerate(zip(fields,(37,23,0)))))
            else:canonical.append((y>>codec.payload)<<58|(y&((1<<codec.payload)-1)))
        assert canonical==item['values']
        current={**item,'values':canonical}
        if name=='FROZEN':ps=item['p0'];diagnostic={}
        else:ps,diagnostic=evaluate_trace(current,catalogue,language,model)
        probabilities.extend(map(float,ps));rows.append({'id':item['id'],'events':len(ps),'bits':float(-np.log2(ps).sum())});diagnostics.append(diagnostic)
    finished=time.perf_counter();save(folder/'PROBABILITIES.pkl.gz',probabilities)
    write(folder/'RESULT.json',{'name':name,'input_kind':input_kind,'documents':rows,'events':len(probabilities),'bpc':sum(r['bits'] for r in rows)/len(probabilities),'diagnostics':diagnostics,'work_finished_perf_counter':finished,'cpu_self_seconds':time.process_time(),'wall_seconds':time.perf_counter()-START})

def main():
    c=json.loads((HERE/'CONTRACT.json').read_text(encoding='utf-8'))
    assert all(sha(HERE/n)==h for n,h in c['sources'].items()) and all(sha(Path(n))==h for n,h in c['inputs'].items())
    phase=sys.argv[1]
    if phase=='fold':fold(c,int(sys.argv[2]),int(sys.argv[3]))
    elif phase=='final_prepare':final_prepare(c)
    elif phase=='fit':fit(c,sys.argv[2],int(sys.argv[3]))
    elif phase=='evaluate':evaluate(c,sys.argv[2],sys.argv[3])
    else:raise ValueError('PHASE')
if __name__=='__main__':main()
