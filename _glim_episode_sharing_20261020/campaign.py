"""One-shot prepare, episodic fit, whole-document evaluate, and audit phases."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import sys,time,json,gzip,pickle,hashlib,math,gc
from pathlib import Path
START=time.perf_counter()
import numpy as np
from scipy.optimize import minimize
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'output'
sys.path.insert(0,str(ROOT/'_glim_sparse_belief_20261020'))
from belief import FrozenBelief
from episode_core import Sharing,prepare_episode,combine,probability,objective,explicit_probabilities,fixed

def load(p):
    with gzip.open(p,'rb') as f:return pickle.load(f)
def save(p,value):
    with p.open('xb') as f:
        with gzip.GzipFile(fileobj=f,mode='wb',compresslevel=3,mtime=0) as z:pickle.dump(value,z,protocol=5)
def write(p,value):
    with p.open('x',encoding='utf-8') as f:json.dump(value,f,indent=2,allow_nan=False)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def records(c):return [json.loads(s) for s in Path(c['documents']).read_text(encoding='utf-8').splitlines()]
def anchor_model(c,stage,kind):
    saved=load(c['models'][str(stage)]);assert saved['stage']==stage and saved['kind']=='JAMO'
    return FrozenBelief(json.loads(Path(c['codec']).read_text(encoding='utf-8')),kind,saved,'EXACT_ACTIVE',0)
def episodes(model,docs,mode='ADAPTER'):
    encoded=[(d['pageid'],model.codec.encode(d['text'])) for d in docs]
    rows,ps,diagnostic=model.predict(encoded);result=[];offset=0
    for (identity,values),row in zip(encoded,rows):
        assert identity==row['id'] and len(values)==row['events']
        a=np.asarray(ps[offset:offset+len(values)]);offset+=len(values)
        if mode=='FROZEN':result.append({'id':identity,'events':len(values),'anchor':a})
        else:result.append(prepare_episode(identity,values,a,model.codec,with_counts=mode!='BASE'))
    assert offset==len(ps)
    return result,encoded,diagnostic

def prepare(c):
    docs=records(c);train=[d for d in docs if d['partition']=='TRAIN'];assert len(train)==128
    background=train[:48];meta=train[48:]
    assert len({d['pageid'] for d in background}&{d['pageid'] for d in meta})==0
    assert [d['pageid'] for d in background]==c['background_ids'] and [d['pageid'] for d in meta]==c['episode_ids']
    model=anchor_model(c,48,'INTEGER');es,encoded,diagnostic=episodes(model,meta)
    data=combine(es);save(OUT/'EPISODES.pkl.gz',{'data':data,'documents':[{'id':e['id'],'events':e['events']} for e in es]})
    write(OUT/'PREPARE.json',{'documents':80,'events':len(data['base']),'background_documents':48,'meta_ids_disjoint':True,'phase':'prepare','cpu_self_seconds':time.process_time(),'wall_seconds':time.perf_counter()-START,'diagnostic':diagnostic})

def fit_case(c,kind,seed):
    name=f'{kind}_{seed}';out=OUT/name;out.mkdir(exist_ok=True)
    assert not (out/'FIT.json').exists() and not (out/'MODEL.pkl.gz').exists()
    book=json.loads(Path(c['codec']).read_text(encoding='utf-8'));data=load(OUT/'EPISODES.pkl.gz')['data'];sharing=Sharing(book,kind,seed)
    trace=[];calls=0
    def fn(theta):
        nonlocal calls
        loss,gradient=objective(data,sharing,theta,c['ridge']);calls+=1
        if not np.isfinite(loss) or not np.isfinite(gradient).all():raise ArithmeticError('NONFINITE_FIT')
        trace.append({'call':calls,'loss':loss,'gradient_norm':float(np.linalg.norm(gradient))})
        return loss,gradient
    result=minimize(fn,sharing.initial,method='L-BFGS-B',jac=True,options={'maxiter':c['fit_iterations'],'maxfun':c['fit_evaluations'],'maxls':12,'ftol':1e-10,'gtol':1e-7,'maxcor':10})
    kernels=sharing.kernels(result.x)
    assert all(np.max(np.abs(k.sum(axis=0)-1))<1e-12 for k in kernels)
    save(out/'MODEL.pkl.gz',{'kind':kind,'seed':seed,'theta':result.x,'kernels':kernels,'parameters':sharing.parameters})
    write(out/'FIT.json',{'phase':'fit','name':name,'iterations':int(result.nit),'gradient_evaluations':calls,'optimizer_success':bool(result.success),'optimizer_message':str(result.message),'trace':trace,'model_sha256':sha(out/'MODEL.pkl.gz'),'cpu_self_seconds':time.process_time(),'wall_seconds':time.perf_counter()-START,'events':len(data['base'])})

def evaluate(c,name,kind):
    out=OUT/f'EVAL_{name}_{kind}';out.mkdir(exist_ok=True)
    assert not (out/'RESULT.json').exists()
    docs=[d for d in records(c) if d['partition']!='TRAIN'];assert len(docs)==88
    model=anchor_model(c,128,kind)
    # Compile and round-trip the common frozen model and adapter before scoring.
    if name in ('BASE','FROZEN'):ks=None
    elif name in ('IDENTITY','UNIFORM'):ks=fixed(name)
    else:ks=load(OUT/name/'MODEL.pkl.gz')['kernels']
    save(out/'DEPLOY.pkl.gz',{'anchor':model,'kernels':ks});del model;gc.collect()
    deployed=load(out/'DEPLOY.pkl.gz');model=deployed['anchor'];ks=deployed['kernels']
    es,encoded,diagnostic=episodes(model,docs,mode=name);ps=[];rows=[]
    for e in es:
        p=e['anchor'] if name=='FROZEN' else e['base'] if name=='BASE' else probability(e,ks)
        rows.append({'id':e['id'],'events':e['events'],'bits':float(-np.log2(p).sum())});ps.extend(map(float,p))
    finished=time.perf_counter();cpu=time.process_time()
    save(out/'PROBABILITIES.pkl.gz',ps)
    write(out/'RESULT.json',{'phase':'evaluate','name':name,'kind':kind,'documents':rows,'events':len(ps),'bpc':sum(d['bits'] for d in rows)/len(ps),'work_finished_perf_counter':finished,'work_cpu_seconds':cpu,'cpu_self_seconds':time.process_time(),'wall_seconds':time.perf_counter()-START,'deploy_bytes':(out/'DEPLOY.pkl.gz').stat().st_size,'diagnostic':diagnostic})

def audit(c):
    prior=json.loads((OUT/'WATCH.json').read_text(encoding='utf-8'));assert prior['status']=='COMPLETE'
    docs=[d for d in records(c) if d['partition']!='TRAIN'];book=json.loads(Path(c['codec']).read_text(encoding='utf-8'))
    for kind,seed in c['fit_order']:
        folder=OUT/f'{kind}_{seed}';f=json.loads((folder/'FIT.json').read_text(encoding='utf-8'))
        assert f['model_sha256']==sha(folder/'MODEL.pkl.gz')
        saved_fit=load(folder/'MODEL.pkl.gz');sharing=Sharing(book,kind,seed)
        assert saved_fit['kind']==kind and saved_fit['seed']==seed and len(saved_fit['theta'])==sharing.parameters
        for actual,expected in zip(saved_fit['kernels'],sharing.kernels(saved_fit['theta'])):
            assert np.max(abs(actual-expected))<=1e-15 and np.all(actual>0) and np.max(abs(actual.sum(axis=0)-1))<=1e-12
    model=anchor_model(c,128,'INTEGER')
    encoded=[(d['pageid'],model.codec.encode(d['text'])) for d in docs]
    # Independent original dense namespace reference, not the sparse new model.
    import importlib.util
    oldfile=ROOT/'_glim_field_credit_campaign_20261014/case.py'
    sys.path.insert(0,str(oldfile.parent));spec=importlib.util.spec_from_file_location('original_anchor_reference',oldfile)
    old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    saved=load(c['models']['128']);raw=[(d['pageid'],[*map(ord,d['text']),0x110000]) for d in docs]
    prepared=old.records(raw,saved['parent'],saved['relations'],old.DirectCodec(book,'JAMO'),old.namespace(book,'JAMO'))
    compiled=old.compile_set(prepared,'JAMO','SPARSE',book,old.FieldPlan(book))
    from check_v2 import dense_reference
    anchors,anchorbits,_=dense_reference(compiled,np.asarray(saved['theta']),0)
    del prepared,compiled,saved;gc.collect()
    expected={};offset=0;all_checks=[];event_counts=[]
    kernels={name:(None if name in ('BASE','FROZEN') else fixed(name) if name in ('IDENTITY','UNIFORM') else load(OUT/name/'MODEL.pkl.gz')['kernels']) for name in c['names']}
    for identity,values in encoded:
        a=anchors[offset:offset+len(values)];offset+=len(values);event_counts.append(len(values))
        e=prepare_episode(identity,values,a,model.codec)
        for name,k in kernels.items():
            p=np.asarray(a) if name=='FROZEN' else e['base'] if name=='BASE' else explicit_probabilities(values,a,model.codec,k)
            expected.setdefault(name,[]).extend(map(float,p))
    assert offset==106147
    summaries={};bits_by_name={};events=np.asarray(event_counts)
    for name in c['names']:
        for kind in ('GLIM','PACKED','INTEGER'):
            label=f'EVAL_{name}_{kind}';out=OUT/label;r=json.loads((out/'RESULT.json').read_text(encoding='utf-8'))
            actual=load(out/'PROBABILITIES.pkl.gz');ref=expected[name]
            assert len(actual)==len(ref)==106147
            error=max(abs(x-y) for x,y in zip(actual,ref));assert error<=1e-12
            position=0
            for row,(identity,values) in zip(r['documents'],encoded):
                assert row['id']==identity and row['events']==len(values)
                targetbits=math.fsum(-math.log2(p) for p in ref[position:position+len(values)])
                assert abs(row['bits']-targetbits)<1e-8;position+=len(values)
            bits=np.asarray([d['bits'] for d in r['documents']])
            if name in bits_by_name:assert np.max(abs(bits_by_name[name]-bits))<=1e-8
            else:bits_by_name[name]=bits
            watch=json.loads((OUT/(label+'.watch.json')).read_text(encoding='utf-8'))
            summaries[name+'_'+kind]={'bpc':r['bpc'],'wall':r['work_finished_perf_counter']-watch['started_perf_counter'],'cpu':r['work_cpu_seconds'],'deploy_bytes':r['deploy_bytes']}
            all_checks.append({'name':name,'kind':kind,'probability_comparisons':len(actual),'max_error':error})
    rng=np.random.default_rng(2026102003);draws=rng.integers(0,88,size=(1000,88));comparisons={};seed_gates=[]
    for seed in c['seeds']:
        primary=f'NATIVE_{seed}';controls=[n for n in c['names'] if not n.startswith('NATIVE_')]
        differences={}
        for control in controls:
            delta=bits_by_name[control]-bits_by_name[primary];samples=delta[draws].sum(axis=1)/events[draws].sum(axis=1)
            differences[control]={'gain_bpc':float(delta.sum()/events.sum()),'ci95':np.quantile(samples,[.025,.975]).tolist()}
        passed=all(r['gain_bpc']>=c['quality_gain_bpc'] and r['ci95'][0]>0 for r in differences.values())
        comparisons[primary]={'against_controls':differences,'development_gate':bool(passed)};seed_gates.append(passed)
    passed=all(seed_gates)
    value={'verdict':'DEVELOPMENT_SIGNAL_REQUIRES_UNSEEN_CONFIRMATION' if passed else 'NO_GAIN_IN_EPISODIC_SHARING_DEVELOPMENT_SCOPE','summaries':summaries,'comparisons':comparisons,'independent_probability_audit':all_checks,'documents':88,'events':106147,'prior_exposed':True,'breakthrough':False,'persistent_goal_must_remain_active':True,'cpu_self_seconds':time.process_time(),'audit_wall_seconds':time.perf_counter()-START}
    write(OUT/'AUDIT_RESULT.json',value)
    lines=['# 문서 에피소드 관계 기록 학습 개발 결과','',value['verdict'],'','| 방식 / 입력 | BPC | 전체 추론 처리 초 | CPU 초 |','|---|---:|---:|---:|']
    for name,r in summaries.items():lines.append(f'| {name} | {r["bpc"]:.9f} | {r["wall"]:.3f} | {r["cpu"]:.3f} |')
    lines+=['','독립 dense anchor 및 별도 명시적 분수 기록 참조로 검산했다.','기존88개 노출 문서106147개 사건의 개발 결과다. 3codec은 같은 정보·함수 실행 대조다.','훈련 에피소드80개는 배경48모델 학습과 분리된다. 평가 배경128로 consolidation은 사전 고정됐다.','사후 루미·레드팀 검토 대기.','', '| 단계 | 상태 |','|---|---|','| ① | 기존 완료 |','| ② | 구현2/2·효과0/2 |','| ③ | 대기 |','| ④ | 대기 |','| ⑤ | 대기 |','| ⑥ | 대기 |','전체달성률 산정불가. 상시 GOAL 유지.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'verdict':value['verdict'],'comparisons':comparisons}))

def main():
    c=json.loads((HERE/'CONTRACT.json').read_text(encoding='utf-8'))
    assert all(sha(HERE/name)==h for name,h in c['sources'].items())
    assert all(sha(Path(name))==h for name,h in c['inputs'].items())
    phase=sys.argv[1]
    if phase=='prepare':prepare(c)
    elif phase=='fit':fit_case(c,sys.argv[2],int(sys.argv[3]))
    elif phase=='evaluate':evaluate(c,sys.argv[2],sys.argv[3])
    elif phase=='audit':audit(c)
    else:raise ValueError('PHASE')
if __name__=='__main__':main()
