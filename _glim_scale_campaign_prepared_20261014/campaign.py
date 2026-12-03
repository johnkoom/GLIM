"""One learning-scale campaign, fixed split, independently fitted languages."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import hashlib,json,sys,time,math,gc
from pathlib import Path
import numpy as np
from core import ObservationLanguage,compile_document,transcode_records,StreamingObjective,excluded_view
from fit import fit
HERE=Path(__file__).resolve().parent;OLD=HERE.parent/'_glim_field_compiled_natural_prepared_20261012'
sys.path.insert(0,str(OLD))
from routes import FieldCodec
from excluded import definitions,count_documents
from natural_inputs import records,route_counts,subtract_routes

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(path,value):
    with path.open('x',encoding='utf-8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)

def compile_set(prepared,language):
    result=[]
    for d in prepared:
        x=compile_document(transcode_records(d['records'],language),language)
        x['doc']=d['doc'];x['current_word_sources']=d['current_word_sources'];result.append(x)
    return result

def score_compiled(data,theta):
    model=StreamingObjective(data,len(theta));model.theta=theta
    result=model.evaluate(False)
    return [{'doc':d['doc'],'events':d['events'],'raw_bits':bits} for d,bits in zip(data,result['document_bits'])]

def bootstrap(a,b):
    assert [x['doc'] for x in a]==[x['doc'] for x in b]
    n=np.asarray([x['events'] for x in a]);delta=np.asarray([x['raw_bits']-y['raw_bits'] for x,y in zip(a,b)])
    rng=np.random.default_rng(20261014);ix=rng.integers(0,len(n),(5000,len(n)))
    return {'delta_bpc':float(delta.sum()/n.sum()),'bootstrap_95':list(map(float,np.quantile(delta[ix].sum(axis=1)/n[ix].sum(axis=1),[.025,.975])))}

def main():
    cp=HERE/'CONTRACT.json';c=json.loads(cp.read_text(encoding='utf-8'));a=json.loads((HERE/'AUTHORIZATION.json').read_text(encoding='utf-8'))
    if a.get('approved') is not True or a.get('contract_sha256')!=sha(cp):raise RuntimeError('AUTHORITY_RECORD')
    out=HERE/'output'
    if json.loads((out/'START.json').read_text(encoding='utf-8'))['contract_sha256']!=sha(cp):raise RuntimeError('SUPERVISOR_START')
    if any(sha(HERE/n)!=h for n,h in c['sources'].items()) or any(sha(OLD/n)!=h for n,h in c['assets'].items()):raise ValueError('CODE_OR_ASSET_HASH')
    save(out/'CHILD_START.json',{'contract_sha256':sha(cp)})
    lock=json.loads((out/'INPUT_LOCK.json').read_text(encoding='utf-8'))
    if lock['jsonl_sha256']!=sha(out/'documents.jsonl'):raise ValueError('INPUT_HASH')
    docs=[json.loads(line) for line in (out/'documents.jsonl').read_text(encoding='utf-8').splitlines()]
    if len(docs)!=216 or len({d['pageid'] for d in docs})!=216:raise ValueError('SPLIT_INPUT')
    parts={name:[d for d in docs if d['partition']==name] for name in ('TRAIN','DEV','CONF')}
    if list(map(len,parts.values()))!=[128,24,64]:raise ValueError('SPLIT_COUNT')
    raw=lambda ds:[(d['pageid'],[*map(ord,d['text']),0x110000]) for d in ds]
    book=json.loads((OLD/'CODEC_INPUT.json').read_text(encoding='utf-8'));codec=FieldCodec(book);ns=definitions(OLD/'parent_source.py',book)
    families=('NATIVE','JAMO','INTEGER','PACKED_BITS','NATIVE_CONST')
    languages={name:ObservationLanguage('NATIVE' if name=='NATIVE_CONST' else name,book) for name in families}
    frozen=[];phases=[];started=time.perf_counter()
    # All fits and count snapshots finish before any CONF records or scores exist.
    for size in c['train_document_stages']:
        stage=out/f'stage_{size}';stage.mkdir();train=raw(parts['TRAIN'][:size]);t=time.perf_counter()
        full=count_documents(train,ns);routes=route_counts(train,codec,ns);prepared=[]
        for doc in train:
            held=[doc];view=excluded_view(full,count_documents(held,ns))
            held_routes=subtract_routes(routes,route_counts(held,codec,ns))
            prepared.extend(records(held,view,held_routes,codec,ns))
        preparation=time.perf_counter()-t
        # JSON keys remain full raw lexical keys; no learned glyph embedding.
        counts={name:[[key,sorted(count.items()),total] for key,(count,total) in groups.items()] for name,groups in full.items()}
        save(stage/'COUNTS.json',{'parent':counts,'routes':routes})
        for index,name in enumerate(families):
            t=time.perf_counter();data=compile_set(prepared,languages[name]);compile_seconds=time.perf_counter()-t
            model=StreamingObjective(data,data[0]['parameters'],learn_write=name!='NATIVE_CONST')
            budget=max(0.,c['per_fit_total_seconds']-compile_seconds)
            fit_log=fit(model,budget,c['max_updates'])
            save(stage/(name+'.json'),{'theta':model.theta.tolist(),'fit':fit_log,'family':name,'compile_seconds':compile_seconds,'train_events':sum(d['events'] for d in data),'language':languages[name].kind})
            phases.append({'stage':size,'family':name,'compile_seconds':compile_seconds,'fit':fit_log,'shared_training_preparation_seconds':preparation})
            with (out/'PROGRESS.json').open('w',encoding='utf-8') as f:json.dump({'phase':'FIT','stage':size,'family':name,'accepted_updates':fit_log['accepted_updates']},f)
            del data,model;gc.collect()
        frozen.append({'size':size,'count_sha256':sha(stage/'COUNTS.json'),'model_sha256':{name:sha(stage/(name+'.json')) for name in families}})
        del prepared,full,routes;gc.collect()
    save(out/'FREEZE.json',{'stages':frozen,'conf_evaluated_before_freeze':False,'input_sha256':sha(out/'documents.jsonl')})
    results={};backend_checks=[]
    for size in c['train_document_stages']:
        stage=out/f'stage_{size}';payload=json.loads((stage/'COUNTS.json').read_text(encoding='utf-8'))
        def immutable(x):return tuple(immutable(v) for v in x) if isinstance(x,list) else x
        parent={name:{immutable(k):({int(y):v for y,v in cs},n) for k,cs,n in groups} for name,groups in payload['parent'].items()}
        routes=[{int(y):v for y,v in cs.items()} for cs in payload['routes']]
        result={}
        for partition in ('DEV','CONF'):
            prepared=records(raw(parts[partition]),parent,routes,codec,ns);scores={};costs={}
            for name in families:
                t=time.perf_counter();data=compile_set(prepared,languages[name]);compile_seconds=time.perf_counter()-t
                saved=json.loads((stage/(name+'.json')).read_text(encoding='utf-8'));theta=np.asarray(saved['theta']);model=StreamingObjective(data,len(theta),learn_write=name!='NATIVE_CONST');model.theta=theta
                t=time.perf_counter();value=model.evaluate(False);elapsed=time.perf_counter()-t
                scores[name]=[{'doc':d['doc'],'events':d['events'],'raw_bits':bits} for d,bits in zip(data,value['document_bits'])]
                costs[name]={'compile_seconds':compile_seconds,'score_seconds':elapsed,'compiled_bytes':sum(v.nbytes for d in data for v in d.values() if isinstance(v,np.ndarray)),'model_file_bytes':(stage/(name+'.json')).stat().st_size}
                if name=='NATIVE':native_data=data;native_theta=theta.copy();native_value=value
                del model;gc.collect()
            scores['PARENT']=[{'doc':d['doc'],'events':len(d['records']),'raw_bits':float(-sum(math.log2(r[2]) for r in d['records']))} for d in prepared]
            scores['B114_FIXED']=[{'doc':d['doc'],'events':len(d['records']),'raw_bits':float(-sum(math.log2(.5*r[2]+.5*r[3][source]) for r,source in zip(d['records'],d['current_word_sources'])))} for d in prepared]
            if partition=='CONF':
                t=time.perf_counter();dense_model=StreamingObjective(native_data,len(native_theta),backend='DENSE');dense_model.theta=native_theta.copy()
                dense_result=dense_model.evaluate(True);dense_seconds=time.perf_counter()-t
                t=time.perf_counter();sparse_model=StreamingObjective(native_data,len(native_theta));sparse_model.theta=native_theta.copy()
                sparse_result=sparse_model.evaluate(True);sparse_seconds=time.perf_counter()-t
                if abs(dense_result['raw_bits']-sparse_result['raw_bits'])>1e-8 or np.max(np.abs(dense_result['gradient']-sparse_result['gradient']))>1e-7:raise ValueError('DENSE_SPARSE_CREDIT_MISMATCH')
                backend_checks.append({'stage':size,'kind':'COMMON_EXECUTION_OPTIMIZATION','dense_full_credit_seconds':dense_seconds,'sparse_full_credit_seconds':sparse_seconds,'max_gradient_difference':float(np.max(np.abs(dense_result['gradient']-sparse_result['gradient']))),'extra_training_updates':0,'includes_feature_materialization':True,'scope':'one_full_gradient_diagnostic_not_standalone_training_speed_claim'})
                del dense_model,sparse_model;gc.collect()
                for kind in ('INTEGER_NATIVE_LANGUAGE','PACKED_NATIVE_LANGUAGE'):
                    t=time.perf_counter();data=compile_set(prepared,ObservationLanguage(kind,book));preparation=time.perf_counter()-t
                    assert all(np.array_equal(a['cols'],b['cols']) and np.array_equal(a['rows'],b['rows']) for a,b in zip(native_data,data))
                    model=StreamingObjective(data,len(native_theta));model.theta=native_theta.copy();t=time.perf_counter();value=model.evaluate(False);elapsed=time.perf_counter()-t
                    difference=max(abs(a-b) for a,b in zip(value['document_bits'],native_value['document_bits']))
                    if difference>1e-9:raise ValueError('SAME_FUNCTION_MISMATCH')
                    backend_checks.append({'stage':size,'kind':kind,'compile_seconds':preparation,'score_seconds':elapsed,'max_document_loss_difference':difference,'independent_learning_control':False})
            result[partition]={'scores':scores,'costs':costs,'bpc':{name:sum(x['raw_bits'] for x in values)/sum(x['events'] for x in values) for name,values in scores.items()},'comparisons':{name:bootstrap(scores['NATIVE'],values) for name,values in scores.items() if name!='NATIVE'}}
            del prepared;gc.collect()
        results[str(size)]=result
    for entry in frozen:
        stage=out/f"stage_{entry['size']}"
        if sha(stage/'COUNTS.json')!=entry['count_sha256'] or any(sha(stage/(n+'.json'))!=h for n,h in entry['model_sha256'].items()):raise ValueError('FROZEN_MODEL_CHANGED')
    primary=str(c['primary_train_document_stage']);primary_comparisons=results[primary]['CONF']['comparisons']
    fit_eligible=all(row['fit']['complete_gradient_available'] for row in phases if row['stage']==c['primary_train_document_stage'])
    quality_gate=fit_eligible and all(primary_comparisons[name]['delta_bpc']<=c['quality_delta_bpc'] and primary_comparisons[name]['bootstrap_95'][1]<0 for name in c['quality_controls'])
    verdict='LIMITED_GAIN_AT_REGISTERED_MAX_SCALE' if quality_gate else 'NO_GAIN_AT_REGISTERED_MAX_SCALE' if fit_eligible else 'INCONCLUSIVE_INCOMPLETE_FIT_BUDGET'
    save(out/'RESULT.json',{'scope':'LEARNING_SCALE_AND_LANGUAGE_AND_EXACT_BACKEND_CAMPAIGN','scientific_verdict':verdict,'primary_stage':c['primary_train_document_stage'],'fit_eligible':fit_eligible,'quality_gate':quality_gate,'stages':results,'fits':phases,'backend_checks':backend_checks,'wall':time.perf_counter()-started,'new_fits':15,'external_embeddings':False,'uses_real_state_probabilities_and_controller_coefficients':True,'native_exclusive_causality_proven':False,'Transformer_comparison':False,'whole_goal_complete':False,'automatic_retry':False})
if __name__=='__main__':main()
