"""Six frozen fits on exposed A13/B13. Requires one-shot authorized START."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import argparse,hashlib,json,math,time
from pathlib import Path
import numpy as np
from excluded import definitions,count_documents,subtract
from routes import FieldCodec
from natural_inputs import prepare_training,records,route_counts
from structure_controls import shuffled_book,jamo_records,assert_same_parent
from training import fit,score,freeze,reload,make_objective
from jamo_training import freeze_jamo,reload_jamo
from compiled_credit import compile_episodes,CompiledObjective
from fixed_fast import FastFixedSourceObjective
from jamo_fast import prepare_jamo,FastJamoObjective
from fast_fit import fit_model

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
A=(0,9,13,24,28,32,38,49,53,69,80,84,88)
B=(2,11,22,26,30,34,47,51,55,78,82,86,90)
SOURCE=ROOT/'_glim_natural_transport_b71_20261003'/'TRAIN_ROWS.npz'
SOURCE_HASH='6e2d3d4eee6113afc12bc756a5811d3ea2d68f765dee2190d464d2791d7e543f'

def digest(value):
    # Normalize integer dictionary keys to JSON strings before canonical sorting.
    normalized=json.loads(json.dumps(value,allow_nan=False))
    return hashlib.sha256(json.dumps(normalized,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def save(name,value):
    with (HERE/name).open('x',encoding='utf-8') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)

def immutable(value):
    return tuple(immutable(v) for v in value) if isinstance(value,list) else value

def parent_payload(parent):
    return {layer:[[key,sorted(counts.items()),total] for key,(counts,total) in sorted(groups.items(),key=lambda x:repr(x[0]))] for layer,groups in parent.items()}

def parent_from_payload(value):
    return {layer:{immutable(key):({int(y):n for y,n in counts},total) for key,counts,total in groups} for layer,groups in value.items()}

def interval(primary,control):
    if [d['doc'] for d in primary]!=[d['doc'] for d in control]:raise ValueError('DOCUMENT_ALIGNMENT')
    delta=np.asarray([a['raw_bits']-b['raw_bits'] for a,b in zip(primary,control)])
    events=np.asarray([d['events'] for d in primary])
    if any(a['events']!=b['events'] for a,b in zip(primary,control)):raise ValueError('EVENT_ALIGNMENT')
    rng=np.random.default_rng(20261012);samples=[]
    for _ in range(2000):
        ix=rng.integers(0,len(delta),size=len(delta))
        samples.append(float(delta[ix].sum()/events[ix].sum()))
    lo,hi=map(float,np.quantile(samples,[.025,.975]))
    return {'delta_bpc_primary_minus_control':float(delta.sum()/events.sum()),
            'document_bootstrap_95_percent':[lo,hi],'resamples':2000,'seed':20261012,
            'per_document_delta_bits':delta.tolist()}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--fixture',action='store_true')
    fixture=parser.parse_args().fixture
    start=json.loads((HERE/'START.json').read_text(encoding='utf-8'))
    expected_scope='ONE_COMPILED_FULL_RUNNER_FIXTURE_30S_128MIB' if fixture else 'ONE_COMPILED_FIELD_NATURAL_600S_512MIB'
    if start.get('scope')!=expected_scope or start.get('authorized') is not True:
        raise RuntimeError('NOT_AUTHORIZED')
    for name,h in start['sha256'].items():
        if hashlib.sha256((HERE/name).read_bytes()).hexdigest()!=h:raise ValueError('SOURCE_HASH_CHANGED')
    phases={}
    def timed(name,fn):
        (HERE/'PHASE.json').write_text(json.dumps({'name':name,'started_monotonic':time.monotonic()}),encoding='utf-8')
        t=time.perf_counter();value=fn();phases[name]=time.perf_counter()-t
        return value
    def inputs():
        if fixture:
            all_docs=[(d,[*map(ord,('가각 나낙 가갂','나각 가낙 나갃')[i%2]),0x110000]) for i,d in enumerate(A+B)]
            y=np.asarray([v for _,ys in all_docs for v in ys],dtype=np.int64)
            doc=np.asarray([d for d,ys in all_docs for _ in ys],dtype=np.int64)
            return [(d,ys) for d,ys in all_docs if d in A],y,doc
        if hashlib.sha256(SOURCE.read_bytes()).hexdigest()!=SOURCE_HASH:raise ValueError('INPUT_HASH')
        with np.load(SOURCE,allow_pickle=False) as z:
            y=z['y'].copy();doc=z['doc'].copy()
        selected=[(d,list(map(int,y[doc==d]))) for d in A]
        if sum(len(v) for _,v in selected)!=20694:raise ValueError('TRAIN_EVENT_COUNT')
        return selected,y,doc
    train,all_y,all_doc=timed('input_read_and_A_selection',inputs)
    book=json.loads((HERE/'CODEC_INPUT.json').read_text(encoding='utf-8'))
    ns=definitions(HERE/'parent_source.py',book);native=FieldCodec(book)
    mixed_book,shuffle_info=shuffled_book(book);mixed=FieldCodec(mixed_book)
    train_native,parent,native_counts=timed('prepare_NATIVE',lambda:prepare_training(train,native,ns,count_documents,subtract))
    train_mixed,parent_mixed,mixed_counts=timed('prepare_SHUFFLE',lambda:prepare_training(train,mixed,ns,count_documents,subtract))
    if parent!=parent_mixed:raise ValueError('PARENT_CHANGED')
    assert_same_parent(train_native,train_mixed)
    train_jamo=timed('prepare_JAMO',lambda:jamo_records(train_native,native))
    relation_payload={'native':native_counts,'shuffle':mixed_counts}
    frozen_shared={'parent':parent_payload(parent),'relations':relation_payload,'shuffle_book':mixed_book}
    save('SHARED.json',frozen_shared)
    shared_hash=digest(frozen_shared)
    provenance={'input_sha256':digest(train) if fixture else SOURCE_HASH,'train_document_digest':digest(train),'A':A,'B':B,
                'native_codec_sha256':digest(book),'shuffle':shuffle_info,'shared_sha256':shared_hash,
                'source_sha256':start['sha256'],'evaluation_exposure':'FIXED_SYNTHETIC_FIXTURE' if fixture else 'REPEATED_EXPOSED_DEVELOPMENT'}
    compiled_native=timed('compile_NATIVE',lambda:compile_episodes([d['records'] for d in train_native]))
    compiled_mixed=timed('compile_SHUFFLE',lambda:compile_episodes([d['records'] for d in train_mixed]))
    compiled_jamo=timed('compile_JAMO',lambda:prepare_jamo(train_jamo))
    models={};fit_log={};hashes={}
    with (HERE/'ITERATIONS.jsonl').open('x',encoding='utf-8'):pass
    def event(name,value):
        with (HERE/'ITERATIONS.jsonl').open('a',encoding='utf-8') as stream:
            stream.write(json.dumps({'kind':name,**value},allow_nan=False)+'\n')
    def train_compiled(name,kind):
        data=compiled_mixed if name=='SHUFFLE' else compiled_native
        if kind in ('CURRENT_WORD','LAST_HAN'):
            key='current_word_sources' if kind=='CURRENT_WORD' else 'last_han_sources'
            model=FastFixedSourceObjective(data,[d[key] for d in train_native]);active=127
        else:
            model=CompiledObjective(data,learn_write=kind=='LEARNED_WRITE');active=317 if kind=='LEARNED_WRITE' else 127
        return fit_model(model,active,lambda value:event(name,value))
    plan=[('NATIVE','LEARNED_WRITE',train_native),('CONSTANT_WRITE','CONSTANT_WRITE',train_native),
          ('CURRENT_WORD','CURRENT_WORD',train_native),('LAST_HAN','LAST_HAN',train_native),
          ('SHUFFLE','LEARNED_WRITE',train_mixed)]
    for name,kind,data in plan:
        model,log=timed('fit_'+name,lambda name=name,kind=kind:train_compiled(name,kind))
        hashes[name]=freeze(HERE/(name+'.json'),model,kind,provenance)
        models[name]=kind;fit_log[name]=log;save('FIT_'+name+'.json',log)
    jamo,log=timed('fit_JAMO',lambda:fit_model(FastJamoObjective(compiled_jamo),367,lambda value:event('JAMO',value)))
    hashes['JAMO']=freeze_jamo(HERE/'JAMO.json',jamo,provenance);fit_log['JAMO']=log
    save('FIT_JAMO.json',log);save('FREEZE.json',{'models':hashes,'shared_sha256':shared_hash,'provenance':provenance})
    # Select development documents only after every fit and frozen model exists.
    check=[(d,list(map(int,all_y[all_doc==d]))) for d in B]
    if sum(len(v) for _,v in check)!=(117 if fixture else 24040):raise ValueError('CHECK_EVENT_COUNT')
    del all_y,all_doc,train_native,train_mixed,train_jamo,parent,parent_mixed,compiled_native,compiled_mixed,compiled_jamo
    shared=json.loads((HERE/'SHARED.json').read_text(encoding='utf-8'))
    if digest(shared)!=shared_hash:raise ValueError('SHARED_RELOAD_HASH')
    parent=parent_from_payload(shared['parent'])
    native_counts=[{int(y):n for y,n in table.items()} for table in shared['relations']['native']]
    mixed_counts=[{int(y):n for y,n in table.items()} for table in shared['relations']['shuffle']]
    check_native=timed('prepare_check_NATIVE',lambda:records(check,parent,native_counts,native,ns))
    check_mixed=timed('prepare_check_SHUFFLE',lambda:records(check,parent,mixed_counts,mixed,ns))
    assert_same_parent(check_native,check_mixed)
    outputs={}
    for name,kind in models.items():
        restored,p=reload(HERE/(name+'.json'),hashes[name],kind)
        if p!=json.loads(json.dumps(provenance)):raise ValueError('PROVENANCE')
        data=check_mixed if name=='SHUFFLE' else check_native
        outputs[name]=timed('score_'+name,lambda data=data,kind=kind:score(restored,data,kind))
    restored,p=reload_jamo(HERE/'JAMO.json',hashes['JAMO'])
    if p!=json.loads(json.dumps(provenance)):raise ValueError('JAMO_PROVENANCE')
    outputs['JAMO']=timed('score_JAMO',lambda:restored.evaluate(jamo_records(check_native,native),derivatives=False))
    outputs['PARENT']=timed('score_PARENT',lambda:score(make_objective('NO_MEMORY'),check_native,'NO_MEMORY'))
    outputs['B114_FIXED']=timed('score_B114_FIXED',lambda:score(make_objective('CURRENT_WORD'),check_native,'CURRENT_WORD'))
    save('SCORES.json',outputs)
    comparisons={name:interval(outputs['NATIVE']['documents'],value['documents']) for name,value in outputs.items() if name!='NATIVE'}
    strong=('CONSTANT_WRITE','CURRENT_WORD','LAST_HAN','B114_FIXED')
    quality=all(comparisons[n]['delta_bpc_primary_minus_control']<=-.001 and comparisons[n]['document_bootstrap_95_percent'][1]<0 for n in strong)
    structure=all(comparisons[n]['delta_bpc_primary_minus_control']<=-.001 and comparisons[n]['document_bootstrap_95_percent'][1]<0 for n in ('SHUFFLE','JAMO'))
    result={'verdict':'LIMITED_SIGNAL_EXPOSED_DEVELOPMENT' if quality and structure else 'NO_REGISTERED_GAIN_IN_EXPOSED_DEVELOPMENT',
            'quality_gate':quality,'structure_gate':structure,'comparisons':comparisons,'phase_seconds':phases,
            'fit_count':6,'fit_logs':fit_log,'train_events':117 if fixture else 20694,'check_events':117 if fixture else 24040,
            'BPC_denominator_includes_EOS':True,'independent_transfer':False,
            'native_parameters':317,'jamo_parameters':367,'matched_capacity':False,
            'speed_advantage':False,'Transformer_comparison':False,'stage_2_complete':False,
            'mode':'FIXED_SYNTHETIC_FIXTURE' if fixture else 'EXPOSED_DEVELOPMENT',
            'natural_data_reads':0 if fixture else 1}
    if fixture:result['verdict']='PASS_FULL_RUNNER_FIXED_FIXTURE'
    save('RESULT.json',result)

if __name__=='__main__':main()
