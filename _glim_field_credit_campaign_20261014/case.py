"""One clean-process fit or evaluation in the whole-pipeline cost campaign."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import time
STARTED=time.perf_counter()
import json,sys,gzip,pickle,hashlib,gc
from pathlib import Path
from functools import lru_cache
import numpy as np
from field_credit import FieldPlan,FieldObjective
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
OLD=ROOT/'_glim_field_compiled_natural_prepared_20261012'
PREVIOUS=ROOT/'_glim_scale_campaign_prepared_20261014'
sys.path.insert(0,str(PREVIOUS))
from core import ObservationLanguage,compile_document,StreamingObjective,transcode_records,excluded_view
from fit import fit
sys.path.insert(0,str(OLD))
from excluded import definitions,count_documents
from natural_inputs import records,route_counts,subtract_routes
from routes import FieldCodec

class DirectCodec:
    """Direct ordinal observations and equivalent semantic marginal groups."""
    def __init__(self,book,kind):
        tails=[book['native58'][i]&((1<<23)-1) for i in range(28)]
        order={value:j for j,value in enumerate(sorted(tails))}
        self.source_index={i:order[value] for i,value in enumerate(tails)}
        self.fields=[(i//588,(i//28)%21,i%28) for i in range(11172)]
        self.codes=[('I',i) if kind=='INTEGER' else ('P',(i//588<<10)|((i//28)%21<<5)|(i%28)) if kind=='PACKED' else ('J',i//588,(i//28)%21,i%28) for i in range(11172)]
    def source(self,scalar):
        return self.source_index[(scalar-0xAC00)%28] if 0xAC00<=scalar<=0xD7A3 else None

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write_json(path,value):
    with path.open('x',encoding='utf-8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
def write_bundle(path,value):
    with path.open('xb') as f:
        with gzip.GzipFile(fileobj=f,mode='wb',compresslevel=3,mtime=0) as g:pickle.dump(value,g,protocol=5)
def load_bundle(path):
    with gzip.open(path,'rb') as f:return pickle.load(f)

def namespace(book,kind):
    ns=definitions(OLD/'parent_source.py',book)
    if kind!='NATIVE':
        @lru_cache(maxsize=12000)
        def word(text):
            if text is None:return None
            result=[]
            for ch in text:
                i=ord(ch)-0xAC00
                if 0<=i<11172:
                    value=i if kind=='INTEGER' else (i//588<<10)|((i//28)%21<<5)|(i%28) if kind=='PACKED' else (i//588,(i//28)%21,i%28)
                    result.append(('G',value))
                else:result.append(('U',ord(ch)))
            return tuple(result)
        ns['word']=word
    return ns

def compile_set(prepared,kind,backend,book,plan):
    data=[]
    if backend=='SPARSE':
        language=ObservationLanguage({'NATIVE':'NATIVE','INTEGER':'INTEGER_NATIVE_LANGUAGE','PACKED':'PACKED_NATIVE_LANGUAGE','JAMO':'JAMO'}[kind],book)
    for document in prepared:
        d=plan.compile(document['records'],kind) if backend=='FIELD' else compile_document(document['records'],language)
        d['doc']=document['doc'];d['current_word_sources']=document['current_word_sources'];data.append(d)
    return data

def objective(data,backend,plan):
    return FieldObjective(data,plan) if backend=='FIELD' else StreamingObjective(data,data[0]['parameters'])

def main():
    phase,stage_text,name=sys.argv[1:];stage=int(stage_text)
    contract=json.loads((HERE/'CONTRACT.json').read_text(encoding='utf-8'))
    for path,digest in contract['inputs'].items():assert sha(Path(path))==digest,'REGISTERED_INPUT_CHANGED'
    kind,backend=name.split('_');out=HERE/'output'/f'stage_{stage}'/name;out.mkdir(parents=True,exist_ok=True)
    timing={};t=time.perf_counter();book=json.loads((OLD/'CODEC_INPUT.json').read_text(encoding='utf-8'));plan=FieldPlan(book) if backend=='FIELD' else None;codec=FieldCodec(book) if kind=='NATIVE' else DirectCodec(book,kind);ns=namespace(book,kind)
    all_docs=[json.loads(line) for line in (PREVIOUS/'output'/'documents.jsonl').read_text(encoding='utf-8').splitlines()]
    raw=lambda ds:[(d['pageid'],[*map(ord,d['text']),0x110000]) for d in ds]
    timing['input_codec_namespace_seconds']=time.perf_counter()-t
    if phase=='train':
        assert not (out/'MODEL.bin.gz').exists(),'ONE_SHOT'
        train=raw([d for d in all_docs if d['partition']=='TRAIN'][:stage]);t=time.perf_counter()
        parent=count_documents(train,ns);relations=route_counts(train,codec,ns);prepared=[]
        for doc in train:
            held=[doc];view=excluded_view(parent,count_documents(held,ns))
            held_relations=subtract_routes(relations,route_counts(held,codec,ns))
            prepared.extend(records(held,view,held_relations,codec,ns))
        timing['full_count_and_document_excluded_prepare_seconds']=time.perf_counter()-t
        t=time.perf_counter();compiled=compile_set(prepared,kind,backend,book,plan);timing['train_observation_compile_seconds']=time.perf_counter()-t
        train_events=sum(d['events'] for d in compiled)
        compiled_bytes=sum(a.nbytes for d in compiled for a in d.values() if isinstance(a,np.ndarray))
        t=time.perf_counter();write_bundle(out/'TRAIN.bin.gz',{'parent':parent,'relations':relations,'compiled':compiled});timing['training_state_save_seconds']=time.perf_counter()-t
        del parent,relations,compiled,prepared;gc.collect()
        t=time.perf_counter();loaded=load_bundle(out/'TRAIN.bin.gz');timing['training_state_reload_seconds']=time.perf_counter()-t
        model=objective(loaded['compiled'],backend,plan);t=time.perf_counter()
        log=fit(model,contract['per_fit_soft_seconds'],contract['accepted_updates'])
        timing['fit_seconds']=time.perf_counter()-t
        final={'parent':loaded['parent'],'relations':loaded['relations'],'theta':model.theta,'kind':kind,'backend':backend,'stage':stage}
        t=time.perf_counter();write_bundle(out/'MODEL.bin.gz',final);timing['final_model_save_seconds']=time.perf_counter()-t
        write_json(out/'FIT.json',{'name':name,'stage':stage,'timing':timing,'fit':log,'train_events':train_events,'compiled_array_bytes':compiled_bytes,'model_sha256':sha(out/'MODEL.bin.gz'),'model_file_bytes':(out/'MODEL.bin.gz').stat().st_size,'training_state_file_bytes':(out/'TRAIN.bin.gz').stat().st_size,'theta':model.theta.tolist(),'source_input_hashes_verified':True,'case_partial_wall':time.perf_counter()-STARTED})
    elif phase=='evaluate':
        fit_record=json.loads((out/'FIT.json').read_text(encoding='utf-8'))
        assert fit_record['model_sha256']==sha(out/'MODEL.bin.gz'),'MODEL_CHANGED'
        t=time.perf_counter();saved=load_bundle(out/'MODEL.bin.gz');timing['model_reload_seconds']=time.perf_counter()-t
        results={};costs={}
        for split in ('DEV','CONF'):
            t=time.perf_counter();prepared=records(raw([d for d in all_docs if d['partition']==split]),saved['parent'],saved['relations'],codec,ns);prepare_seconds=time.perf_counter()-t
            t=time.perf_counter();data=compile_set(prepared,kind,backend,book,plan);compile_seconds=time.perf_counter()-t
            model=objective(data,backend,plan);model.theta=saved['theta'];t=time.perf_counter();value=model.evaluate(False);score_seconds=time.perf_counter()-t
            results[split]=[{'doc':d['doc'],'events':d['events'],'raw_bits':v} for d,v in zip(data,value['document_bits'])]
            costs[split]={'parent_route_prepare_seconds':prepare_seconds,'observation_compile_seconds':compile_seconds,'prediction_seconds':score_seconds,'compiled_array_bytes':sum(a.nbytes for d in data for a in d.values() if isinstance(a,np.ndarray))}
            if name=='NATIVE_SPARSE':
                results[split+'_PARENT']=[{'doc':d['doc'],'events':len(d['records']),'raw_bits':float(-sum(np.log2(r[2]) for r in d['records']))} for d in prepared]
                results[split+'_B114_FIXED']=[{'doc':d['doc'],'events':len(d['records']),'raw_bits':float(-sum(np.log2(.5*r[2]+.5*r[3][s]) for r,s in zip(d['records'],d['current_word_sources'])))} for d in prepared]
            del data,model,prepared;gc.collect()
        assert fit_record['model_sha256']==sha(out/'MODEL.bin.gz')
        write_json(out/'SCORES.json',{'stage':stage,'name':name,'scores':results,'costs':costs,'timing':timing,'case_partial_wall':time.perf_counter()-STARTED,'prior_exposed_confirmation':True,'independent_quality_confirmation':False})
    else:raise ValueError('PHASE')
    print(phase,stage,name,'COMPLETE')

if __name__=='__main__':main()
