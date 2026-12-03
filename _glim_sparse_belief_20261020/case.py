import time
START=time.perf_counter()
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import sys,json,hashlib,gzip,pickle,gc
from pathlib import Path
from belief import FrozenBelief
HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    controller,kind,mode,repeat=sys.argv[1:];repeat=int(repeat)
    c=json.loads((HERE/'CONTRACT.json').read_text(encoding='utf-8'))
    assert all(sha(Path(p))==h for p,h in c['inputs'].items())
    assert all(sha(HERE/p)==h for p,h in c['sources'].items())
    out=HERE/'output'/f'{controller}_{kind}_{mode}_{repeat}';out.mkdir(exist_ok=False)
    t=time.perf_counter()
    with gzip.open(c['frozen_models'][controller],'rb') as f:saved=pickle.load(f)
    book=json.loads(Path(c['codec']).read_text(encoding='utf-8'))
    docs=[json.loads(s) for s in Path(c['documents']).read_text(encoding='utf-8').splitlines()]
    assert len(docs)==216 and len({d['pageid'] for d in docs})==216
    model=FrozenBelief(book,kind,saved,mode,c['epsilon']);del saved,book
    evaluation=[(d['pageid'],model.codec.encode(d['text'])) for d in docs if d['partition']!='TRAIN']
    assert len(evaluation)==88;del docs
    timings={'input_convert_model_prepare':time.perf_counter()-t};t=time.perf_counter()
    with gzip.open(out/'MODEL.pkl.gz','xb',compresslevel=3) as f:pickle.dump(model,f,protocol=5)
    timings['model_save']=time.perf_counter()-t;del model;gc.collect();t=time.perf_counter()
    with gzip.open(out/'MODEL.pkl.gz','rb') as f:model=pickle.load(f)
    timings['model_reload']=time.perf_counter()-t;t=time.perf_counter()
    rows,probabilities,diagnostic=model.predict(evaluation)
    timings['whole_raw_inference']=time.perf_counter()-t;finished=time.perf_counter();cpu=time.process_time()
    with gzip.open(out/'PROBABILITIES.pkl.gz','xb',compresslevel=3) as f:pickle.dump(probabilities,f,protocol=5)
    value={'controller':controller,'kind':kind,'mode':mode,'repeat':repeat,'documents':rows,'diagnostics':diagnostic,
           'events':len(probabilities),'bpc':sum(r['bits'] for r in rows)/len(probabilities),
           'timings':timings,'work_finished_perf_counter':finished,'work_cpu_seconds':cpu,
           'model_bytes':(out/'MODEL.pkl.gz').stat().st_size,'cpu_self_seconds':time.process_time()}
    with (out/'RESULT.json').open('x',encoding='utf-8') as f:json.dump(value,f,indent=2)
    print(json.dumps({k:value[k] for k in ('controller','kind','mode','repeat','events','bpc')}))
if __name__=='__main__':main()
