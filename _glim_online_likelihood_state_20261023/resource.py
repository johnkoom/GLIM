import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
import json,gzip,pickle,time,hashlib,gc
from pathlib import Path
from runtime import Stream
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
start=time.perf_counter();cpu=time.process_time()
old=ROOT/'_glim_research_reset_20261022'
c=json.loads((old/'CONTRACT.json').read_text(encoding='utf-8'))
selection=json.loads((old/'resource_output/INPUT_SELECTION.json').read_text(encoding='utf-8'))
docs={d['pageid']:d for d in map(json.loads,Path(c['documents']).read_text(encoding='utf-8').splitlines())}
train={i for fold in c['folds'] for i in fold}
ordered=sorted((docs[i] for i in train),key=lambda d:(len(d['text']),d['pageid']))
expected={ordered[i]['pageid'] for i in (len(ordered)//2,int(.9*(len(ordered)-1)),len(ordered)-1)}
assert set(selection['selected'])==expected
book=json.loads(Path(c['codec']).read_text(encoding='utf-8'));rows=[]
out=HERE/'resource_output';out.mkdir(exist_ok=False)
for identity in selection['selected']:
    doc=docs[identity];assert doc['partition']=='TRAIN'
    fold=next(k for k,group in enumerate(c['folds']) if identity in group)
    manifest=json.loads(Path(c['fold_manifests'][fold]).read_text(encoding='utf-8'))
    assert set(manifest['background_ids'])==train-set(c['folds'][fold])
    prior=Path(c['meta_priors'][fold])
    with gzip.open(prior,'rb') as file:saved=pickle.load(file)
    before=time.perf_counter();stream=Stream(book,saved,('NATIVE','JAMO','OUTPUT_ONLY','HAN_MASS'),.1,.3)
    prepare=time.perf_counter()-before
    before=time.perf_counter();scores=stream.document(doc['text']);elapsed=time.perf_counter()-before
    assert len(scores)==len(doc['text'])+1
    assert all(0<p<=1 for event in scores for p in event.values())
    row={'id':identity,'events':len(scores),'fold':fold,'prepare_seconds':prepare,
         'four_mode_stream_seconds':elapsed,'state_bytes':{m:w.nbytes for m,w in stream.weights.items()},
         'prior_sha256':hashlib.sha256(prior.read_bytes()).hexdigest()}
    rows.append(row)
    (out/'PROGRESS.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    del scores,stream,saved;gc.collect()
result={'status':'REPRESENTATIVE_RESOURCE_REHEARSAL_PASS','rows':rows,
        'natural_resource_documents':3,'online_state_updates':True,'eta_selected':False,
        'quality_scores_disclosed':False,'wall_seconds':time.perf_counter()-start,
        'cpu_seconds':time.process_time()-cpu,'documents_sha256':hashlib.sha256(Path(c['documents']).read_bytes()).hexdigest()}
with (out/'RESULT.json').open('x',encoding='utf-8') as file:json.dump(result,file,indent=2)
print(json.dumps(result))
