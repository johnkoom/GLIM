"""One independently initialized, directly encoded online training and prediction."""
import time
START=time.perf_counter()
import sys,json,pickle,gzip,hashlib,gc
from pathlib import Path
from model import Codec,LM
HERE=Path(__file__).resolve().parent

def main():
    stage,kind,backend,repeat=sys.argv[1:];stage=int(stage)
    contract=json.loads((HERE/'CONTRACT.json').read_text(encoding='utf-8'))
    for path,digest in contract['inputs'].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=digest:raise ValueError('input hash')
    for name,digest in contract['sources'].items():
        if hashlib.sha256((HERE/name).read_bytes()).hexdigest()!=digest:raise ValueError('source hash')
    out=HERE/'output'/f'{stage}_{kind}_{backend}_{repeat}';out.mkdir(exist_ok=False)
    timings={};t=time.perf_counter()
    book=json.loads(Path(contract['codec']).read_text(encoding='utf-8'))
    docs=[json.loads(line) for line in Path(contract['documents']).read_text(encoding='utf-8').splitlines()]
    codec=Codec(kind,book);del book
    selected=[d for d in docs if d['partition']=='TRAIN'][:stage]
    train=[(d['pageid'],codec.encode(d['text'])) for d in selected]
    evaluation=[(d['pageid'],codec.encode(d['text'])) for d in docs if d['partition']!='TRAIN']
    del docs
    timings['input_and_direct_encoding']=time.perf_counter()-t;t=time.perf_counter()
    model=LM(codec,backend)
    for identity,values in train:model.train_document(values)
    model.finish()
    timings['online_training_and_finish']=time.perf_counter()-t
    t=time.perf_counter()
    with gzip.open(out/'model.pkl.gz','xb',compresslevel=3) as f:pickle.dump(model,f,protocol=5)
    timings['save']=time.perf_counter()-t
    del model;gc.collect();t=time.perf_counter()
    with gzip.open(out/'model.pkl.gz','rb') as f:model=pickle.load(f)
    timings['reload']=time.perf_counter()-t;t=time.perf_counter()
    rows,probabilities=model.predict(evaluation)
    timings['whole_raw_prediction']=time.perf_counter()-t
    measured_end=time.perf_counter();work_cpu=time.process_time()
    # Audit work is separately timed but remains inside supervisor total cost.
    t=time.perf_counter();audit={}
    bank=list(model.parent.values())+list(model.routes.values())
    for row in bank:
        if row.total!=sum(v for k,v in row.items()):raise AssertionError('row total')
    if model.pool:
        audit['live_nodes']=model.pool.audit_references([r.root for r in bank])
        audit.update({key:getattr(model.pool,key) for key in ('created','reused','reclaimed')})
    # Decode only for validation after all measured LM work, not to predict.
    reverse={v:0xAC00+i for i,v in enumerate(codec.encode(''.join(chr(0xAC00+i) for i in range(11172)))[:-1])}
    def scalar(value):
        if codec.han(value):return reverse[value]
        if value==codec.eos:return 0x110000
        if value==codec.start:return 0x110001
        return value&codec.mask
    def convert(key):return tuple(convert(x) for x in key) if isinstance(key,tuple) else scalar(key)
    normalized=[]
    for (name,key),row in model.parent.items():normalized.append((name,convert(key),sorted((scalar(k),v) for k,v in row.items())))
    # Route source fields have representation-dependent values, convert through canonical mapping.
    source_ord={codec.fields(codec.encode(chr(0xAC00+i))[0])[2]:i for i in range(28)}
    for source,row in model.routes.items():normalized.append(('ROUTE',(source_ord[source],),sorted((scalar(k),v) for k,v in row.items())))
    normalized.sort(key=lambda x:repr(x[:2]))
    audit['count_digest']=hashlib.sha256(json.dumps(normalized,separators=(',',':')).encode()).hexdigest()
    with gzip.open(out/'probabilities.pkl.gz','xb',compresslevel=3) as f:pickle.dump(probabilities,f,protocol=5)
    audit['audit_seconds']=time.perf_counter()-t
    result={'stage':stage,'kind':kind,'backend':backend,'repeat':int(repeat),'timings':timings,
            'measured_work_seconds':measured_end-START,'work_finished_perf_counter':measured_end,'train_events':sum(len(v) for d,v in train),
            'evaluation_events':len(probabilities),'documents':rows,'audit':audit,
            'model_bytes':(out/'model.pkl.gz').stat().st_size,'process_partial_seconds':time.perf_counter()-START,
            'cpu_self_seconds':time.process_time(),'work_cpu_seconds':work_cpu}
    with (out/'RESULT.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    print(json.dumps({k:result[k] for k in ('stage','kind','backend','repeat','measured_work_seconds')}))
if __name__=='__main__':main()
