import time
START=time.perf_counter()
import sys,json,hashlib,gzip,pickle,gc,math
from pathlib import Path
from core import SelectiveLM
HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    stage,kind,policy,seed,shuffle=sys.argv[1:];stage=int(stage);seed=int(seed);shuffle=int(shuffle)
    c=json.loads((HERE/'CONTRACT.json').read_text(encoding='utf-8'))
    assert all(sha(Path(p))==h for p,h in c['inputs'].items())
    assert all(sha(HERE/p)==h for p,h in c['sources'].items())
    label='_'.join(map(str,(stage,kind,policy,seed,shuffle)))
    out=HERE/'output'/label;out.mkdir(exist_ok=False)
    t=time.perf_counter();book=json.loads(Path(c['codec']).read_text(encoding='utf-8'))
    raw=[json.loads(s) for s in Path(c['documents']).read_text(encoding='utf-8').splitlines()]
    assert len(raw)==216 and len({x['pageid'] for x in raw})==216
    model=SelectiveLM(kind,policy,seed,book,bool(shuffle));del book
    train=[(d['pageid'],model.codec.encode(d['text'])) for d in raw if d['partition']=='TRAIN'][:stage]
    evaluation=[(d['pageid'],model.codec.encode(d['text'])) for d in raw if d['partition']!='TRAIN']
    assert len(train)==stage and len(evaluation)==88
    del raw;timings={'read_encode_setup':time.perf_counter()-t};t=time.perf_counter()
    model.train(train);training_diagnostics=model.diagnostics()
    timings['train']=time.perf_counter()-t;t=time.perf_counter()
    with gzip.open(out/'MODEL.pkl.gz','xb',compresslevel=3) as f:pickle.dump(model,f,protocol=5)
    timings['save']=time.perf_counter()-t;del model;gc.collect();t=time.perf_counter()
    with gzip.open(out/'MODEL.pkl.gz','rb') as f:model=pickle.load(f)
    timings['reload']=time.perf_counter()-t
    before=pickle.dumps((model.reward,model.weight,model.last,model.totals,model.clock,model.observations))
    t=time.perf_counter();rows,probabilities,winners=model.predict(evaluation)
    timings['whole_raw_prediction']=time.perf_counter()-t
    assert before==pickle.dumps((model.reward,model.weight,model.last,model.totals,model.clock,model.observations))
    end=time.perf_counter();work_cpu=time.process_time()
    audit_start=time.perf_counter();model.diagnostics()
    with gzip.open(out/'PROBABILITIES.pkl.gz','xb',compresslevel=3) as f:pickle.dump(probabilities,f,protocol=5)
    result={'stage':stage,'kind':kind,'policy':policy,'seed':seed,'shuffle':bool(shuffle),'documents':rows,
            'train_events':sum(len(v) for identity,v in train),'evaluation_events':len(probabilities),
            'bpc':sum(d['bits'] for d in rows)/len(probabilities),'timings':timings,'work_finished_perf_counter':end,
            'work_partial_seconds':end-START,'work_cpu_seconds':work_cpu,'training':training_diagnostics,
            'deployment_winners':winners,'model_bytes':(out/'MODEL.pkl.gz').stat().st_size,
            'audit_save_seconds':time.perf_counter()-audit_start,'cpu_self_seconds':time.process_time()}
    with (out/'RESULT.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    print(json.dumps({k:result[k] for k in ('stage','kind','policy','seed','shuffle','bpc','work_partial_seconds')}))
if __name__=='__main__':main()
