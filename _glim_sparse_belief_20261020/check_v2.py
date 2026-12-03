"""Compare direct-code execution with original dense records on synthetic text."""
import sys,time,json,gzip,pickle,math,importlib.util,hashlib,gc
from pathlib import Path
import numpy as np
from belief import FrozenBelief
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent

def dense_reference(data,theta,epsilon):
    ps=[];document_bits=[];removed=0.
    for d in data:
        n=d['events'];logits=np.bincount(d['rows'],weights=theta[d['cols']],minlength=2*n)
        gates=1/(1+np.exp(-logits));read=gates[:n];write=gates[n:]
        state=np.zeros(29);state[0]=1.;local=[]
        for i in range(n):
            emitted=read[i]*d['parent'][i]+(1-read[i])*d['routes'][i]
            q=float(state@emitted);local.append(q);state=state*emitted/q
            if d['source'][i]>=0:
                state*=1-write[i];state[int(d['source'][i])+1]+=write[i]
                if epsilon:
                    total=float(state.sum());rank=sorted(range(29),key=lambda j:(-state[j],j));keep=[];mass=0.
                    for j in rank:
                        if state[j]<=0:continue
                        keep.append(j);mass+=state[j]
                        if mass>=total*(1-epsilon):break
                    drop=[j for j in range(29) if j not in keep];delta=float(state[drop].sum())
                    if delta>0:state[drop]=0;state/=mass;removed+=delta
        ps.extend(local);document_bits.append(math.fsum(-math.log2(p) for p in local))
    return ps,document_bits,removed

def main():
    start=time.perf_counter();cpu=time.process_time()
    source=ROOT/'_glim_field_credit_campaign_20261014/case.py'
    sys.path.insert(0,str(source.parent))
    spec=importlib.util.spec_from_file_location('reference_case',source);old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    book=json.loads((ROOT/'_glim_field_compiled_natural_prepared_20261012/CODEC_INPUT.json').read_text(encoding='utf-8'))
    texts=['가 나 각 낙 값 갑. a🙂\n가 나 거 너', ''.join(chr(0xAC00+i%28) for i in range(100)), '각 가\t간 나.\n\n값 갑 갚 까.']
    raw=[(i,[ord(ch) for ch in text]+[0x110000]) for i,text in enumerate(texts)]
    checks=[]
    for controller in ('NATIVE','JAMO'):
        name='NATIVE_FIELD' if controller=='NATIVE' else 'JAMO_SPARSE'
        path=ROOT/f'_glim_field_credit_campaign_20261014/output/stage_128/{name}/MODEL.bin.gz'
        before=hashlib.sha256(path.read_bytes()).hexdigest()
        with gzip.open(path,'rb') as f:saved=pickle.load(f)
        ns=old.namespace(book,controller);codec=old.FieldCodec(book) if controller=='NATIVE' else old.DirectCodec(book,'JAMO')
        prepared=old.records(raw,saved['parent'],saved['relations'],codec,ns)
        data=old.compile_set(prepared,controller,'SPARSE',book,old.FieldPlan(book))
        exact,_,_=dense_reference(data,np.asarray(saved['theta']),0)
        pruned,_,removed=dense_reference(data,np.asarray(saved['theta']),.001)
        for kind in ('GLIM','PACKED','INTEGER'):
            m=FrozenBelief(book,kind,saved,'EXACT_ACTIVE',.001)
            documents=[(i,m.codec.encode(t)) for i,t in enumerate(texts)]
            for mode in ('DENSE','EXACT_ACTIVE','PRUNE'):
                m.mode=mode
                rows,actual,diagnostic=m.predict(documents)
                expected=pruned if mode=='PRUNE' else exact
                error=max(abs(a-b) for a,b in zip(actual,expected));assert len(actual)==len(expected) and error<=1e-12,(controller,kind,mode,error)
                if mode=='PRUNE':assert abs(diagnostic['removed_mass_sum']-removed)<1e-10
                assert diagnostic['source_support_max']<=29
                checks.append({'controller':controller,'kind':kind,'mode':mode,'probability_max_error':error,'support_max':diagnostic['source_support_max'],'removed_mass_sum':diagnostic['removed_mass_sum']})
                print(json.dumps({'controller':controller,'kind':kind,'mode':mode,'max_error':error}),flush=True)
            # Conversion is shared across modes; one actual save/reload per codec/controller.
            reloaded=pickle.loads(pickle.dumps(m));assert reloaded.predict(documents)[1]==actual
            del reloaded,m;gc.collect()
        assert hashlib.sha256(path.read_bytes()).hexdigest()==before
    result={'status':'PASS_ORIGINAL_DENSE_SYNTHETIC_REFERENCE','scope':'synthetic text evaluated with existing frozen parameters; no natural score or speed trial',
            'checks':checks,'child_wall_seconds':time.perf_counter()-start,'child_cpu_seconds':time.process_time()-cpu}
    with (HERE/'CHECK_FINAL.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    print(json.dumps({'status':result['status'],'checks':len(checks),'wall':result['child_wall_seconds']}))
if __name__=='__main__':main()
