import importlib.util,json,pickle,math,time
from pathlib import Path
from collections import Counter
from model import Codec,LM,M

ROOT=Path(__file__).resolve().parent.parent
def main():
    started=time.perf_counter()
    book=json.loads((ROOT/'_glim_field_compiled_natural_prepared_20261012/CODEC_INPUT.json').read_text(encoding='utf-8'))
    source=ROOT/'_glim_equal_prediction_cost_20261013/engine.py'
    spec=importlib.util.spec_from_file_location('reference_engine',source);ref=importlib.util.module_from_spec(spec);spec.loader.exec_module(ref)
    texts=['가 나 각. 각 나 가\n가 나 각','나 각 가! a b\t각 가 나','값 갑 갚 까.🙂']
    enc=ref.Encoding('INTEGER');counts={};routes={i:Counter() for i in range(28)}
    for text in texts:
        state=(enc.encode(ref.START),enc.encode(ref.START),(),())
        for y in [enc.encode(ord(ch)) for ch in text]+[enc.encode(ref.EOS)]:
            for key in enc.keys(state):counts.setdefault(key,Counter())[y]+=1
            if y>=0 and state[2] and state[1]>=0:
                source_key=enc.fields(state[1])[2];routes.setdefault(source_key,Counter())[y]+=1
            state=enc.advance(state,y)
    baseline=ref.FrozenLM(enc,[(name,key,tuple(c.items())) for (name,key),c in counts.items()],list(routes.items()))
    probe=['각 가! 새로운 글자🙂\n','나 값 가 a\t','']
    raw=[(i,[ord(ch) for ch in text]+[ref.EOS]) for i,text in enumerate(probe)]
    expected=[p for doc,ps in baseline.predict(baseline.encode_documents(raw)) for p in ps]
    results=[]
    for kind in ('GLIM','PACKED','INTEGER'):
        codec=Codec(kind,book)
        all_han=codec.encode(''.join(chr(0xAC00+i) for i in range(11172)))[:-1]
        assert len(set(all_han))==11172
        if kind=='GLIM':assert all_han==book['native58']
        for backend in ('DICT','CSR','RADIX'):
            model=LM(codec,backend)
            for text in texts:model.train_document(codec.encode(text))
            model.finish();model=pickle.loads(pickle.dumps(model,protocol=5))
            documents=[(i,codec.encode(text)) for i,text in enumerate(probe)]
            rows,actual=model.predict(documents)
            error=max(abs(a-b) for a,b in zip(actual,expected));assert error<1e-14
            state=codec.initial()
            for value in codec.encode('가 나')[:-1]:state=codec.advance(state,value)
            observed_nonhan={codec.eos}|{v for text in texts for v in codec.encode(text) if not codec.han(v)}
            tail=codec.encode('\U0010ffff')[0]
            mass=math.fsum(model.probability(state,y) for y in all_han)
            mass+=math.fsum(model.probability(state,y) for y in observed_nonhan)
            mass+=(M-11172-len(observed_nonhan))*model.probability(state,tail)
            assert abs(mass-1)<1e-11, mass
            if model.pool:model.pool.audit_references([r.root for r in list(model.parent.values())+list(model.routes.values())])
            results.append({'kind':kind,'backend':backend,'probability_max_error':error,'whole_alphabet_mass':mass})
    value={'status':'PASS_FULL_LM_FIXTURE','scope':'synthetic integration; not natural quality or speed','cases':results,'wall_seconds':time.perf_counter()-started}
    with Path(__file__).with_name('MODEL_CHECK.json').open('x',encoding='utf-8') as f:json.dump(value,f,indent=2)
    print(json.dumps(value))
if __name__=='__main__':main()
