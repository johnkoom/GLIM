import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import json,gzip,pickle,time,gc,math
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from runtime import Stream,MODES
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
start=time.perf_counter();cpu=time.process_time()
book=json.loads((ROOT/'_glim_field_compiled_natural_prepared_20261012/CODEC_INPUT.json').read_text(encoding='utf-8'))
with gzip.open(ROOT/'_glim_field_credit_campaign_20261014/output/stage_128/JAMO_SPARSE/MODEL.bin.gz','rb') as file:saved=pickle.load(file)
texts=[' A가 나! 가라 다나 가마 A가?\n힣과 각값🙂','힣 A가! 나다?']
out=HERE/'rehearsal_output';out.mkdir(exist_ok=False)
reference=None;codec_error=0.;reset_error=0.;compiler_error=0.
for codec in ('GLIM','PACKED','INTEGER'):
    stream=Stream(book,saved,MODES,.1,.3,codec)
    before=stream.document(texts[0]);stream.document(texts[1]);after=stream.document(texts[0])
    reset_error=max(reset_error,max(abs(a[m]-b[m]) for a,b in zip(before,after) for m in a))
    assert reset_error<1e-12
    if reference is None:reference=before
    else:codec_error=max(codec_error,max(abs(a[m]-b[m]) for a,b in zip(reference,before) for m in a))
    assert codec_error<1e-12
    # Independent scalar-source compiler for the actual past two characters.
    past=[None,None];stream.reset();native=stream.features['NATIVE']
    for scalar,value in zip([*map(ord,texts[0]),0x110000],stream.engine.codec.encode(texts[0])):
        expected=np.zeros(127);expected[-1]=1
        for slot,cp in enumerate(past):
            if cp is None:category=4
            elif cp==0x110000:category=3
            elif 0xac00<=cp<=0xd7a3:
                category=0;code=book['native58'][cp-0xac00]
                for bit in range(58):expected[slot*63+bit]=((code>>bit)&1)/native.scale
            else:
                category=2 if chr(cp).isspace() else 1
                for bit in range(21):expected[slot*63+bit]=((cp>>bit)&1)/np.sqrt(10.5)
            expected[slot*63+58+category]=1
        compiler_error=max(compiler_error,float(np.max(np.abs(expected-native.context(stream.past)))))
        stream.step(value);past=[past[1],scalar]
    assert compiler_error<1e-12
    metadata=stream.model();model_path=out/f'{codec}.json'
    model_path.write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    loaded=json.loads(model_path.read_text(encoding='utf-8'))
    replay=Stream(book,saved,loaded['modes'],loaded['eta'],loaded['cache_lambda'],loaded['codec'])
    assert replay.model()==metadata
    restored=replay.document(texts[1]);original=stream.document(texts[1])
    assert all(abs(a[m]-b[m])<1e-12 for a,b in zip(restored,original) for m in a)
    del stream,replay;gc.collect()
# Future suffix replacement through the real compiler and prior must preserve prefix.
stream=Stream(book,saved,MODES,.1,.3)
prefix=' A가 나! '
a=stream.document(prefix+'가라');b=stream.document(prefix+'힣🙂')
assert all(abs(x[m]-y[m])<1e-12 for x,y in zip(a[:len(prefix)],b[:len(prefix)]) for m in x)
# Individual non-Han probabilities retain their prior ratio for the same state.
stream.reset();stream.document('가가 나')
engine=stream.engine;grid,h=engine.full_han()
y1,y2=engine.codec.encode('!A')[:-1]
p1=engine.probability(y1)[0];p2=engine.probability(y2)[0]
from state import distribution
f=stream.features['NATIVE'];base=np.r_[grid.ravel(),1-h]
_,_,lp=distribution(stream.weights['NATIVE'],f.context(stream.past),f.psi,base)
a1=float(np.exp(lp[-1]))*p1/(1-h);a2=float(np.exp(lp[-1]))*p2/(1-h)
ratio_error=abs(a1/a2-p1/p2);assert ratio_error<1e-12
result={'status':'SYNTHETIC_CONTROLS_RESET_CHECKPOINT_PASS','modes':list(MODES),
        'codec_probability_max_error':codec_error,'reset_probability_max_error':reset_error,
        'context_compiler_error':compiler_error,'outside_ratio_error':ratio_error,
        'natural_documents':0,'eta_selected':False,'whole_natural_rehearsal_complete':False,
        'wall_seconds':time.perf_counter()-start,'cpu_seconds':time.process_time()-cpu}
with (out/'RESULT.json').open('x',encoding='utf-8') as file:json.dump(result,file,indent=2)
print(json.dumps(result))
