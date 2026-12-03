"""Changed math only: exact field credit vs independently reused sparse credit."""
import json,sys
from pathlib import Path
import numpy as np
from field_credit import FieldPlan,FieldObjective
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'_glim_scale_campaign_prepared_20261014'))
from core import ObservationLanguage,compile_document,StreamingObjective
sys.path.insert(0,str(ROOT/'_glim_field_compiled_natural_prepared_20261012'))
from routes import FieldCodec
from case import DirectCodec,namespace
from excluded import count_documents
from natural_inputs import records,route_counts

def main():
    book=json.loads((ROOT/'_glim_field_compiled_natural_prepared_20261012'/'CODEC_INPUT.json').read_text(encoding='utf-8'))
    codec=FieldCodec(book);plan=FieldPlan(book);docs=[]
    for text in ('가각 나낙 가갂 123\n끝.','값 새 값 ㄱ!?','', 'a', '\n'):
        rows=[]
        for y in [*map(ord,text),0x110000]:
            source=codec.source(y);atom=codec.codes[y-0xAC00] if source is not None else ('EOS',) if y==0x110000 else ('U',y)
            p=.02;routes=tuple([p]+[.005+.0005*j for j in range(28)]) if source is not None else (p,)*29
            rows.append((atom,source,p,routes))
        docs.append(rows)
    baseline=StreamingObjective([compile_document(d,ObservationLanguage('NATIVE',book)) for d in docs],317)
    theta=np.random.default_rng(20261014).normal(0,.02,317);baseline.theta=theta
    errors=[]
    ordinals={code:i for i,code in enumerate(book['native58'])}
    raw=[(i,[*map(ord,text),0x110000]) for i,text in enumerate(('가 나 다 가라.','기 니 디 기라.',' a\n', ''))]
    native_ns=namespace(book,'NATIVE');native_count=count_documents(raw,native_ns)
    native_prepared=records(raw,native_count,route_counts(raw,codec,native_ns),codec,native_ns)
    for kind in ('NATIVE','INTEGER','PACKED'):
        direct_codec=codec if kind=='NATIVE' else DirectCodec(book,kind)
        direct_docs=[[(direct_codec.codes[ordinals[atom]] if type(atom)==int else atom,source,p,routes) for atom,source,p,routes in d] for d in docs]
        compiled=[plan.compile(d,kind) for d in direct_docs]
        ns=namespace(book,kind);counts=count_documents(raw,ns)
        prepared=records(raw,counts,route_counts(raw,direct_codec,ns),direct_codec,ns)
        for a,b in zip(native_prepared,prepared):
            for ra,rb in zip(a['records'],b['records']):
                assert ra[1]==rb[1] and abs(ra[2]-rb[2])<1e-15 and np.max(np.abs(np.asarray(ra[3])-np.asarray(rb[3])))<1e-15,'DIRECT_PARENT_ROUTE_MISMATCH'
        assert all(codec.source(0xAC00+i)==direct_codec.source(0xAC00+i) for i in range(11172))
        for repeats,learn_write in ((1,True),(7,True),(1,False)):
            ref=StreamingObjective(baseline.documents*repeats,317,learn_write=learn_write);ref.theta=theta.copy()
            model=FieldObjective(compiled*repeats,plan,learn_write=learn_write);model.theta=theta.copy()
            a,b=ref.evaluate(True),model.evaluate(True)
            error=float(np.max(np.abs(a['gradient']-b['gradient'])))
            assert abs(a['raw_bits']-b['raw_bits'])<1e-9 and error<1e-8,(kind,error)
            for i in (0,1,58,126,127,128,190,254,316):
                initial=model.theta[i];eps=1e-5
                model.theta[i]=initial+eps;plus=model.evaluate(True)['loss_bits_plus_penalty']
                model.theta[i]=initial-eps;minus=model.evaluate(True)['loss_bits_plus_penalty'];model.theta[i]=initial
                assert abs((plus-minus)/(2*eps)-b['gradient'][i])<2e-7,(kind,i)
            errors.append({'kind':kind,'documents':len(compiled)*repeats,'learn_write':learn_write,'max_gradient_error':error})
    print(json.dumps({'status':'PASS_CHANGED_MATH_AND_DIRECT_TYPED_PIPELINE_SYNTHETIC_ONLY','checks':errors,'natural_score':0,'fits':0}))
if __name__=='__main__':main()
