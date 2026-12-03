"""Integrated mathematical/implementation checks on fixed synthetic documents."""
import json,sys,math
from pathlib import Path
import numpy as np
from core import ObservationLanguage,compile_document,StreamingObjective,excluded_view,transcode_records
HERE=Path(__file__).resolve().parent;OLD=HERE.parent/'_glim_field_compiled_natural_prepared_20261012'
sys.path.insert(0,str(OLD))
from learner import Objective
from jamo_reference import JamoObjective
from structure_controls import jamo_records
from routes import FieldCodec
from excluded import subtract

def main():
    book=json.loads((OLD/'CODEC_INPUT.json').read_text(encoding='utf-8'));codec=FieldCodec(book)
    docs=[]
    for text in ('가각 나낙 가갂 123\n끝.','새 값 낯선字 ㄱ!'):
        records=[]
        for y in [*map(ord,text),0x110000]:
            source=codec.source(y);atom=codec.codes[y-0xAC00] if source is not None else ('EOS',) if y==0x110000 else ('U',y)
            p=.02;routes=tuple([p]+[.005+.0005*j for j in range(28)]) if source is not None else (p,)*29
            records.append((atom,source,p,routes))
        docs.append(records)
    rng=np.random.default_rng(20261014);logs={}
    for kind in ('NATIVE','JAMO','INTEGER','PACKED_BITS','INTEGER_NATIVE_LANGUAGE','PACKED_NATIVE_LANGUAGE'):
        language=ObservationLanguage(kind,book);compiled=[compile_document(transcode_records(d,language),language) for d in docs];p=compiled[0]['parameters']
        model=StreamingObjective(compiled,p);model.theta=rng.normal(0,.02,p);v=model.evaluate(True)
        dense=StreamingObjective(compiled,p,backend='DENSE');dense.theta=model.theta.copy();d=dense.evaluate(True)
        assert abs(v['raw_bits']-d['raw_bits'])<1e-10 and np.max(np.abs(v['gradient']-d['gradient']))<1e-9
        repeated=StreamingObjective(compiled*7,p);repeated.theta=model.theta.copy();rv=repeated.evaluate(True)
        assert abs(rv['raw_bits']-7*v['raw_bits'])<1e-9
        assert np.max(np.abs(rv['gradient']-(7*(v['gradient']-model.ridge*model.theta)+model.ridge*model.theta)))<1e-8
        for index in sorted(set([0,p//3,p//2,p-1])):
            original=model.theta[index];eps=1e-5
            model.theta[index]=original+eps;a=model.evaluate(True)['loss_bits_plus_penalty']
            model.theta[index]=original-eps;b=model.evaluate(True)['loss_bits_plus_penalty'];model.theta[index]=original
            assert abs((a-b)/(2*eps)-v['gradient'][index])<1e-7
        if kind=='NATIVE':
            old=Objective();old.theta=model.theta.copy();reference=old.loss_gradient(docs)
            assert abs(reference['loss_bits_plus_penalty']-v['loss_bits_plus_penalty'])<1e-10
            assert np.max(np.abs(reference['gradient']-v['gradient']))<1e-9
            native_compiled=compiled
            constant=StreamingObjective(compiled,p,learn_write=False);constant.theta[:127]=model.theta[:127]
            fixed=Objective(learn_write=False);fixed.theta=constant.theta.copy()
            fixed_reference=fixed.loss_gradient(docs);cv=constant.evaluate(True)
            assert abs(fixed_reference['loss_bits_plus_penalty']-cv['loss_bits_plus_penalty'])<1e-10
            assert np.max(np.abs(fixed_reference['gradient']-cv['gradient']))<1e-9
        if kind=='JAMO':
            prepared=jamo_records([{'doc':i,'records':d} for i,d in enumerate(docs)],codec)
            old=JamoObjective();old.theta=model.theta.copy();reference=old.evaluate(prepared)
            assert abs(reference['loss_bits_plus_penalty']-v['loss_bits_plus_penalty'])<1e-10
            assert np.max(np.abs(reference['gradient']-v['gradient']))<1e-9
        if kind in ('INTEGER_NATIVE_LANGUAGE','PACKED_NATIVE_LANGUAGE'):
            for a,b in zip(native_compiled,compiled):
                for field in ('rows','cols','parent','routes','source'):assert np.array_equal(a[field],b[field])
        logs[kind]={'parameters':p,'dense_sparse_equivalence':'PASS','gradient_check':'PASS'}
    full={name:{('a',):({1:3,2:2},5),('b',):({3:1},1),('c',):({4:2},2)} for name in ('U','c1','c2','u','RECENT')}
    held={name:{('a',):({1:2},2),('c',):({4:2},2)} for name in full}
    view=excluded_view(full,held);reference=subtract(full,held)
    for name in full:
        for key in (('a',),('b',),('c',),('absent',)):
            assert view[name].get(key,({},0))==reference[name].get(key,({},0))
    print(json.dumps({'status':'PASS_FIXED_SYNTHETIC_ONLY','language_checks':logs,'streaming_complete_documents':True,'native_jamo_old_reference_gradient_equivalence':True,'lazy_count_subtraction':True,'natural_scores':0,'fits':0},ensure_ascii=False))
if __name__=='__main__':main()
