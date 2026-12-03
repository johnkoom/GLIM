"""Fixed-fixture document exclusion and independent Jamo integration checks."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import json,math
from pathlib import Path
import numpy as np
from excluded import definitions,count_documents,subtract
from routes import FieldCodec
from natural_inputs import prepare_training,records,route_counts
from structure_controls import shuffled_book,jamo_records,assert_same_parent
from jamo_reference import JamoObjective,PARAMETERS
from training import make_objective,score

HERE=Path(__file__).resolve().parent
START=0x110001;EOS=0x110000

def independent_route_counts(documents,codec):
    # Count adjacent Han within a word directly, without parent state machinery.
    low_codes=sorted({code % (2**23) for code in codec.codes})
    index={code:i for i,code in enumerate(low_codes)}
    counts=[{} for _ in range(28)]
    for _,ys in documents:
        previous=None
        for y in ys:
            han=0xAC00<=y<=0xD7A3
            if han and previous is not None:
                source=index[codec.codes[previous-0xAC00] % (2**23)]
                counts[source][y]=counts[source].get(y,0)+1
            previous=y if han else None
    return counts

def main():
    book=json.loads((HERE/'CODEC_INPUT.json').read_text(encoding='utf-8'))
    native=FieldCodec(book);other_book,metadata=shuffled_book(book);shuffled=FieldCodec(other_book)
    ns=definitions(HERE/'parent_source.py',book)
    docs=[(0,[*map(ord,'가각 나낙 가갂'),EOS]),
          (1,[*map(ord,'나각 가낙 나갃'),EOS]),
          (2,[*map(ord,'각나 가각 낙가'),EOS])]
    prepared,full_parent,full_routes=prepare_training(docs,native,ns,count_documents,subtract)
    shuffled_prepared,shuffled_parent,_=prepare_training(docs,shuffled,ns,count_documents,subtract)
    assert full_parent==shuffled_parent
    assert_same_parent(prepared,shuffled_prepared)
    assert set(native.codes)==set(shuffled.codes) and native.codes!=shuffled.codes
    exclusion_error=0.;parent_error=0.;route_checks=0;source_changes=0;route_changes=0
    for codec,observed in ((native,prepared),(shuffled,shuffled_prepared)):
        for held,production in zip(docs,observed):
            remaining=[d for d in docs if d[0]!=held[0]]
            direct_parent=count_documents(remaining,ns)
            direct_routes=independent_route_counts(remaining,codec)
            assert direct_routes==route_counts(remaining,codec,ns)
            removed_parent=subtract(full_parent,count_documents([held],ns))
            assert removed_parent==direct_parent
            direct=records([held],direct_parent,direct_routes,codec,ns)[0]
            assert production['current_word_sources']==direct['current_word_sources']
            assert production['last_han_sources']==direct['last_han_sources']
            state=(START,START,(),());last_han=None
            for y,a,b,current,last in zip(held[1],production['records'],direct['records'],production['current_word_sources'],production['last_han_sources']):
                exclusion_error=max(exclusion_error,abs(a[2]-b[2]),max(abs(x-z) for x,z in zip(a[3],b[3])))
                parent_error=max(parent_error,abs(a[2]-ns['scalar'](direct_parent,state,y)))
                expected=codec.source(state[1]) if state[2] else None
                assert current==(0 if expected is None else expected+1)
                assert last==(0 if last_han is None else last_han+1)
                if codec.source(y) is not None:last_han=codec.source(y)
                state=ns['advance'](state,y);route_checks+=1
    for a,b in zip(prepared,shuffled_prepared):
        for x,y in zip(a['records'],b['records']):
            source_changes+=int(x[1]!=y[1]);route_changes+=int(x[3]!=y[3])
    assert source_changes>0 and route_changes>0
    jamo_prepared=jamo_records(prepared,native)
    reference=JamoObjective()
    zero_bits=reference.evaluate(jamo_prepared,derivatives=False)['raw_bits']
    native_zero_bits=score(make_objective('LEARNED_WRITE'),prepared,'LEARNED_WRITE')['raw_bits']
    zero_error=abs(zero_bits-native_zero_bits)
    reference.theta[:]=[.002*math.sin(i+1) for i in range(PARAMETERS)]
    result=reference.evaluate(jamo_prepared);score_result=reference.evaluate(jamo_prepared,derivatives=False)
    penalty=.5*reference.ridge*float(reference.theta@reference.theta)
    score_error=abs(score_result['raw_bits']+penalty-result['loss_bits_plus_penalty'])
    errors=[];h=1e-5
    for i in range(PARAMETERS):
        old=reference.theta[i]
        reference.theta[i]=old+h;plus=reference.evaluate(jamo_prepared)['loss_bits_plus_penalty']
        reference.theta[i]=old-h;minus=reference.evaluate(jamo_prepared)['loss_bits_plus_penalty']
        reference.theta[i]=old
        errors.append(abs((plus-minus)/(2*h)-result['gradient'][i]))
    assert exclusion_error==0 and parent_error<1e-14
    assert zero_error<1e-10 and score_error<1e-10 and max(errors)<1e-6
    (HERE/'RESULT.json').write_text(json.dumps({'verdict':'PASS_INPUT_STRUCTURE_FIXED_SCOPE',
        'documents':3,'observations_per_representation':sum(len(v[1]) for v in docs),
        'route_observations_checked':route_checks,'document_exclusion_max_difference':exclusion_error,
        'independent_parent_point_max_difference':parent_error,'shuffled_parent_unchanged':True,
        'shuffled_source_changed_events':source_changes,'shuffled_routes_changed_events':route_changes,
        'shuffle':metadata,'jamo_zero_weight_native_difference':zero_error,
        'jamo_score_objective_difference':score_error,'jamo_gradient_coordinates':PARAMETERS,
        'jamo_gradient_max_error':max(errors),'natural_data_reads':0,'fit_runs':0,
        'natural_quality':False,'structural_advantage':False},indent=2),encoding='utf-8')

if __name__=='__main__':main()
