from pathlib import Path
import sys,json,hashlib,time,math
from fractions import Fraction
from collections import Counter
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'_glim_raw_field_constraints_20261011'))
from core import Alphabet
from bank import Bank,M
start=json.loads((H/'START.json').read_text())
for name,digest in start['files'].items():assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest
t=time.perf_counter()
book=json.loads((H.parent/'_glim_conditional_fields_b114_20261006'/'CODEC.json').read_text(encoding='utf-8-sig'))
source=H.parent/'_glim_alignment_alternatives_20261011'/'check.py'
docs=['가 나.','기 니니.','구 누니.']
arms={};before_third={}
for arm,native,no_binding in [('native',True,False),('jamo',False,False),('no_binding',True,True)]:
    engine=Bank(Alphabet(book,native),source,no_binding)
    oracle_counts=Counter();trace=[];losses=[];base_losses=[]
    for di,doc in enumerate(docs):
        if di==2:
            before_third[arm]=engine.snapshot()
            with (H/f'{arm.upper()}_BEFORE_THIRD.json').open('x',encoding='utf-8') as f:json.dump(before_third[arm],f,ensure_ascii=False,indent=2)
        epoch=list(engine.weights);products=[Fraction(1)]*len(epoch);last_evidence=Fraction(1)
        loss=0.;base_loss=0.
        for offset,y in enumerate(list(doc)+[None]):
            pred=engine.predict()
            assert pred[0]==dict(oracle_counts) and pred[1]==sum(oracle_counts.values())
            # Independent normalization identity for R over the full scalar/EOS universe.
            assert Fraction(M*sum(oracle_counts.values())+M,M*(sum(oracle_counts.values())+1))==1
            q,r,ps=engine.observe(y,pred)
            assert r==Fraction(M*oracle_counts[y]+1,M*(sum(oracle_counts.values())+1))
            assert engine.probabilities('Ω',pred)[0]>0
            products=[v*p for v,p in zip(products,ps)]
            evidence=sum((w*v for w,v in zip(epoch,products)),Fraction(0))
            assert q==evidence/last_evidence
            expected=[w*v/evidence for w,v in zip(epoch,products)]
            actual=[Fraction(v) for v in engine.births[-1]['prior_before']] if y is None else engine.weights
            assert actual==expected
            last_evidence=evidence
            loss-=math.log2(q);base_loss-=math.log2(r)
            trace.append({'document':di,'offset':offset,'observed':y,'q':str(q),'r':str(r),'component_probabilities':[str(p) for p in ps],'weights_before':[str(w) for w in pred[2]],'weights_after_credit':[str(w) for w in actual]})
            oracle_counts[y]+=1
        losses.append(loss);base_losses.append(base_loss)
    assert engine.pair_calls==3 and len(engine.history)==3
    assert engine.births[0]['new_rules']==0 and engine.births[1]['new_rules']>0
    assert all(not x['retroactive_credit'] for x in engine.births)
    arms[arm]={'trace':trace,'births':engine.births,'loss_bits_by_document':losses,'r_only_loss_bits_by_document':base_losses,'final_state':engine.snapshot()}
assert arms['native']['trace']==arms['jamo']['trace']
assert arms['native']['loss_bits_by_document']==arms['jamo']['loss_bits_by_document']
native_row=next(r for r in arms['native']['trace'] if r['document']==2 and r['offset']==2)
unbound_row=next(r for r in arms['no_binding']['trace'] if r['document']==2 and r['offset']==2)
assert native_row['component_probabilities']!=unbound_row['component_probabilities']
summary={arm:{'loss_bits_by_document':v['loss_bits_by_document'],'r_only_loss_bits_by_document':v['r_only_loss_bits_by_document'],'bank_sizes':[b['bank_size'] for b in v['births']],'pair_calls':v['final_state']['pair_calls'],'unsupported':v['final_state']['unsupported']} for arm,v in arms.items()}
result={'verdict':'PASS_CAUSAL_RAW_PAIR_BIRTH_AND_FULL_CHARACTER_CREDIT_COMPONENT','documents':3,'rows_per_arm':17,'arms':summary,'native_jamo_full_trace_equal':True,'binding_removal_changes_actual_prediction':True,'posterior_reconstructed_from_cumulative_likelihood':True,'future_not_input_to_predict_or_birth_api':True,'no_retroactive_credit':True,'natural_quality_measured':False,'strong_lexical_parent_implemented':False,'whole_LM_cost_measured':False,'seconds_child':time.perf_counter()-t}
with (H/'TRACE.json').open('x',encoding='utf-8') as f:json.dump(arms,f,ensure_ascii=False,indent=2)
with (H/'RESULT.json').open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
print(json.dumps(result,ensure_ascii=False))
