from pathlib import Path
import sys,json,hashlib,time,math
from fractions import Fraction
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'_glim_raw_field_constraints_20261011'))
sys.path.insert(0,str(H.parent/'_glim_causal_relation_bank_20261011'))
from core import Alphabet
from adapter import FrozenR,FrozenParentBank
start=json.loads((H/'START.json').read_text())
for name,digest in start['files'].items():assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest
t=time.perf_counter()
root=H.parent;old=root/'_glim_conditional_fields_b114_20261006'
freeze=json.loads((old/'MODEL_FREEZE.json').read_text())
for name in ['PARENT','CODEC']:assert hashlib.sha256((old/(name+'.json')).read_bytes()).hexdigest()==freeze[name]
book=json.loads((old/'CODEC.json').read_text(encoding='utf-8-sig'))
payload=json.loads((old/'PARENT.json').read_text(encoding='utf-8-sig'))
parent=FrozenR(payload,book,root/'_glim_bounded_partition_b111_20261006'/'core.py')
del payload
states=[parent.initial()];s=parent.initial()
for ch in '가 나. 구 ':s=parent.advance(s,ch)
states.append(s)
maximum=0.;han_mass=[]
for s in states:
    view=parent.view(s);assert view.total_mass()==1
    hp=view.han();han_mass.append(str(sum(hp.values(),Fraction(0))))
    for y in list(hp)+[' ','.','Ω',None]:
        p=view.prob(y);assert p>0
        err=abs(float(p)-parent.original_scalar(s,y));maximum=max(maximum,err)
        assert err<1e-12
docs=['가 나.','기 니니.','구 누니.'];arms={}
alignment=root/'_glim_alignment_alternatives_20261011'/'check.py'
for arm,native in [('native',True),('jamo',False)]:
    bank=FrozenParentBank(Alphabet(book,native),alignment,parent)
    rows=[];losses=[];rlosses=[]
    for di,doc in enumerate(docs):
        if di==2:
            with (H/f'{arm.upper()}_BEFORE_THIRD.json').open('x',encoding='utf-8') as f:json.dump(bank.snapshot(),f,ensure_ascii=False,indent=2)
        epoch=tuple(bank.weights);products=[Fraction(1)]*len(epoch);previous_evidence=Fraction(1)
        loss=0.;rloss=0.
        for offset,y in enumerate(list(doc)+[None]):
            prediction=bank.predict();q,r,ps=bank.observe(y,prediction)
            assert abs(float(r)-parent.original_scalar(prediction[3],y))<1e-12
            products=[v*p for v,p in zip(products,ps)]
            evidence=sum((w*p for w,p in zip(epoch,products)),Fraction(0))
            assert q==evidence/previous_evidence
            expected=[w*p/evidence for w,p in zip(epoch,products)]
            actual=[Fraction(v) for v in bank.births[-1]['prior_before']] if y is None else bank.weights
            assert actual==expected
            previous_evidence=evidence
            loss-=math.log2(q);rloss-=math.log2(r)
            rows.append({'document':di,'offset':offset,'observed':y,'q':str(q),'r':str(r),'weights_after_credit':[str(w) for w in actual]})
        losses.append(loss);rlosses.append(rloss)
    assert bank.pair_calls==3 and all(not b['retroactive_credit'] for b in bank.births)
    arms[arm]={'trace':rows,'loss_bits_by_document':losses,'r_only_loss_bits_by_document':rlosses,'births':bank.births,'final_state':bank.snapshot()}
assert arms['native']['trace']==arms['jamo']['trace']
evidence={'B76':json.loads((root/'_glim_native_field_program_b76_20261004'/'RESULT.json').read_text(encoding='utf-8-sig')),'B91':json.loads((root/'_glim_variable_binding_b91_20261004'/'FROZEN_DESCRIPTION.json').read_text(encoding='utf-8-sig'))}
with (H/'STORED_NATURAL_EVIDENCE.json').open('x',encoding='utf-8') as f:json.dump(evidence,f,ensure_ascii=False,indent=2)
result={'verdict':'PASS_FROZEN_LEXICAL_JOINT_PARENT_ADAPTER_COMPONENT','old_parent_model_freeze_verified':True,'reference_scalar_rows':22352,'maximum_absolute_float_reference_difference':maximum,'exact_full_unicode_eos_normalization':True,'han_mass_by_synthetic_state':han_mass,'synthetic_documents':3,'rows_per_arm':17,'arms':{a:{'loss_bits_by_document':v['loss_bits_by_document'],'r_only_loss_bits_by_document':v['r_only_loss_bits_by_document'],'bank_sizes':[b['bank_size'] for b in v['births']]} for a,v in arms.items()},'native_jamo_trace_equal':True,'posterior_cumulative_likelihood_verified':True,'parent_fit_calls':0,'parent_counts_changed':False,'natural_raw_documents_read':0,'natural_quality_measured':False,'priority':'INSUFFICIENT_NATURAL_RELATION_OPPORTUNITY_EVIDENCE','whole_LM_cost_measured':False,'seconds_child':time.perf_counter()-t}
with (H/'TRACE.json').open('x',encoding='utf-8') as f:json.dump(arms,f,ensure_ascii=False,indent=2)
with (H/'RESULT.json').open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
print(json.dumps(result,ensure_ascii=False))
