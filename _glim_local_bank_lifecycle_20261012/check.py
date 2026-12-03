from pathlib import Path
import sys,json,hashlib
from fractions import Fraction
H=Path(__file__).resolve().parent;ROOT=H.parent
sys.path.insert(0,str(ROOT/'_glim_raw_field_constraints_20261011'))
from core import Alphabet
from local_bank import LocalBank
start=json.loads((H/'START.json').read_text(encoding='utf-8'))
for p,v in start['files'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==v
book=json.loads((ROOT/'_glim_conditional_fields_b114_20261006'/'CODEC.json').read_text(encoding='utf-8-sig'))
fixture=['가 다 ','기 디 ','구 두 마 ']
def replay(alpha,last,no_binding=False,token=False):
    bank=LocalBank(alpha,no_binding,token);trace=[];third_snapshot=None
    for document,text in enumerate(fixture[:2]+[last]):
        if document==2:third_snapshot=bank.snapshot()
        for y in list(text)+[None]:
            pred=bank.predict();q,r,ps=bank.probabilities(y,pred)
            w=pred[3]
            assert all(None not in g for g in pred[4])
            assert all(sum(g.values(),Fraction(0))==1 for g in pred[4] if g)
            # Entire Unicode + EOS component sums: R=1, active half R + half G=1.
            assert sum(w,Fraction(0))==1
            base=Fraction(1112065*pred[1].get(y,0)+1,1112065*(pred[2]+1))
            assert base==r
            independently=sum((weight*p for weight,p in zip(w,ps)),Fraction(0))
            assert independently==q
            expected=[weight*p/q for weight,p in zip(w,ps)]
            births=len(bank.births)
            row={'document':document,'symbol':y,'prefix':pred[5],
                 'q':str(q),'r':str(r),'ps':[str(p) for p in ps],
                 'before':[str(v) for v in w]}
            bank.observe(y,pred)
            if len(bank.births)==births:assert bank.weights==expected
            else:
                b=bank.births[-1];assert b['before']==[str(x) for x in expected]
                assert bank.weights[1:len(expected)]==expected[1:]
                assert bank.weights[0]==expected[0]/2
                n=len(bank.weights)-len(expected)
                assert bank.weights[len(expected):]==[expected[0]/(2*n)]*n
            row['after']=[str(v) for v in bank.weights];trace.append(row)
    return bank,trace,third_snapshot
native=Alphabet(book);jamo=Alphabet(book,False)
b,t,s=replay(native,fixture[2]);jb,jt,js=replay(jamo,fixture[2])
assert t==jt
assert s['index']['cases'] and len(s['patterns'])>0
ub,ut,us=replay(native,fixture[2],True)
tb,tt,ts=replay(native,fixture[2],False,True)
# Actual intervention: different future suffixes after an identical observed prefix.
b2,t2,s2=replay(native,'구 두 라 ')
assert s==s2
first_diff=next(i for i,(x,y) in enumerate(zip(t,t2)) if x['symbol']!=y['symbol'])
assert t[:first_diff]==t2[:first_diff]
assert t[first_diff]['before']==t2[first_diff]['before']
assert t[first_diff]['prefix']==t2[first_diff]['prefix']
# Old predictions cannot be observed twice.
p=b.predict();b.observe(None,p)
try:b.observe(None,p)
except ValueError:pass
else:raise AssertionError('stale prediction accepted')
assert any(x['q']!=y['q'] for x,y in zip(t,ut))
assert any(x['q']!=y['q'] for x,y in zip(t,tt))
result={'verdict':'PASS_LOCAL_CASE_BIRTH_AND_CHARACTER_CREDIT_COMPONENT',
 'events_per_arm':len(t),'native_jamo_trace_equal':True,
 'future_suffix_intervention_equal_before_divergence':True,
 'new_rule_prior_not_retroactive':True,'stale_prediction_rejected':True,
 'document_EOS_never_emitted_by_local_rule':True,
 'whole_support_normalized_by_component_sum':True,
 'bank_before_third_document':len(s['patterns']),
 'native_final_bank':len(b2.rules),'native_pair_calls':b2.index.pairs,
 'unsupported_alignments':b2.unsupported,'optimizer_fits':0,
 'natural_quality_measured':False,'independent_final_evidence':False,
 'full_frozen_lexical_parent_integrated':False,'whole_LM_cost_advantage':False}
(H/'TRACE.json').write_text(json.dumps({'NATIVE':t,'JAMO':jt,'UNTIED':ut,'TOKEN':tt,'FUTURE_CHANGED':t2},ensure_ascii=False,indent=2),encoding='utf-8')
(H/'BEFORE_THIRD.json').write_text(json.dumps(s,ensure_ascii=False,indent=2),encoding='utf-8')
(H/'RESULT.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result))
