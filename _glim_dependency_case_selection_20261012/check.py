from pathlib import Path
import sys,json,hashlib
H=Path(__file__).resolve().parent;ROOT=H.parent
sys.path.insert(0,str(ROOT/'_glim_raw_field_constraints_20261011'))
from core import Alphabet
from selector import DependencyCases
from integration import DependencyBank,LocalBank
start=json.loads((H/'START.json').read_text(encoding='utf-8'))
for p,d in start['files'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==d
book=json.loads((ROOT/'_glim_conditional_fields_b114_20261006'/'CODEC.json').read_text(encoding='utf-8-sig'))
a=Alphabet(book);j=Alphabet(book,False)
# Negative has matching literals but no changed cross-word repeated field.
x=DependencyCases(a);assert x.complete('가 ','다 ',0)==[]
assert x.complete('기 ','두 ',1)==[]
positive=x.complete('기 ','디 ',2)
assert len(positive)==1 and positive[0]['past']=='가 다 '
assert x.complete('구 ','두 ',2)==[{'past':'가 다 ','current':'구 두 ','past_document':0,'current_document':2,'variable_dependency_matches':1}]
# Exclusion tradeoff: identical values may be predictive but are omitted by this grammar.
y=DependencyCases(a);y.complete('가 ','다 ',0)
assert y.complete('가 ','다 ',1)==[]
# Eviction actually removes old record IDs from all postings.
e=DependencyCases(a,capacity=1);e.complete('가 ','다 ',0);e.complete('기 ','디 ',1)
assert list(e.records)==[1] and all(set(p)<=set(e.records) for p in e.postings.values())
assert e.entries==sum(len(p) for p in e.postings.values())
fixtures=['가 다 ','기 디 ','구 두 마 ']
def replay(alpha,cls,last):
    b=cls(alpha);trace=[];snapshot=None
    for doc,text in enumerate(fixtures[:2]+[last]):
        if doc==2:snapshot=b.snapshot()
        for symbol in list(text)+[None]:
            pred=b.predict();q,r,ps=b.probabilities(symbol,pred)
            row={'doc':doc,'symbol':symbol,'prefix':pred[5],'weights':[str(v) for v in pred[3]],'q':str(q),'r':str(r)}
            b.observe(symbol,pred);trace.append(row)
    return b,trace,snapshot
b,t,s=replay(a,DependencyBank,fixtures[2]);jb,jt,js=replay(j,DependencyBank,fixtures[2])
assert t==jt and b.index.selections==jb.index.selections
other,ot,os=replay(a,DependencyBank,'구 두 라 ')
assert s==os
first=next(i for i,(r,v) in enumerate(zip(t,ot)) if r['symbol']!=v['symbol'])
assert t[:first]==ot[:first]
assert t[first]['prefix']==ot[first]['prefix'] and t[first]['weights']==ot[first]['weights']
old,oldtrace,olds=replay(a,LocalBank,fixtures[2])
result={'verdict':'PASS_DEPENDENCY_SELECTION_AND_RAW_LIFECYCLE_COMPONENT',
 'native_jamo_selection_and_prediction_equal':True,
 'future_suffix_intervention_equal_before_difference':True,
 'skeleton_only_negative_excluded':True,'cross_field_repetition_positive_retained':True,
 'same_value_case_omitted':True,'eviction_postings_exact':True,
 'dependency_pair_calls':b.index.pairs,'skeleton_pair_calls':old.index.pairs,
 'dependency_bank_size':len(b.rules),'skeleton_bank_size':len(old.rules),
 'events_per_arm':len(t),'natural_quality_measured':False,
 'full_frozen_lexical_parent_integrated':False,'whole_LM_cost_advantage':False}
(H/'TRACE.json').write_text(json.dumps({'NATIVE':t,'JAMO':jt,'FUTURE_CHANGED':ot,'SKELETON':oldtrace},ensure_ascii=False,indent=2),encoding='utf-8')
(H/'SELECTIONS.json').write_text(json.dumps(b.index.selections,ensure_ascii=False,indent=2),encoding='utf-8')
(H/'RESULT.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result))
