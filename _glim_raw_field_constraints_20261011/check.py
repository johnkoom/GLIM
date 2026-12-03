from pathlib import Path
import hashlib,json,time,math
from fractions import Fraction
from core import Alphabet,Rule,learn,prequential,U
H=Path(__file__).resolve().parent
start=json.loads((H/'START.json').read_text())
for name,digest in start['files'].items():assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest
t=time.perf_counter()
book=json.loads((H.parent/'_glim_conditional_fields_b114_20261006'/'CODEC.json').read_text(encoding='utf-8-sig'))
native=Alphabet(book);jamo=Alphabet(book,False)
parent={ch:Fraction(1,11172) for ch in native.chars}
frozen=[];results=[]
for raw,want in [(['가 나.','기 니.'],'누'),(['가 다.','기 디.'],'두')]:
    rules={key:Rule(learn(raw,alpha,token),alpha) for key,alpha,token in [('native',native,False),('jamo',jamo,False),('token',native,True)]}
    frozen.append({'raw':raw,'patterns':{key:rule.pattern for key,rule in rules.items()}})
    distributions={key:rule.distribution('구 ',parent) for key,rule in rules.items()}
    for key,d in distributions.items():assert sum(d.values(),Fraction(0))==1
    assert distributions['native']==distributions['jamo']=={want:Fraction(1)}
    assert distributions['token'][want]==Fraction(1,11172)
    # Independent integer field oracle: output fixed C from first raw target,
    # V from current observed source, T from the constant training target.
    a=ord(raw[0][2])-0xAC00;s=ord('구')-0xAC00
    oracle=chr(0xAC00+(a//588)*588+(s//28%21)*28+a%28)
    assert oracle==want
    for ch in native.chars:
        assert distributions['native'].get(ch,Fraction(0))==Fraction(int(ch==oracle))
    results.append({'raw':raw,'prefix':'구 ','expected':want,'native_probability':str(distributions['native'][want]),'token_probability':str(distributions['token'][want]),'jamo_equal_native':True,'legal_output_rows_audited':11172})
with (H/'MODEL_FREEZE.json').open('x',encoding='utf-8') as f:json.dump(frozen,f,ensure_ascii=False,indent=2)
positive=Rule(learn(['가 나.','기 니.'],native),native)
trace=prequential(positive,'구 누.',parent)
product_q=math.prod(Fraction(row['probability']) for row in trace)
g_doc=Fraction(1,21)
base_doc=U**5
assert product_q==(g_doc+base_doc)/2
bad=prequential(positive,'구 다.',parent)
assert math.prod(Fraction(row['probability']) for row in bad)==base_doc/2
assert bad[2]['weights_after']==['0','1']
negative=Rule(learn(['가 나.','기 두.'],native),native)
nd=negative.distribution('구 ',parent)
assert len(nd)==399 and set(nd.values())=={Fraction(1,399)}
coupled=Rule(learn(['가 가.','니 니.'],native),native)
joint={'가':Fraction(1,3),'니':Fraction(2,3)}
cd=coupled.distribution('',joint)
assert cd==joint and cd.get('기',0)==cd.get('나',0)==0
assert coupled.distribution('니 ',joint)=={'니':Fraction(1)}
fallback=coupled.distribution('구 ',joint)
assert fallback=={'구':Fraction(1)}
try:learn(['가 나.','기 니니.'],native)
except ValueError:unsupported=True
else:raise AssertionError('length mismatch silently accepted')
result={'verdict':'PASS_RAW_ALIGNED_FIELD_RELATION_AND_JOINT_READ_COMPONENT','natural_priority':'INSUFFICIENT_SCOPE_FOR_NATURAL_PRIORITY','positive_cases':results,'full_document_rows':5,'full_document_mixture_probability':str(product_q),'whole_document_mixture_identity_verified':True,'negative_independent_v_outputs':len(nd),'joint_parent_correlations_preserved':True,'zero_compatible_parent_fallback_verified':True,'mismatch_rule_credit_zero_base_support_retained':True,'different_length_unsupported':unsupported,'GLIM58_exclusive_gain':False,'natural_quality_measured':False,'seconds_child':time.perf_counter()-t}
with (H/'TRACE.json').open('x',encoding='utf-8') as f:json.dump({'positive':trace,'mismatch':bad},f,ensure_ascii=False,indent=2)
with (H/'RESULT.json').open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
print(json.dumps(result,ensure_ascii=False))
