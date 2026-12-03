from pathlib import Path
import sys,json,hashlib,time
from fractions import Fraction
H=Path(__file__).resolve().parent;ROOT=H.parent
sys.path.insert(0,str(ROOT/'_glim_raw_field_constraints_20261011'))
from core import Alphabet,Rule,learn
from boundary import local_distribution,probability
from selection import CaseIndex
start=json.loads((H/'BOUNDARY_START.json').read_text(encoding='utf-8'))
for p,v in start['files'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==v
book=json.loads((ROOT/'_glim_conditional_fields_b114_20261006'/'CODEC.json').read_text(encoding='utf-8-sig'))
a=Alphabet(book);j=Alphabet(book,False)
raw=['가 다 ','기 디 '];prefix='구 '
parent={c:Fraction(1,11172) for c in a.chars}
rule=Rule(learn(raw,a),a);jr=Rule(learn(raw,j),j)
g=local_distribution(rule,prefix,parent);jg=local_distribution(jr,prefix,parent)
assert g==jg=={'두':Fraction(1)}
assert rule.distribution('구 두 ',parent)=={None:Fraction(1)}
assert local_distribution(rule,'구 두 ',parent)=={}
u=Fraction(1,1112065)
for y in [None,'다','라',' ','.']:
    assert probability(y,u,local_distribution(rule,'구 두 ',parent))==u
assert local_distribution(rule,'구 X',parent)=={}
assert probability('두',u,g)>probability('루',u,g)
# Exact normalization of (R+G)/2 over the full Unicode scalar + EOS support.
assert Fraction(1,2)*(1112065*u)+Fraction(1,2)*sum(g.values())==1
untied=[];serial=0
for kind,data in rule.pattern:
    if kind=='literal':untied.append((kind,data));continue
    terms=[]
    for spec in data:
        if spec[0]=='variable':terms.append(('variable',serial));serial+=1
        else:terms.append(spec)
    untied.append((kind,tuple(terms)))
ug=local_distribution(Rule(tuple(untied),a),prefix,parent)
tg=local_distribution(Rule(learn(raw,a,token=True),a),prefix,parent)
assert ug!=g and tg!=g
# Same field-equality mask for these outputs under source '가'; relation changes ratio.
from importlib.util import spec_from_file_location,module_from_spec
spec=spec_from_file_location('kernel',ROOT/'_glim_joint_relation_cell_kernel_20261011'/'kernel.py')
k=module_from_spec(spec);spec.loader.exec_module(k)
part=k.Partition(book,[ord('가')]);assert part.signature(ord('다'))==part.signature(ord('라'))
rg=local_distribution(rule,'가 ',parent)
assert probability('다',u,rg)>probability('라',u,rg)
# Observe only completed fixtures; selection must not compare within a document.
idx=CaseIndex();pairs=[]
for doc,text in enumerate(raw):
    for ch in text:pairs.extend(idx.observe(ch,doc))
    pairs.extend(idx.observe(None,doc))
assert pairs==[(raw[0],raw[1])]
one=CaseIndex();same=[]
for ch in '가 다 가 다 ':same.extend(one.observe(ch,0))
assert same==[]
# API receives no future suffix; identical observed prefix gives identical state.
def before_suffix():
    v=CaseIndex()
    for ch in raw[0]:v.observe(ch,0)
    v.observe(None,0)
    for ch in '기 ':v.observe(ch,1)
    return v.snapshot()
assert before_suffix()==before_suffix()
result={'verdict':'PASS_LOCAL_BOUNDARY_AND_SELECTION_COMPONENT','natural_quality_measured':False,'whole_LM_cost_advantage':False,'end_to_end_bank_integrated':False,'native_jamo_equal':True,'local_completion_returns_base_for_EOS':True,'full_support_mixture_normalized':True,'same_equality_mask_can_receive_different_relation_probabilities':True,'token_and_untied_controls_differ':True,'completed_fixture_pairs':pairs,'fit_count':0,'test_scope':'Reader boundary and fixed completed-case selection; no variable-length bank integration or future-information perturbation end-to-end proof'}
(H/'BOUNDARY_RESULT.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(result,ensure_ascii=True))
