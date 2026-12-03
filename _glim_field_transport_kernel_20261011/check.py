from pathlib import Path
from fractions import Fraction
import hashlib,json,time
from transport import Codec,compose,integer_copy
H=Path(__file__).resolve().parent;R=H.parent;t=time.perf_counter()
read=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
codec_path=R/'_glim_conditional_fields_b114_20261006'/'CODEC.json'
codec=Codec(read(codec_path));mass=[i%17+1 for i in range(11172)];total=sum(mass)
checks=[]
for anchor_index in (0,11171):
    anchor=codec.words[anchor_index]
    for subset in range(8):
        program=codec.program(subset,anchor);out=codec.push(mass,program);control=[0]*11172
        for i,value in enumerate(mass):control[integer_copy(i,subset,anchor_index)]+=value
        assert out==control and sum(out)==total
        index=codec.index(mass,program)
        assert [codec.query(w,program,index) for w in codec.words]==out
        assert codec.push(out,program)==out
        checks.append({'anchor':anchor_index,'subset':subset,'index_entries':len(index),'nonzero_outputs':sum(v>0 for v in out)})
programs=[codec.program(s,codec.words[a]) for s,a in ((1,0),(1,11171),(2,0),(4,11171))]
for a,b in ((0,1),(1,0),(0,2),(2,3)):
    first,second=programs[a],programs[b]
    assert codec.push(codec.push(mass,first),second)==codec.push(mass,compose(first,second))
assert compose(compose(programs[0],programs[2]),programs[3])==compose(programs[0],compose(programs[2],programs[3]))
left=codec.push(mass,compose(programs[0],programs[1]));right=codec.push(mass,compose(programs[1],programs[0]))
assert left!=right
joint=[0]*11172
joint[0]=3;joint[1*588+1*28+1]=5
copyc=codec.program(1,codec.words[2*588])
out=codec.push(joint,copyc)
assert out[2*588]==3 and out[2*588+28+1]==5
assert out[2*588+1]==out[2*588+28]==0
independent_cross=Fraction(3,8)*Fraction(5,8)
assert independent_cross>0
# A donor at C0,V0,T0 moves to previously zero C2,V0,T0.
donor=[0]*11172;donor[0]=1
shifted=codec.push(donor,copyc)
assert donor[1176]==0 and shifted[1176]==1
# Positive full-support residual remains positive after COPY.
combined=[a+b for a,b in zip(mass,codec.push(mass,copyc))]
assert all(v>0 for v in combined) and sum(combined)==2*total
nonhan={'space':7,'EOS':11}
assert sum(combined)+2*sum(nonhan.values())==2*(total+sum(nonhan.values()))
# Transport can alter a local-to-local odds ratio (two C classes).
p0=[Fraction(9,10),Fraction(1,10)];p1=[Fraction(1,2),Fraction(1,2)]
q0=[p0[0]/2,p0[1]/2+Fraction(1,2)];q1=[p1[0]/2,p1[1]/2+Fraction(1,2)]
before=(p1[1]/p1[0])/(p0[1]/p0[0]);after=(q1[1]/q1[0])/(q0[1]/q0[0])
assert before!=after
rejects=0
for action in (lambda:codec.program(8,codec.words[0]),lambda:codec.program(1,-1),lambda:codec.apply(-1,programs[0])):
    try:action()
    except ValueError:rejects+=1
assert rejects==3
result={'status':'PASS_EXACT_FIELD_TRANSPORT_COMPONENT_ONLY','full_codec_cardinality':11172,'program_checks':checks,
        'integer_control_exact':True,'joint_correlation_preserved':True,'marginal_product_false_cross_probability':str(independent_cross),
        'new_output_fixture':{'old_mass':0,'transported_mass':1},'residual_full_support':True,
        'odds_counterexample_before':str(before),'odds_counterexample_after':str(after),
        'composition_checks':4,'noncommuting_same_field':True,'invalid_input_rejects':rejects,
        'fit_calls':0,'learned_relation':False,'natural_evidence':False,'GLIM_exclusive_quality':False,'whole_cost_win':False,
        'seconds_child':time.perf_counter()-t,'codec_sha256':hashlib.sha256(codec_path.read_bytes()).hexdigest()}
with (H/'RESULT.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
print(json.dumps(result))
