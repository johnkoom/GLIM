from pathlib import Path
from fractions import Fraction
import hashlib,json,math,time
H=Path(__file__).resolve().parent;R=H.parent;t=time.perf_counter()
read=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
start=read(H/'START.json')
for name,digest in start['files'].items():assert sha(Path(name))==digest
data=read(R/'_glim_raw_variable_rules_20260919'/'BOUNDARY_WITNESS.json')
U=0x110000-0x800+1;EOS=0x110000
BASE=Fraction(1,U)

def prediction(prefix,kind):
    marker='수가 왔다. ' if kind=='PARTIAL' else '가 왔다. '
    if '. ' not in prefix:return None
    position=prefix.index('. ')+2;prompt=prefix[:position]
    if not prompt.endswith(marker):return None
    x=prompt[:-len(marker)]
    if not x:return None
    output=x+('수는 앉았다.' if kind=='PARTIAL' else '는 앉았다.')
    seen=prefix[position:]
    if not output.startswith(seen):return None
    return ord(output[len(seen)]) if len(seen)<len(output) else EOS

def probability(expected,y):return BASE if expected is None else BASE/2+(Fraction(1,2) if expected==y else 0)

rows=[];total=0
for text in data['train']:
    left=[];right=[]
    for i,y in enumerate([ord(c) for c in text]+[EOS]):
        a=prediction(text[:i],'PARTIAL');b=prediction(text[:i],'WHOLE')
        # Same branch plus same base means full distributions are equal, not only label probabilities.
        assert a==b
        left.append(probability(a,y));right.append(probability(b,y))
    assert left==right
    loss=math.fsum(-math.log2(float(p)) for p in left)
    rows.append({'raw_symbols_with_EOS':len(left),'full_loss_bits_each':loss,'entire_distributions_equal':True})
    total+=len(left)
prompt=data['prompt'];a=prediction(prompt,'PARTIAL');b=prediction(prompt,'WHOLE')
assert a is None and b==ord('영')
p0=probability(a,b);p1=probability(b,b)
result={'verdict':'FULL_RAW_CREDIT_CANNOT_IDENTIFY_BOUNDARY_IN_REGISTERED_WITNESS',
        'training_documents':len(data['train']),'raw_symbols_with_EOS':total,'documents':rows,
        'existing_prompt':prompt,'partial_expected':a,'whole_expected':b,
        'next_character_probability_partial':str(p0),'next_character_probability_whole':str(p1),
        'no_learning':True,'no_new_data':True,'not_automatic_discovery':True,'seconds_child':time.perf_counter()-t}
with (H/'RESULT.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
print(json.dumps(result))
