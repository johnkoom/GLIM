from pathlib import Path
from fractions import Fraction
import hashlib,json,time
H=Path(__file__).resolve().parent;t=time.perf_counter()
read=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for name,digest in read(H/'POST_START.json')['files'].items():assert sha(Path(name))==digest
data=read(H.parent/'_glim_raw_variable_rules_20260919'/'BOUNDARY_WITNESS.json');trace=read(H/'TRACE.json');saved=read(H/'RESULT.json')['result']
assert saved['patterns']==[{'left':'','middle':'수가 왔다. ','right':'수는 앉았다.'},{'left':'','middle':'가 왔다. ','right':'는 앉았다.'}]
U=1112065;EOS=0x110000;base=Fraction(1,U);weights=[Fraction(1,3)]*3;at=0
def nextchar(prefix,marker,end):
    if '. ' not in prefix:return None
    cut=prefix.index('. ')+2;first=prefix[:cut]
    if not first.endswith(marker):return None
    x=first[:-len(marker)]
    if not 1<=len(x)<=6:return None
    expected=x+end;seen=prefix[cut:]
    if not expected.startswith(seen):return None
    return ord(expected[len(seen)]) if len(seen)<len(expected) else EOS
for d,text in enumerate(data['train']):
    for i,y in enumerate([ord(c) for c in text]+[EOS]):
        predictions=[nextchar(text[:i],'수가 왔다. ','수는 앉았다.'),nextchar(text[:i],'가 왔다. ','는 앉았다.')]
        ps=[base if z is None else base/2+(Fraction(1,2) if z==y else 0) for z in predictions]+[base]
        p=sum(w*q for w,q in zip(weights,ps));weights=[w*q/p for w,q in zip(weights,ps)]
        row=trace[at];assert row['doc']==d and row['offset']==i and Fraction(row['probability'])==p
        assert [Fraction(v) for v in row['weights_after']]==weights
        at+=1
assert at==51 and [Fraction(v) for v in saved['weights']]==weights
audit={'status':'PASS_INDEPENDENT_RAW_CHARACTER_POSTERIOR_AUDIT','rows_with_EOS':at,'discovery_rerun':False,'seconds_child':time.perf_counter()-t}
with (H/'AUDIT.json').open('x') as f:json.dump(audit,f,indent=2)
print(json.dumps(audit))
