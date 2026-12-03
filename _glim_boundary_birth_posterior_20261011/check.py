from pathlib import Path
from fractions import Fraction
import hashlib,json,math,time
H=Path(__file__).resolve().parent;R=H.parent;t=time.perf_counter()
read=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for p,digest in read(H/'START.json')['files'].items():assert sha(Path(p))==digest
data=read(R/'_glim_raw_variable_rules_20260919'/'BOUNDARY_WITNESS.json');book=read(R/'_glim_conditional_fields_b114_20261006'/'CODEC.json')
EOS=-0x110001;U=0x110000-0x800+1;BASE=Fraction(1,U)

def coding(kind):
    def encode(s):return tuple(book['native58'][ord(c)-44032] if kind=='TRUE' and 44032<=ord(c)<=55203 else -(ord(c)+1) for c in s)
    inv={v:44032+i for i,v in enumerate(book['native58'])}
    def decode(seq):return ''.join(chr(inv[v] if v>=0 else -v-1) for v in seq)
    return encode,decode

def bindings(pattern,doc):
    a,b,c=pattern;answer=[]
    if doc[:len(a)]!=a:return answer
    for n in range(1,7):
        x=doc[len(a):len(a)+n]
        if len(x)==n and a+x+b+x+c==doc:answer.append(x)
    return answer

def discover(docs):
    first=docs[0];candidates={}
    for i in range(len(first)):
        for n in range(1,min(6,len(first)-i)+1):
            x=first[i:i+n]
            for j in range(i+n,len(first)-n+1):
                if first[j:j+n]!=x:continue
                pattern=(first[:i],first[i+n:j],first[j+n:])
                values=[bindings(pattern,doc) for doc in docs]
                if all(values) and len({v for vs in values for v in vs})>=2:candidates[pattern]=None
    assert len(candidates)<=64,'PATTERN_CAP'
    return list(candidates)

def branches(pattern,prefix):
    a,b,c=pattern;out=[]
    if prefix[:len(a)]!=a:return out
    for n in range(1,7):
        end=len(a)+n+len(b)
        if len(prefix)<end:continue
        x=prefix[len(a):len(a)+n]
        if prefix[:end]!=a+x+b:continue
        suffix=x+c+(EOS,);seen=prefix[end:]
        if len(seen)<len(suffix) and suffix[:len(seen)]==seen:out.append(suffix[len(seen)])
    assert len(out)<=64,'BINDING_CAP'
    return out

def prob(nexts,y):return BASE if not nexts else BASE/2+Fraction(nexts.count(y),2*len(nexts))

def execute(kind):
    encode,decode=coding(kind);docs=[encode(s) for s in data['train']]
    patterns=discover(docs);assert patterns
    labels=[{'left':decode(a),'middle':decode(b),'right':decode(c)} for a,b,c in patterns]
    weights=[Fraction(1,len(patterns)+1)]*(len(patterns)+1);trace=[];rawloss=0.
    for d,doc in enumerate(docs):
        for i,y in enumerate(doc+(EOS,)):
            prefix=doc[:i]
            bs=[branches(p,prefix) for p in patterns]
            likelihood=[prob(v,y) for v in bs]+[BASE]
            predicted=sum(w*p for w,p in zip(weights,likelihood))
            assert predicted>0
            for v in bs:
                # uniform mass .5 plus sparse mass .5, or full uniform.
                assert (Fraction(1,2)+sum(Fraction(v.count(z),2*len(v)) for z in set(v)) if v else Fraction(1))==1
            rawloss-=math.log2(float(predicted))
            before=weights[:];weights=[w*p/predicted for w,p in zip(weights,likelihood)]
            assert sum(weights)==1
            trace.append({'doc':d,'offset':i,'probability':str(predicted),'weights_after':[str(w) for w in weights]})
    frozen=weights[:];prompt=encode(data['prompt']);bs=[branches(p,prompt) for p in patterns]
    sparse={}
    for w,values in zip(weights,bs):
        for z in set(values):sparse[z]=sparse.get(z,Fraction(0))+w*Fraction(values.count(z),2*len(values))
    uniform_weight=weights[-1]+sum(w*(Fraction(1,2) if v else 1) for w,v in zip(weights,bs))
    assert uniform_weight+sum(sparse.values())==1 and frozen==weights
    report={'patterns':labels,'weights':[str(w) for w in weights],'weights_float':[float(w) for w in weights],
            'training_raw_loss_bits':rawloss,'prompt_branches':[[decode((z,)) for z in v] for v in bs],
            'prompt_uniform_weight':str(uniform_weight),'prompt_sparse':{decode((z,)):str(v) for z,v in sparse.items()},'trace':trace}
    return report

true=execute('TRUE');token=execute('TOKEN');assert true==token
patterns=true['patterns']
narrow=patterns.index({'left':'','middle':'수가 왔다. ','right':'수는 앉았다.'})
wide=patterns.index({'left':'','middle':'가 왔다. ','right':'는 앉았다.'})
assert true['weights'][narrow]==true['weights'][wide]
assert true['prompt_branches'][narrow]==[] and true['prompt_branches'][wide]==['영']
with (H/'TRACE.json').open('x',encoding='utf-8') as f:json.dump(true.pop('trace'),f,indent=2)
out={'verdict':'PASS_AUTOMATIC_BOUNDARY_ALTERNATIVES_AND_RAW_POSTERIOR_COMPONENT',
     'discovery_runs':2,'patterns_found':len(patterns),'result':true,
     'representation_equal':True,'boundary_identified':False,'new_document_quality':False,'GLIM_structural_gain':False,
     'seconds_child':time.perf_counter()-t}
with (H/'RESULT.json').open('x',encoding='utf-8') as f:json.dump(out,f,indent=2)
print(json.dumps(out))
