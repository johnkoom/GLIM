from pathlib import Path
from fractions import Fraction
import ast,hashlib,json,math,time
H=Path(__file__).resolve().parent;R=H.parent;t=time.perf_counter()
read=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for name,digest in read(H/'START.json')['files'].items():assert sha(Path(name))==digest
prior=R/'_glim_boundary_birth_posterior_20261011'/'check.py'
nodes=[n for n in ast.parse(prior.read_text(encoding='utf-8')).body if isinstance(n,ast.FunctionDef) and n.name in ('bindings','discover','branches','prob')]
assert len(nodes)==4
U=1112065;EOS=-0x110001;BASE=Fraction(1,U)
scope={'Fraction':Fraction,'BASE':BASE,'EOS':EOS}
exec(compile(ast.Module(nodes,type_ignores=[]),'verified_boundary_functions','exec'),scope)
encode=lambda s:tuple(-(ord(c)+1) for c in s)
decode=lambda seq:''.join(chr(-v-1) for v in seq)

class StreamLearner:
    def __init__(self):self.history=[];self.patterns=[];self.weights=[Fraction(1)];self.birth_calls=0
    def observe_complete_document(self,text):
        self.history.append(encode(text))
        if len(self.history)==2:
            self.patterns=scope['discover'](self.history);assert len(self.patterns)==2
            self.weights=[Fraction(1,2*len(self.patterns))]*len(self.patterns)+[Fraction(1,2)]
            self.birth_calls+=1
    def snapshot(self):return {'patterns':[[decode(x) for x in p] for p in self.patterns],'weights':[str(w) for w in self.weights],'completed_documents':len(self.history),'birth_calls':self.birth_calls}
    def predict(self,prefix,y):
        ps=[scope['prob'](scope['branches'](p,encode(prefix)),y) for p in self.patterns]+[BASE]
        return sum(w*p for w,p in zip(self.weights,ps)),ps
    def update(self,ps,p):self.weights=[w*q/p for w,q in zip(self.weights,ps)];assert sum(self.weights)==1

data=read(R/'_glim_raw_variable_rules_20260919'/'BOUNDARY_WITNESS.json')
stream=StreamLearner();early_rows=0
for text in data['train'][:2]:
    for i,y in enumerate(list(encode(text))+[EOS]):
        p,ps=stream.predict(text[:i],y);assert p==BASE and stream.patterns==[]
        stream.update(ps,p);early_rows+=1
    stream.observe_complete_document(text)
birth=stream.snapshot()
assert early_rows==34 and birth['weights']==['1/4','1/4','1/2']
with (H/'BIRTH_FREEZE.json').open('x',encoding='utf-8') as f:json.dump(birth,f,indent=2)
third=data['train'][2];trace=[];loss=0.
for i,y in enumerate(list(encode(third))+[EOS]):
    p,ps=stream.predict(third[:i],y)
    # Independent raw marker parser, using names only for decoding a fixed discovered model.
    def independent(marker,tail):
        prefix=third[:i]
        if '. ' not in prefix:return BASE
        cut=prefix.index('. ')+2;first=prefix[:cut]
        if not first.endswith(marker):return BASE
        value=first[:-len(marker)];expected=value+tail;seen=prefix[cut:]
        if not expected.startswith(seen):return BASE
        next_y=-(ord(expected[len(seen)])+1) if len(seen)<len(expected) else EOS
        return BASE/2+(Fraction(1,2) if next_y==y else 0)
    expected_ps=[independent('수가 왔다. ','수는 앉았다.'),independent('가 왔다. ','는 앉았다.'),BASE]
    assert ps==expected_ps
    before=stream.weights[:];stream.update(ps,p)
    assert stream.weights==[w*q/p for w,q in zip(before,expected_ps)]
    trace.append({'offset':i,'probability_before_observation':str(p),'weights_after':[str(w) for w in stream.weights]})
    loss-=math.log2(float(p))
assert stream.birth_calls==1 and stream.weights[0]==stream.weights[1]
# Only past complete documents enter the API before either prospective third string.
counter=StreamLearner()
for text in data['train'][:2]:counter.observe_complete_document(text)
changed_third='가'+third[1:]
assert changed_third!=third and counter.snapshot()==birth
result={'verdict':'PASS_PAST_ONLY_BIRTH_WITHOUT_RETROACTIVE_CREDIT_COMPONENT',
        'past_uniform_rows':early_rows,'birth':birth,'prospective_document_rows':len(trace),
        'prospective_existing_document_loss_bits':loss,'final_weights':[str(w) for w in stream.weights],
        'counterfactual_future_cannot_change_birth':True,'patterns_not_reselected_after_third':True,
        'not_unexposed_quality_evidence':True,'GLIM_structural_gain':False,'seconds_child':time.perf_counter()-t}
with (H/'TRACE.json').open('x') as f:json.dump(trace,f,indent=2)
with (H/'RESULT.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps(result))
