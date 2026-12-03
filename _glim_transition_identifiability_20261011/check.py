from pathlib import Path
from collections import Counter
import hashlib, importlib.util, json, math, time

H=Path(__file__).resolve().parent; R=H.parent; t0=time.perf_counter()
OLD=R/'_glim_cross_local_response_learning_20261011'
read=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
closure=read(OLD/'CLOSURE.json')
known={x['path']:x['sha256'] for x in closure['files']}
inputs=[OLD/'core.py', OLD/'MODELS.json', OLD/'TRACES.json', OLD/'POSITIVE_ROWS.json',
        R/'_glim_word_clock_learning_diagnostic_20261009'/'TRAIN_ROWS.json']
for p in inputs[:4]:assert sha(p)==known[str(p)]
prior=read(inputs[-1].parent/'CLOSURE.json')
assert sha(inputs[-1])=={x['path']:x['sha256'] for x in prior['files']}[str(inputs[-1])]
spec=importlib.util.spec_from_file_location('frozen_core',inputs[0]);core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)
train=read(inputs[-1]);bundle=read(inputs[1]);local=bundle['local_descriptor']
assert len(train)==4 and sum(map(len,train))==1796
descriptors=[dict(local,table=k) for k in (10,17)]

def independent(doc,table):
    q=0;validity=[];started=False;valid=True;bit=0;result=[]
    for row in doc:
        result.append(q if len(validity)>=2 and all(validity[-2:]) else None)
        y=row['y']
        if y==core.EOS:started=False;valid=True;bit=0;continue
        if y==32:
            event=bit if started and valid else 2 if started else 3
            if event!=3:q=(table>>(3*q+event))&1
            validity.append(started and valid);started=False;valid=True;bit=0
        else:
            started=True
            if not 44032<=y<=55203:valid=False
            else:bit=(row['observed_code']>>1)&1
    return result

lv=core.walk(train,local)
mv=[core.walk(train,d) for d in descriptors]
for k,values in zip((10,17),mv):assert values==[independent(doc,k) for doc in train]
hist=[];bydoc=[]
for d,doc in enumerate(train):
    ds=[]
    for values in mv:
        ds.append(Counter((l,m,row['c']) for row,l,m in zip(doc,lv[d],values[d]) if row['c']>=0 and l is not None))
    hist.append(ds)
    bydoc.append(Counter((l,row['c']) for row,l in zip(doc,lv[d]) if row['c']>=0 and l is not None))
mismatches=[]
for d,(a,b) in enumerate(hist):
    for l in (0,1):
        for m in (0,1):
            for c in range(19):
                if b[l,m,c]!=a[l,1-m,c]:mismatches.append([d,l,m,c,a[l,1-m,c],b[l,m,c]])

def loss(table_index,alpha,beta):
    parts=[]
    for d,doc in enumerate(train):
        for row,l,m in zip(doc,lv[d],mv[table_index][d]):
            p=row['fixed_probability']
            if row['c']>=0 and l is not None:
                a=[bundle['local_counts'][l][c]-bydoc[d][l,c] for c in range(19)]
                p0=[(v+64/19)/(sum(a)+64) for v in a]
                z=[math.log(p0[c])+alpha[c]+(2*m-1)*beta[c] for c in range(19)]
                top=max(z);weights=[math.exp(v-top) for v in z];pc=weights[row['c']]/sum(weights)
                p=.5*(.9/11172+.9/588*pc)
            parts.append(-math.log2(p))
    return math.fsum(parts)+2*math.fsum(v*v for v in alpha+beta)

fixtures=[]
for scale in (0.,.125,.75):
    alpha=[scale*(c-9)/19 for c in range(19)];beta=[scale*((c%5)-2) for c in range(19)]
    a=loss(0,alpha,beta);b=loss(1,alpha,[-v for v in beta])
    fixtures.append({'scale':scale,'objective_10':a,'objective_17_beta_reversed':b,'error_bits':abs(a-b)})

data=read(inputs[3]);witness=[]
for n,doc,offsets in zip(data['lengths'],data['documents'],data['target_offsets']):
    states=[core.walk([doc],desc)[0] for desc in descriptors]
    for k,values in zip((10,17),states):assert values==independent(doc,k)
    witness.append({'length':n,'targets':len(offsets),
                    'same_state':sum(states[0][i]==states[1][i] for i in offsets),
                    'opposite_state':sum(states[0][i]!=states[1][i] for i in offsets)})
traces=read(inputs[2])['REC'];scores={x['descriptor']['table']:x['score'] for x in traces}
exact=not mismatches
result={'status':'EXACT_TRAINING_OBJECTIVE_SYMMETRY' if exact else 'SYMMETRY_NOT_ESTABLISHED',
        'train_documents':4,'raw_symbols':1796,'exact_count_mismatches':mismatches,
        'fixture_objectives':fixtures,'existing_fit_score_10':scores[10], 'existing_fit_score_17':scores[17],
        'pretarget_state_comparison':witness,
        'table_10_transitions':[[core.transition(q,e,10) for e in range(3)] for q in (0,1)],
        'table_17_transitions':[[core.transition(q,e,17) for e in range(3)] for q in (0,1)],
        'fit_calls':0,'quality_reselection':False,'natural_evidence':False,'stage2_completion':False,
        'input_hashes':{str(p):sha(p) for p in inputs},'seconds_child':time.perf_counter()-t0}
if exact:assert max(x['error_bits'] for x in fixtures)<=1e-8
with (H/'RESULT.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
print(json.dumps(result,ensure_ascii=True))
