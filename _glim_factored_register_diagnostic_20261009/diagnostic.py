"""Registered one-shot component and memory learner diagnostic."""
from pathlib import Path
from copy import deepcopy
import json,hashlib,math,time,ast
import bank
from learner import validate_rows,frozen_loss as first_loss
from features import GlyphBits
from core import EOS

H=Path(__file__).resolve().parent;ROOT=H.parent;t0=time.perf_counter()
OLD=ROOT/'_glim_word_clock_learning_diagnostic_20261009'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def write(name,v):
    with (H/name).open('x',encoding='utf-8') as f:json.dump(v,f,indent=2)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
book=read(ROOT/'_glim_conditional_fields_b114_20261006'/'CODEC.json')
train=read(OLD/'TRAIN_ROWS.json');first=read(OLD/'FROZEN_MODELS.json')['RECURRENT'];metadata=read(OLD/'RESULT.json')
local=deepcopy(first['descriptor']);width=58;fixture_bit=metadata['input_fixture_bit']
han=lambda y:44032<=y<=55203
assert sum(map(len,train))==1796 and local=={'payload_width':58,'bit':1,'table':3,'mode':'RECURRENT'}
validate_rows(train,58)
write('PARENT_PROVENANCE.json',{'first_model_path':str(OLD/'FROZEN_MODELS.json'),
  'first_model_sha256':digest(OLD/'FROZEN_MODELS.json'),'rows_sha256':digest(OLD/'TRAIN_ROWS.json'),
  'first_freeze_sha256':digest(OLD/'FREEZE.json'),'source_scope':'Previously exposed synthetic development',
  'first_program_fit_calls_this_bundle':0,'local_descriptor':local,'local_counts':first['counts']})

def groups(document,descriptor=None,static=None):
    """Unicode-only event reconstruction, separate numeric transition."""
    words=[];prefix='';q=0;events=[];result=[]
    for row in document:
        valid=len(words)>=2 and all(words[-2:]) and all(han(ord(ch)) for word in words[-2:] for ch in word)
        if static:
            pair=[(book['native58'][ord(w[-1])-44032]//2**fixture_bit)%2 for w in words[-2:]] if valid else None
            value=None if pair is None else pair[1] if static=='SOURCE' else pair[0] if static=='CONTEXT' else 2*pair[0]+pair[1]
        else:value=q if valid else None
        result.append(value);y=row['y']
        if y==EOS:prefix='';continue
        if not chr(y).isspace():prefix+=chr(y);continue
        if not static:
            if not prefix:event=3
            elif not all(han(ord(ch)) for ch in prefix):event=2
            else:event=(book['native58'][ord(prefix[-1])-44032]//2**descriptor['bit'])%2
            events.append(event)
            if descriptor['mode']=='RECURRENT':
                if event!=3:q=(descriptor['table']//2**(3*q+event))%2
            else:
                q=0
                for ev in events[-(1 if descriptor['mode']=='ONE_STEP' else 2):]:
                    if ev!=3:q=(descriptor['table']//2**(3*q+ev))%2
        words.append(prefix);prefix=''
    return result

def aggregate(documents,memory=None,static=None):
    size=4 if static=='PAIR' else 2
    a=[[[0]*19 for _ in range(2)] for _ in documents]
    b=[[[[0]*19 for _ in range(size)] for _ in range(2)] for _ in documents]
    for d,doc in enumerate(documents):
        ls=groups(doc,local);ms=groups(doc,memory,static) if memory is not None or static else [None]*len(doc)
        for row,l,m in zip(doc,ls,ms):
            if row['c']<0 or l is None:continue
            a[d][l][row['c']]+=1
            if m is not None:b[d][l][m][row['c']]+=1
    at=[[sum(v[l][c] for v in a) for c in range(19)] for l in range(2)]
    bt=[[[sum(v[l][m][c] for v in b) for c in range(19)] for m in range(size)] for l in range(2)]
    return at,bt,a,b

def probability(row,a,b):
    if row['c']<0 or a is None or not sum(a):return row['fixed_probability']
    c=row['c'];p=(a[c]+64*row['prior_c'])/(sum(a)+64)
    if b is not None and sum(b):p=(b[c]+64*p)/(sum(b)+64)
    return (row['lexical_probability']+row['han_mass']*p*row['tail'])/2

def score(model,documents,offsets=None):
    rowscores=[];probs=[]
    for d,doc in enumerate(documents):
        ls=groups(doc,local);memory=model.get('memory_descriptor');static=model.get('static')
        ms=groups(doc,memory,static) if memory is not None or static else [None]*len(doc)
        pp=[probability(row,None if l is None else model['local_counts'][l],
              None if l is None or m is None else model['joint_counts'][l][m]) for row,l,m in zip(doc,ls,ms)]
        bits=math.fsum(-math.log2(p) for p in pp)
        if offsets is not None:
            tb=math.fsum(-math.log2(pp[i]) for i in offsets[d]);targets=len(offsets[d])
            item={'rows':len(doc),'loss_bits':bits,'bpc':bits/len(doc),'targets':targets,'target_bits':tb,'bits_per_target':tb/targets}
        else:item={'rows':len(doc),'loss_bits':bits,'bpc':bits/len(doc)}
        rowscores.append(item);probs.extend(pp)
    return rowscores,probs

audit={'count_exact':True,'max_probability_error':0.,'max_credit_error_bits':0.,
  'max_frozen_nll_error_bits':0.,'NONE_first_model_error':0.,'CONST_COPY_error':0.,
  'beta_squared_error':0.,'normalization_error':0.,'normalization_groups':0,
  'matched_JAMO_probability_error':0.,'parent_scope_rejections':0,'target_scope_rejections':0}
manual={'NONE':None,'CONST':dict(local,bit=0,table=0),'COPY':local,'MANUAL_PARITY':dict(local,table=10)}
component_models={}
for name,memory in manual.items():
    at,bt,ad,bd=aggregate(train,memory);assert at==first['counts']
    credit=bank.credit(train,local,memory)
    assert credit['local_counts']==at and credit['joint_counts']==bt
    assert credit['local_counts_by_document']==ad and credit['joint_counts_by_document']==bd
    dl=[]
    for d,doc in enumerate(train):
        aa=[[sum(ad[j][l][c] for j in range(4) if j!=d) for c in range(19)] for l in range(2)]
        bb=[[[sum(bd[j][l][m][c] for j in range(4) if j!=d) for c in range(19)] for m in range(2)] for l in range(2)]
        temp={'local_counts':aa,'joint_counts':bb,'memory_descriptor':memory}
        scored,_=score(temp,[doc]);dl.append(scored[0]['loss_bits'])
    audit['max_credit_error_bits']=max(audit['max_credit_error_bits'],abs(math.fsum(dl)-credit['loss_bits']))
    model={'local_descriptor':local,'memory_descriptor':memory,'local_counts':first['counts']}
    before=deepcopy(model);fitted=bank.refit(model,train);assert model==before and fitted['local_counts']==first['counts']
    component_models[name]=fitted
    independent,pp=score(fitted,train);production=bank.frozen_loss(fitted,train)
    audit['max_probability_error']=max(audit['max_probability_error'],max(abs(a-b) for a,b in zip(pp,production['probabilities'])))
    audit['max_frozen_nll_error_bits']=max(audit['max_frozen_nll_error_bits'],abs(sum(v['loss_bits'] for v in independent)-production['loss_bits']))
none=bank.frozen_loss(component_models['NONE'],train)['probabilities']
original=first_loss(first,train)['probability'];audit['NONE_first_model_error']=max(abs(a-b) for a,b in zip(none,original))
const=bank.frozen_loss(component_models['CONST'],train)['probabilities']
copy=bank.frozen_loss(component_models['COPY'],train)['probabilities'];audit['CONST_COPY_error']=max(abs(a-b) for a,b in zip(const,copy))
for l in range(2):
    a=first['counts'][l];A=sum(a);beta=64/(A+64)
    for c in range(19):
        row={'c':c,'fixed_probability':.9/11172,'lexical_probability':.9/11172,'han_mass':.9,'tail':1/588,'prior_c':1/19}
        expected=.5*(row['lexical_probability']+.9*((1-beta**2)*a[c]/A+beta**2/19)/588)
        audit['beta_squared_error']=max(audit['beta_squared_error'],abs(bank.probability(row,a,a)-expected))
        assert bank.probability(row,a,[0]*19)==bank.probability(row,a,None)
    for m in range(2):
        hist=component_models['MANUAL_PARITY']['joint_counts'][l][m]
        mass=math.fsum(bank.probability({'c':z//588,'fixed_probability':.9/11172,
           'lexical_probability':.9/11172,'han_mass':.9,'tail':1/588,'prior_c':1/19},a,hist) for z in range(11172))+.1
        audit['normalization_error']=max(audit['normalization_error'],abs(mass-1));audit['normalization_groups']+=1
empty={'c':0,'fixed_probability':.123,'lexical_probability':.9/11172,'han_mass':.9,'tail':1/588,'prior_c':1/19}
assert bank.probability(empty,[0]*19,[0]*19)==.123
broken=deepcopy(component_models['CONST']);broken['local_counts'][0][0]+=1
try:bank.refit(broken,train)
except AssertionError as exc:
    assert str(exc)=='FIRST_PARENT_COUNTS_SCOPE_MISMATCH';audit['parent_scope_rejections']+=1
bad=deepcopy(train);bad[0][0]['parent_word_start_eligible']=True
try:bank.refit(component_models['CONST'],bad)
except AssertionError:audit['target_scope_rejections']+=1
assert audit['parent_scope_rejections']==audit['target_scope_rejections']==1
assert all(audit[k]<=1e-12 for k in ('max_probability_error','NONE_first_model_error','CONST_COPY_error','beta_squared_error','normalization_error'))
assert audit['max_credit_error_bits']<=1e-9 and audit['max_frozen_nll_error_bits']<=1e-9
write('COMPONENT_AUDIT.json',audit)

# First program and parent remain fixed; only memory fit calls follow.
selected={};models={'BASE':component_models['NONE'],'CONST':component_models['CONST'],'COPY':component_models['COPY']};calls=0
for name,mode,blind in (('REC','RECURRENT',False),('ONE','ONE_STEP',False),('TWO','TWO_STEP',False),('BLIND','RECURRENT',True)):
    selected[name]=bank.fit(train,local,58,mode,input_blind=blind);calls+=selected[name]['credit_calls']
    assert selected[name]['local_counts']==first['counts'] and selected[name]['local_descriptor']==local
    models[name]=bank.refit(selected[name],train)
assert calls<=1655
for mode in ('ONE_STEP','TWO_STEP'):
    memory=models['REC']['memory_descriptor']
    descriptor=None if memory is None else dict(memory,mode=mode)
    models['FIXED_'+mode]=bank.refit({'local_descriptor':local,'memory_descriptor':descriptor,'local_counts':first['counts']},train)
for name in ('SOURCE','CONTEXT','PAIR'):
    a,b,_,_=aggregate(train,static=name);assert a==first['counts']
    models[name]={'static':name,'local_counts':a,'joint_counts':b}
write('SELECTED.json',selected);write('FROZEN_MODELS.json',models);freeze=digest(H/'FROZEN_MODELS.json')
write('FREEZE.json',{'model_sha256':freeze,'parent_sha256':digest(OLD/'FROZEN_MODELS.json'),
  'train_sha256':digest(OLD/'TRAIN_ROWS.json'),'test_rows_generated_after_freeze':True,
  'all_quality_is_exposed_or_rule_known_synthetic_diagnostic':True,'memory_fit_calls':4,'candidate_credit_calls':calls})

# Extract only the pre-registered generator definition, never old top-level fits.
tree=ast.parse((OLD/'diagnostic.py').read_text(encoding='utf-8-sig'))
fn=ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='generate'],type_ignores=[])
import itertools
scope={'itertools':itertools,'letters':metadata['letters'],'targets':metadata['targets'],
  'EOS':EOS,'HM':.9,'NONHAN':0x110000-2048+1-11172,'han':han,'encoder':GlyphBits(book,'TRUE')}
exec(compile(fn,'frozen_generator_definition','exec'),scope);generate=scope['generate']
scores={};lengths=[4,5,6,7]
for scene,reverse in (('POSITIVE',False),('REVERSED',True)):
    generated=[generate(n,1,reverse=reverse) for n in lengths]
    docs=[v[0] for v in generated];offsets=[v[1] for v in generated];assert sum(map(len,docs))<=4996
    write(scene+'_ROWS.json',{'lengths':lengths,'documents':docs,'target_offsets':offsets})
    assert digest(H/'FROZEN_MODELS.json')==freeze;scores[scene]={}
    for name,model in models.items():
        independent,pp=score(model,docs,offsets);scores[scene][name]=independent
        if 'static' not in model:
            measured=bank.frozen_loss(model,docs)
            audit['max_probability_error']=max(audit['max_probability_error'],max(abs(a-b) for a,b in zip(pp,measured['probabilities'])))
            audit['max_frozen_nll_error_bits']=max(audit['max_frozen_nll_error_bits'],abs(math.fsum(v['loss_bits'] for v in independent)-measured['loss_bits']))
    # Full-predicate clone from JAMO fields for both frozen clocks.
    clone=[];predicates=[local['bit']]
    memory=models['REC']['memory_descriptor']
    if memory is not None:predicates.append(memory['bit'])
    for doc in docs:
        copied=[]
        for row in doc:
            r=dict(row);y=row['y']
            if han(y):
                z=y-44032;j=(z//588)*1024+(z//28%21)*32+z%28;c=j//1024%32;v=j//32%32;t=j%32
                payload=0
                for b in predicates:
                    value=book['jong_values'][t] if b<23 else book['jung_values'][v] if b<37 else book['cho_values'][c]
                    shift=b if b<23 else b-23 if b<37 else b-37;payload|=((value>>shift)&1)<<b
                r['observed_code']=(1<<58)|payload
            copied.append(r)
        clone.append(copied)
    p=bank.frozen_loss(models['REC'],docs)['probabilities'];q=bank.frozen_loss(models['REC'],clone)['probabilities']
    audit['matched_JAMO_probability_error']=max(audit['matched_JAMO_probability_error'],max(abs(a-b) for a,b in zip(p,q)))
assert digest(H/'FROZEN_MODELS.json')==freeze
assert audit['max_probability_error']<=1e-12 and audit['matched_JAMO_probability_error']<=1e-12 and audit['max_frozen_nll_error_bits']<=1e-9
write('SCORES.json',scores);write('FINAL_NUMERICAL_AUDIT.json',audit)
controls=[name for name in models if name!='REC'];gates=[]
for d,n in enumerate(lengths):
    rec=scores['POSITIVE']['REC'][d]
    best=min(scores['POSITIVE'][name][d]['bpc'] for name in controls)
    bt=min(scores['POSITIVE'][name][d]['bits_per_target'] for name in controls)
    reversed_delta=scores['REVERSED']['REC'][d]['bits_per_target']-scores['REVERSED']['TWO'][d]['bits_per_target']
    bpcgain=best-rec['bpc'];targetgain=bt-rec['bits_per_target']
    gates.append({'length':n,'bpc_gain_vs_best_control':bpcgain,'target_bits_gain_vs_best_control':targetgain,
      'reversed_loss_increase_vs_TWO':reversed_delta,'relation_direction_signal':targetgain>=.1 and reversed_delta>=.05,
      'passed':bpcgain>=.002 and targetgain>=.1 and reversed_delta>=.05})
passed=all(v['passed'] for v in gates)
result={'scientific_verdict':'PASS_REGISTERED_SYNTHETIC_FACTORED_SCOPE' if passed else 'NO_GAIN_IN_REGISTERED_SYNTHETIC_FACTORED_SCOPE',
  'component_audit_passed':True,'gates':gates,'memory_fit_calls':4,'first_fit_calls':0,
  'candidate_credit_calls':calls,'component_credit_calls':4,
  'selected_memory_descriptor':models['REC']['memory_descriptor'],
  'natural_reads':0,'natural_quality_proved':False,'independent_new_document_evidence':False,
  'native_exclusive_claim':False,'whole_lm_cost_measured':False,'whole_goal_achieved':False,
  'next_action':'PREPARE_NATURAL_INTEGRATION_CONTRACT' if passed else 'CLOSE_FIXED_PARENT_REGISTER_SCOPE_NO_K_LADDER',
  'seconds_child_internal':time.perf_counter()-t0}
write('RESULT.json',result);print(json.dumps(result))
