"""Registered whole raw synthetic learning and frozen development scoring."""
from pathlib import Path
from copy import deepcopy
import ast,hashlib,itertools,json,math,time
import numpy as np
import response
from core import EOS,walk
from learner import validate_rows
from features import GlyphBits

H=Path(__file__).resolve().parent;ROOT=H.parent;t0=time.perf_counter()
OLD=ROOT/'_glim_word_clock_learning_diagnostic_20261009'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def write(name,value):
    with (H/name).open('x',encoding='utf-8') as f:json.dump(value,f,indent=2)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
book=read(ROOT/'_glim_conditional_fields_b114_20261006'/'CODEC.json')
train=read(OLD/'TRAIN_ROWS.json');first=read(OLD/'FROZEN_MODELS.json')['RECURRENT']
metadata=read(OLD/'RESULT.json');local=deepcopy(first['descriptor']);fixture_bit=1
han=lambda y:44032<=y<=55203
assert sum(map(len,train))==1796 and len(train)==4
assert local=={'payload_width':58,'bit':1,'table':3,'mode':'RECURRENT'}
validate_rows(train,58)
for doc in train:
    for row in doc:
        assert row['lexical_probability']==row['fixed_probability']
        if row['c']>=0:
            assert row['lexical_probability']==response.LEX and row['han_mass']==.9
            assert row['tail']==1/588 and row['prior_c']==1/19
source=ROOT/'_glim_register_support_certificate_20261011'/'diagnostic.py'
definitions=[node for node in ast.parse(source.read_text(encoding='utf-8-sig')).body
             if isinstance(node,ast.FunctionDef) and node.name=='groups']
assert len(definitions)==1
namespace={'book':book,'local':local,'fixture_bit':1,'han':han,'EOS':EOS}
exec(compile(ast.Module(body=definitions,type_ignores=[]),'independent_unicode_groups','exec'),namespace)
unicode_groups=namespace['groups']
lv=walk(train,local)
assert lv==[unicode_groups(doc,local) for doc in train]
bydoc=np.zeros((4,2,19),dtype=int)
for d,doc in enumerate(train):
    for row,l in zip(doc,lv[d]):
        if row['c']>=0 and l is not None:bydoc[d,l,row['c']]+=1
assert bydoc.sum(axis=0).tolist()==first['counts']
counts=deepcopy(first['counts'])

def independent_memory(documents,model):
    if model.get('descriptor') is not None:return [unicode_groups(doc,model['descriptor']) for doc in documents]
    if model.get('static'):return [unicode_groups(doc,static=model['static']) for doc in documents]
    return [[None if q is None else 0 for q in unicode_groups(doc,local)] for doc in documents]

def specification(kind='REL',table=None,mode='RECURRENT',static=None):
    return {'kind':kind,'descriptor':None if table is None else dict(local,table=table,mode=mode),
            'static':static}

def scalar_distribution(model,p0,m):
    if model['kind']=='NONE':return p0
    if model['kind']=='SUBDIVISION':
        raise ValueError('SUBDIVISION requires local joint count')
    theta=model['theta'];kind=model['kind']
    if kind=='GLOBAL':weights=theta[0]
    elif kind=='REL':weights=[a+(2*m-1)*b for a,b in zip(theta[0],theta[1])]
    else:weights=theta[m]
    logs=[(-math.log(19) if kind=='ABS' else math.log(p))+w for p,w in zip(p0,weights)]
    top=max(logs);positive=[math.exp(v-top) for v in logs];mass=math.fsum(positive)
    return [v/mass for v in positive]

def independent_score(model,documents,offsets=None):
    result=[];allprob=[]
    parents=[[(v+64/19)/(sum(a)+64) for v in a] for a in counts]
    for d,doc in enumerate(documents):
        ls=unicode_groups(doc,local);ms=independent_memory([doc],model)[0];values=[]
        for row,l,m in zip(doc,ls,ms):
            if row['c']<0 or l is None or m is None:p=row['fixed_probability']
            else:
                if model['kind']=='SUBDIVISION':
                    hist=model['joint_counts'][l][m]
                    pc=(hist[row['c']]+64*parents[l][row['c']])/(sum(hist)+64)
                else:pc=scalar_distribution(model,parents[l],m)[row['c']]
                p=.5*(row['lexical_probability']+row['han_mass']*row['tail']*pc)
            values.append(p)
        loss=math.fsum(-math.log2(p) for p in values)
        item={'rows':len(doc),'loss_bits':loss,'bpc':loss/len(doc)}
        if offsets is not None:
            targetloss=math.fsum(-math.log2(values[i]) for i in offsets[d])
            item.update(targets=len(offsets[d]),target_bits=targetloss,bits_per_target=targetloss/len(offsets[d]))
        result.append(item);allprob.append(values)
    return result,allprob

audit={'all_candidate_groups_equal':True,'max_finite_difference_gradient_error':0.,
       'centered_full_constant_error_bits':0.,'theta_zero_probability_error':0.,
       'max_probability_error':0.,'max_nll_error_bits':0.,'normalization_error':0.,
       'max_actual_fit_gradient':0.,'matched_JAMO_tested':False}

# Actual whole mixed raw objective, not a component-C surrogate.
for spec in (specification(table=10),specification(kind='ABS',table=10),specification(kind='STATIC',static='PAIR')):
    mv=response.memory_groups(train,spec,local)
    assert mv==independent_memory(train,spec)
    problem=response.make_problem(train,lv,mv,spec,counts,bydoc)
    for amplitude in (.07,.19):
        theta=np.linspace(-amplitude,amplitude,problem['X'].shape[1]*19)
        centered,gradient,raw,penalty=response.objective(theta,problem)
        epsilon=1e-5
        numeric=[]
        for i in range(len(theta)):
            up=theta.copy();down=theta.copy();up[i]+=epsilon;down[i]-=epsilon
            numeric.append((response.objective(up,problem)[0]-response.objective(down,problem)[0])/(2*epsilon))
        audit['max_finite_difference_gradient_error']=max(audit['max_finite_difference_gradient_error'],
            float(np.max(np.abs(np.asarray(numeric)-gradient))))
        full=-np.sum(problem['N']*np.log2(.5*(response.LEX+response.TAILM*response.softmax(
             problem['offset']+problem['X']@response.center(theta.reshape(-1,19))))))
        parent=-np.sum(problem['N']*np.log2(problem['Q0']))
        audit['centered_full_constant_error_bits']=max(audit['centered_full_constant_error_bits'],abs(float(full-parent)-raw))
    if spec['kind']!='ABS':
        zero=deepcopy(spec);zero['theta']=np.zeros((problem['X'].shape[1],19)).tolist()
        parent=(np.asarray(counts[0])+64/19)/(sum(counts[0])+64)
        audit['theta_zero_probability_error']=max(audit['theta_zero_probability_error'],
            float(np.max(np.abs(response.distribution(zero,parent,0)-parent))))
assert audit['max_finite_difference_gradient_error']<=1e-5
assert audit['centered_full_constant_error_bits']<=1e-9 and audit['theta_zero_probability_error']<=1e-12
write('COMPONENT_AUDIT.json',audit)

fit_count=0;cache={};selected={};traces={};uncertified=[]
def select_family(name,candidates):
    global fit_count
    best=None;trace=[]
    for spec in candidates:
        key=json.dumps(spec,sort_keys=True)
        if key in cache:
            model=deepcopy(cache[key]);reused=True
        else:
            mv=response.memory_groups(train,spec,local)
            assert mv==independent_memory(train,spec)
            problem=response.make_problem(train,lv,mv,spec,counts,bydoc)
            fitted=response.fit(problem);fit_count+=1
            assert fit_count<=220
            model=dict(spec,**fitted);cache[key]=deepcopy(model);reused=False
            audit['max_actual_fit_gradient']=max(audit['max_actual_fit_gradient'],model['gradient_infinity'])
            if not model['certified']:uncertified.append({'family':name,'spec':spec,'fit':fitted})
        entry={'family':name,'descriptor':spec['descriptor'],'static':spec['static'],
               'kind':spec['kind'],'score':model['selection_score_centered'],'training_raw_bits':model['training_raw_bits'],
               'gradient_infinity':model['gradient_infinity'],'iterations':model['iterations'],
               'certified':model['certified'],'reused_identical_fit':reused,'fit_count_so_far':fit_count}
        trace.append(entry)
        with (H/'TRACE.jsonl').open('a',encoding='utf-8') as file:file.write(json.dumps(entry)+'\n')
        if best is None or model['selection_score_centered']<best['selection_score_centered']-1e-9:best=deepcopy(model)
    selected[name]=best;traces[name]=trace
    print(json.dumps({'family':name,'fit_count':fit_count,'best_descriptor':best['descriptor'],
                      'best_score':best['selection_score_centered'],'uncertified_so_far':len(uncertified)}),flush=True)

select_family('REC',[specification(table=t) for t in range(64)])
select_family('ONE',[specification(table=t,mode='ONE_STEP') for t in range(8)])
select_family('TWO',[specification(table=t,mode='TWO_STEP') for t in range(64)])
blind=[t for t in range(64) if (t&1)==((t>>1)&1) and ((t>>3)&1)==((t>>4)&1)]
assert len(blind)==16
select_family('BLIND',[specification(table=t) for t in blind])
select_family('GLOBAL',[specification(kind='GLOBAL')])
for static in ('SOURCE','CONTEXT','PAIR'):select_family(static,[specification(kind='STATIC',static=static)])
select_family('ABS',[specification(kind='ABS',table=t) for t in range(64)])
write('TRACES.json',traces);write('SELECTED_TRAINING.json',selected)
if uncertified:
    write('UNCERTIFIED.json',uncertified)
    write('RESULT.json',{'scientific_verdict':'INCONCLUSIVE_UNCERTIFIED_OPTIMIZATION',
          'fit_calls':fit_count,'uncertified_fits':len(uncertified),'quality_scoring_executed':False,
          'automatic_retry':False,'natural_reads':0,'whole_goal_achieved':False})
    print('Uncertified optimization; no quality evaluation.');raise SystemExit(0)

selected['NONE']=specification(kind='NONE')
sub=specification(kind='SUBDIVISION',table=10)
joint=np.zeros((2,2,19),dtype=int)
mv=response.memory_groups(train,sub,local)
for d,doc in enumerate(train):
    for row,l,m in zip(doc,lv[d],mv[d]):
        if row['c']>=0 and l is not None:joint[l,m,row['c']]+=1
sub['joint_counts']=joint.tolist();selected['SUBDIVISION_FIXED']=sub
write('MODELS.json',{'local_descriptor':local,'local_counts':counts,'models':selected})
freeze=sha(H/'MODELS.json')
write('FREEZE.json',{'model_sha256':freeze,'training_sha256':sha(OLD/'TRAIN_ROWS.json'),
    'first_model_sha256':sha(OLD/'FROZEN_MODELS.json'),'fit_calls':fit_count,
    'test_rows_generated_after_freeze':True,'synthetic_development_rule_known':True,
    'selection_is_not_independent_oof':True,'target_positions_given_to_fitter':False})
definitions=[node for node in ast.parse((OLD/'diagnostic.py').read_text(encoding='utf-8-sig')).body
             if isinstance(node,ast.FunctionDef) and node.name=='generate']
assert len(definitions)==1
namespace={'itertools':itertools,'letters':metadata['letters'],'targets':metadata['targets'],
           'EOS':EOS,'HM':.9,'TAIL':1/588,'PRIOR':1/19,'NONHAN':0x110000-2048+1-11172,
           'han':han,'encoder':GlyphBits(book,'TRUE')}
exec(compile(ast.Module(body=definitions,type_ignores=[]),'frozen_generator_definition','exec'),namespace)
scores={};lengths=(4,5,6,7)
for scene,reverse in (('POSITIVE',False),('REVERSED',True)):
    generated=[namespace['generate'](n,1,reverse=reverse) for n in lengths]
    docs=[v[0] for v in generated];offsets=[v[1] for v in generated]
    validate_rows(docs,58);assert sum(map(len,docs))<=4996
    write(scene+'_ROWS.json',{'lengths':lengths,'documents':docs,'target_offsets':offsets})
    assert sha(H/'MODELS.json')==freeze;scores[scene]={}
    for name,model in selected.items():
        scored,scalar=independent_score(model,docs,offsets);scores[scene][name]=scored
        if model['kind']=='SUBDIVISION':continue
        production=response.probabilities(model,docs,local,counts)
        for pp,qq in zip(production,scalar):
            audit['max_probability_error']=max(audit['max_probability_error'],max(abs(a-b) for a,b in zip(pp,qq)))
            audit['max_nll_error_bits']=max(audit['max_nll_error_bits'],abs(math.fsum(-math.log2(p) for p in pp)-math.fsum(-math.log2(q) for q in qq)))
    # Target-independent cloned predicate from packed C/V/T decomposition.
    cloned=deepcopy(docs)
    for doc in cloned:
        for row in doc:
            y=row['y']
            if han(y):
                t=(y-44032)%28
                bit=(book['jong_values'][t]>>1)&1
                row['observed_code']=(1<<58)|(bit<<1)
    p=response.probabilities(selected['REC'],docs,local,counts)
    q=response.probabilities(selected['REC'],cloned,local,counts)
    audit['matched_JAMO_probability_error']=max(audit.get('matched_JAMO_probability_error',0.),
       max(abs(a-b) for pp,qq in zip(p,q) for a,b in zip(pp,qq)))
    audit['matched_JAMO_tested']=True
for model in selected.values():
    if model['kind']=='SUBDIVISION':continue
    levels=4 if model.get('static')=='PAIR' else 1 if model['kind'] in ('GLOBAL','NONE') else 2
    for l in range(2):
        p0=[(v+64/19)/(sum(counts[l])+64) for v in counts[l]]
        for m in range(levels):
            p=scalar_distribution(model,p0,m)
            mass=math.fsum(.5*(response.LEX+response.TAILM*p[c]) for c in range(19) for _ in range(588))+.1
            audit['normalization_error']=max(audit['normalization_error'],abs(mass-1))
assert audit['max_probability_error']<=1e-12 and audit['max_nll_error_bits']<=1e-9
assert audit['normalization_error']<=1e-12 and audit['matched_JAMO_probability_error']<=1e-12
assert sha(H/'MODELS.json')==freeze
write('SCORES.json',scores);write('FINAL_AUDIT.json',audit)
gates=[]
for index,n in enumerate(lengths):
    rec=scores['POSITIVE']['REC'][index]
    controls=[(name,scores['POSITIVE'][name][index]) for name in selected if name!='REC']
    best_bpc=min(controls,key=lambda v:v[1]['bpc'])
    best_target=min(controls,key=lambda v:v[1]['bits_per_target'])
    bg=best_bpc[1]['bpc']-rec['bpc'];tg=best_target[1]['bits_per_target']-rec['bits_per_target']
    gates.append({'length':n,'best_bpc_control':best_bpc[0],'best_target_control':best_target[0],
                  'bpc_gain_vs_best':bg,'target_gain_vs_best':tg,'passed':bg>=.002 and tg>=.1})
table=selected['REC']['descriptor']['table']
input_dependent=(table&1)!=((table>>1)&1) or ((table>>3)&1)!=((table>>4)&1)
passed=all(g['passed'] for g in gates) and input_dependent
result={'scientific_verdict':'PASS_REGISTERED_CROSS_LOCAL_SYNTHETIC_SCOPE' if passed else 'NO_GAIN_IN_REGISTERED_CROSS_LOCAL_SYNTHETIC_SCOPE',
    'gates':gates,'selected_REC_descriptor':selected['REC']['descriptor'],'REC_uses_input_bit':input_dependent,
    'fit_calls':fit_count,'fit_candidate_descriptors_including_reuse':sum(len(t) for t in traces.values()),
    'max_actual_fit_gradient':audit['max_actual_fit_gradient'],'quality_scoring_executed':True,
    'component_and_final_audit_passed':True,'natural_reads':0,'natural_quality_proved':False,
    'native_exclusive_claim':False,'whole_lm_cost_measured':False,'whole_goal_achieved':False,
    'next_action':'PREPARE_NATURAL_CONTRACT' if passed else 'CLOSE_FIXED_PARENT_CROSS_LOCAL_RESPONSE_NO_K_LADDER',
    'seconds_child_internal':time.perf_counter()-t0}
write('RESULT.json',result);print(json.dumps(result),flush=True)
