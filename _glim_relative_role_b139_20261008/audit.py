"""Independent scalar likelihood/gradient and finite-selection audit."""
from pathlib import Path
from itertools import product
from fractions import Fraction
import hashlib, importlib.util, json, math, time
H=Path(__file__).resolve().parent
ROOT=H.parent
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
start=time.perf_counter()
for entry in load(H/'LOCK.json')['files']:
    assert sha(entry['path'])==entry['sha256'],entry['path']
book=load(H/'ADDRESS_BOOK.json')
train=load(H/'TRAIN.json');hidden=load(H/'HIDDEN.json')
source={d['key']:i for i,d in enumerate(book['sources'])}
context={d['key']:i for i,d in enumerate(book['contexts'])}
assert {(r['source'],r['context']) for r in train}.isdisjoint({(r['source'],r['context']) for r in hidden})
assert len(train)==12 and len(hidden)==4 and sum(r['n'] for r in hidden)==400
assert all(source[r['source']]==context[r['context']] for r in hidden)
all_cells={(r['source'],r['context']) for r in train+hidden}
assert len(train+hidden)==len(all_cells)==16
assert all_cells==set(product(source,context))
assert [d['parent'] for d in book['sources']]==[.25,.25,.75,.75]
for row in train+hidden:
    s=source[row['source']];c=context[row['context']]
    parent=Fraction(1,4) if s<2 else Fraction(3,4)
    odds=parent/(1-parent)*(3 if s%2==c%2 else Fraction(1,3))
    count=100*odds/(1+odds)
    assert count.denominator==1 and row['n']==100 and row['output0']==count.numerator
parts=[list((0,)+v) for v in product((0,1),repeat=3)]
def feature(m,s,c):
    z=m['z'][s];u=m['u'][c]
    if m['kind']=='GLOBAL': return [1.]
    if m['kind']=='SOURCE': return [float(z==0),float(z==1)]
    if m['kind']=='CONTEXT': return [float(u==0),float(u==1)]
    if m['kind']=='ADDITIVE': return [1.,float(z),float(u)]
    return [float(2*z+u==j) for j in range(4)]
def theta_features(m):
    if m['kind']=='GLOBAL':return [[1.]]
    if m['kind'] in ('SOURCE','CONTEXT'):return [[1.,0.],[0.,1.]]
    if m['kind']=='ADDITIVE':return [[1.,0.,0.],[1.,0.,1.],[1.,1.,0.],[1.,1.,1.]]
    return [[float(i==j) for j in range(4)] for i in range(4)]
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def scalar_probability(m,skey,ckey):
    parent=book['sources'][source[skey]]['parent'] if skey in source else .5
    if m is None or skey not in source or ckey not in context:return parent
    intercept=0. if m['absolute'] else math.log(parent/(1-parent))
    t=intercept+dot(feature(m,source[skey],context[ckey]),m['coefficients'])
    return 1/(1+math.exp(-t))
records=load(H/'FIT_RECORDS.json');model=load(H/'MODEL.json')['models']
expected={'ABSOLUTE_ROLE_JOINT':64,'RELATIVE_ROLE_JOINT':64,'ADDITIVE_OFFSET':64,'SOURCE_OFFSET':8,'CONTEXT_OFFSET':8,'GLOBAL_OFFSET':1,'FROZEN_ABS_ROLE_OFFSET':1}
assert set(records)==set(expected) and {k:len(v) for k,v in records.items()}==expected
max_score_error=max_gradient=0.;fits=0
for name,rows in records.items():
    if len(rows)==64:
        assert sorted((m['z'],m['u']) for m in rows)==sorted((z,u) for z in parts for u in parts)
    if name=='SOURCE_OFFSET':assert sorted(m['z'] for m in rows)==parts
    if name=='CONTEXT_OFFSET':assert sorted(m['u'] for m in rows)==parts
    for m in rows:
        fits+=1
        coeff=m['coefficients'];grad=[0.]*len(coeff);ll=0.
        for row in train:
            p=scalar_probability(m,row['source'],row['context'])
            assert 0<p<1
            ll+=row['output0']*math.log(p)+(row['n']-row['output0'])*math.log1p(-p)
            f=feature(m,source[row['source']],context[row['context']])
            for j,v in enumerate(f):grad[j]+=v*(row['n']*p-row['output0'])
        penalty=0.
        for f in theta_features(m):
            t=dot(f,coeff);penalty+=.5*t*t
            for j,v in enumerate(f):grad[j]+=v*t
        score=ll-penalty
        err=abs(score-m['penalized_loglik_nats']);max_score_error=max(max_score_error,err)
        assert err<1e-8 and abs(ll-m['training_loglik_nats'])<1e-8
        gap=max(map(abs,grad));max_gradient=max(max_gradient,gap);assert gap<=1e-6
        assert all(abs(dot(f,coeff)-t)<1e-12 for f,t in zip(theta_features(m),m['theta']))
        if m['kind']=='ADDITIVE':assert abs(m['theta'][0]-m['theta'][1]-m['theta'][2]+m['theta'][3])<1e-12
    chosen=min(rows,key=lambda m:(-round(m['penalized_loglik_nats'],10),m['z'],m['u']))
    assert chosen==model[name]
assert model['FROZEN_ABS_ROLE_OFFSET']['z']==model['ABSOLUTE_ROLE_JOINT']['z']
assert model['FROZEN_ABS_ROLE_OFFSET']['u']==model['ABSOLUTE_ROLE_JOINT']['u']
frozen=load(H/'MODEL_FREEZE.json')
assert frozen['sha256']==sha(H/'MODEL.json') and frozen['FIT_RECORDS_sha256']==sha(H/'FIT_RECORDS.json')
assert not frozen['hidden_loaded_before_freeze']
saved=load(H/'PREDICTIONS.json');result=load(H/'RESULT.json')
names=saved['models'];assert names==result['models']
loss=[0.]*len(names);max_probability_error=0.
for row,pred in zip(hidden,saved['rows']):
    assert row['source']==pred['source'] and row['context']==pred['context']
    for i,name in enumerate(names):
        p=scalar_probability(model.get(name),row['source'],row['context'])
        max_probability_error=max(max_probability_error,abs(p-pred['output0_probability'][i]))
        assert abs(p-pred['output0_probability'][i])<1e-12
        loss[i]-=row['output0']*math.log2(p)+(row['n']-row['output0'])*math.log2(1-p)
for x,y in zip(loss,result['hidden_loss_bits']):assert abs(x-y)<1e-8
gains=[loss[i]-loss[7] for i in range(7)]
assert all(abs(x-y)<1e-8 for x,y in zip(gains,result['gain_vs_references_bits']))
assert result['effect_gate']==all(g>=.002*400 for g in gains)
# Addresses are checked only as supplied finite identifiers, not structural learning.
spec=importlib.util.spec_from_file_location('b139_encoder_only',ROOT/'glim_encoder.py')
encoder=importlib.util.module_from_spec(spec);spec.loader.exec_module(encoder)
addresses=book['sources']+book['contexts']+book['outputs']
for d in addresses:assert d['key']=='G:'+str(int(encoder.encode_syllable(d['word']),2))
assert len({d['key'] for d in addresses})==10
for name,m in model.items():
    for skey in source:
        assert scalar_probability(m,skey,'UNKNOWN')==book['sources'][source[skey]]['parent']
    assert scalar_probability(m,'UNKNOWN','UNKNOWN')==.5
    zero=dict(m,coefficients=[0.]*len(m['coefficients']))
    if not m['absolute']:
        for row in train:assert abs(scalar_probability(zero,row['source'],row['context'])-book['sources'][source[row['source']]]['parent'])<1e-12
checks=load(H/'RUNTIME_CHECKS.json')
expected_checks=[]
for name,m in model.items():
    expected_checks += [(name,False,skey,'UNKNOWN') for skey in source]
    expected_checks += [(name,False,'UNKNOWN',ckey) for ckey in context]
    expected_checks += [(name,False,'UNKNOWN','UNKNOWN')]
    if not m['absolute']:expected_checks += [(name,True,skey,ckey) for skey in source for ckey in context]
assert sorted((d['model'],d['zero'],d['source'],d['context']) for d in checks)==sorted(expected_checks)
for d in checks:
    m=model[d['model']]
    if d['zero']:m=dict(m,coefficients=[0.]*len(m['coefficients']))
    assert abs(scalar_probability(m,d['source'],d['context'])-d['probability'])<1e-12
out={'status':'PASS','new_core_or_run_imported':False,'fitted_records_checked':fits,
     'all_registered_memberships_checked':True,'max_penalized_score_error_nats':max_score_error,
     'max_actual_gradient':max_gradient,'max_prediction_probability_error':max_probability_error,
     'finite_identifiers_checked':10,'hidden_cells_checked':4,'hidden_loss_terms_checked':32,
     'unique_full_fixture_cells_checked':16,'fixture_counts_reconstructed_with_Fraction':True,
     'production_fallback_and_zero_probabilities_checked':len(checks),
     'zero_relative_returns_parent':True,'unknown_input_fallback_checked':True,
     'natural_quality_scored':False,'unseen_words_tested':False,
     'semantic_role_discovery_proven':False,'native_exclusive_quality_proven':False,
     'seconds_internal':time.perf_counter()-start}
path=H/'AUDIT.json';assert not path.exists()
path.write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')
print(json.dumps(out))
