"""Independent integer-combinatorial, scalar-gradient and raw-prefix audit."""
import hashlib,importlib.util,json,math,time
from collections import Counter
from itertools import combinations,product
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent;EOS=0x110000;tick=time.perf_counter()
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def near(a,b,tol=2e-7):assert abs(a-b)<=tol,(a,b,abs(a-b))
def vec(a,b,tol=2e-7):
    assert len(a)==len(b)
    for x,y in zip(a,b):near(x,y,tol)
def locked():
    for e in load(H/'LOCK.json')['files']:assert sha(e['path'])==e['sha256'],e['path']
locked();book=load(H/'ADDRESS_BOOK.json');model=load(H/'MODEL.json');records=load(H/'FIT_RECORDS.json')
freeze=load(H/'MODEL_FREEZE.json');assert freeze['hidden_loaded_before_freeze'] is False
assert sha(H/'MODEL.json')==freeze['MODEL_sha256'] and sha(H/'FIT_RECORDS.json')==freeze['FIT_RECORDS_sha256']
assert book['parents_provided'] is False and book['roles_provided'] is False and model['parents_provided'] is False and model['inherited_theta'] is False
assert all(set(e)=={'word','key'} for f in ('sources','contexts','outputs') for e in book[f])
sp=importlib.util.spec_from_file_location('audit_canonical',ROOT/'glim_encoder.py');enc=importlib.util.module_from_spec(sp);sp.loader.exec_module(enc)
def key(w):
    v=b''
    for ch in w:
        cp=ord(ch);han=0xac00<=cp<=0xd7a3
        v+=bytes([int(han)])+(int(enc.encode_syllable(ch),2) if han else cp).to_bytes(8,'little')
    return v.hex()
for f in ('sources','contexts','outputs'):
    assert all(key(e['word'])==e['key'] for e in book[f])
src={e['word']:i for i,e in enumerate(book['sources'])};ctx={e['word']:i for i,e in enumerate(book['contexts'])};S=[e['word'] for e in book['outputs']]
train=load(H/'TRAIN_TEXT.json');tab=[[[0,0] for _ in range(4)] for _ in range(4)]
OLD=ROOT/'_glim_relative_role_b139_20261008';oldbook=load(OLD/'ADDRESS_BOOK.json')
assert all([e['word'] for e in book[k]]==[e['word'] for e in oldbook[k]] for k in ('sources','contexts','outputs'))
for text in train:
    a,s,y=text.split(' ');tab[src[s]][ctx[a]][S.index(y)]+=1
assert len(train)==1200 and tab==load(H/'COUNT_STATE.json')
assert all(sum(map(sum,s))==300 for s in tab)
parts=[list((0,)+p) for p in product((0,1),repeat=3)]
def grouped(tab,u):
    return [[sum(tab[s][c][y] for c in range(4) if u[c]==x) for x,y in [(0,0),(0,1),(1,0),(1,1)]] for s in range(4)]
def conditional(v,rows):
    ll=0.;g=v;h=1.
    for k0,f0,k1,f1 in rows:
        n0=k0+f0;n1=k1+f1;k=k0+k1
        values=list(range(max(0,k-n0),min(n1,k)+1))
        logs=[math.log(math.comb(n1,t)*math.comb(n0,k-t))+v*t for t in values]
        mx=max(logs);weights=[math.exp(x-mx) for x in logs];den=math.fsum(weights);weights=[w/den for w in weights]
        z=mx+math.log(den);mean=math.fsum(t*w for t,w in zip(values,weights));var=math.fsum(w*(t-mean)**2 for t,w in zip(values,weights))
        ll+=v*k1-z;g+=mean-k1;h+=var
    return -ll+.5*v*v,g,h,ll
zero_reference=-sum(math.log(math.comb(sum(map(sum,s)),sum(row[0] for row in s))) for s in tab)
scalar_checks=0;partition_checks=0;unidentifiable=0
for family in ('CONDITIONAL','GLOBAL_CONDITIONAL','SEPARATE_CONDITIONAL'):
    expected={(tuple(z),tuple(u)) for z in parts for u in parts} if family=='CONDITIONAL' else {(tuple([0]*4 if family=='GLOBAL_CONDITIONAL' else range(4)),tuple(u)) for u in parts}
    assert {(tuple(r['z']),tuple(r['u'])) for r in records[family]}==expected
    for r in records[family]:
        rows=grouped(tab,r['u']);total=0.
        near(conditional(0,rows)[3],zero_reference)
        for j,fit in enumerate(r['scalar_fits']):
            subset=[rows[s] for s in range(4) if r['z'][s]==j]
            obj,g,h,ll=conditional(fit['coefficient'],subset)
            near(obj,fit['objective']);near(ll,fit['loglik']);near(g,fit['gradient']);near(h,fit['hessian']);assert abs(g)<=1e-6
            total+=obj;scalar_checks+=1
            if not subset or all((a+c==0 or b+d==0 or a+b==0 or c+d==0) for a,b,c,d in subset):
                near(fit['coefficient'],0);unidentifiable+=1
        near(total,r['objective']);partition_checks+=1
def features(kind,s,c,z,u):
    if kind=='ABSOLUTE':return [int(j==2*z[s]+u[c]) for j in range(4)]
    if kind=='PROFILE':return [int(j==s) for j in range(4)]+[(u[c]-.5)*int(z[s]==j) for j in range(2)]
    assert kind=='ADDITIVE';return [int(j==s) for j in range(4)]+[int(c==j) for j in (1,2,3)]
def sigmoid(x):return 1/(1+math.exp(-x))
multi_checks=0
for family in ('PROFILE','ABSOLUTE','ADDITIVE','FROZEN_ABS_PROFILE'):
    if family in ('PROFILE','ABSOLUTE'):assert {(tuple(r['z']),tuple(r['u'])) for r in records[family]}=={(tuple(z),tuple(u)) for z in parts for u in parts}
    for r in records[family]:
        v=r['coefficients'];ll=0.;grad=list(v);Hess=np.eye(len(v))
        for s in range(4):
            for a in range(4):
                k,f=tab[s][a];n=k+f;X=features(r['kind'],s,a,r['z'],r['u']);t=sum(w*x for w,x in zip(v,X));p=sigmoid(t)
                ll+=k*math.log(p)+f*math.log1p(-p)
                for j,x in enumerate(X):grad[j]+=x*(n*p-k)
                Hess+=n*p*(1-p)*np.outer(X,X)
        near(-ll+.5*sum(w*w for w in v),r['objective']);near(ll,r['loglik']);assert max(map(abs,grad))<=1e-6
        near(max(map(abs,grad)),r['gradient_max']);assert np.linalg.eigvalsh(Hess)[0]>=1-1e-8;multi_checks+=1
for family,rows in records.items():
    best=min(rows,key=lambda r:(round(r['objective'],9),r['z'],r['u']))
    assert model['models'][family]['z']==best['z'] and model['models'][family]['u']==best['u']
    near(model['models'][family]['objective'],best['objective'])
absolute=model['models']['ABSOLUTE'];frozen=model['models']['FROZEN_ABS_PROFILE']
assert (absolute['z'],absolute['u'])==(frozen['z'],frozen['u'])
alpha_checks=0
def alpha_check(m,table):
    global alpha_checks
    for s,(a,fit,row) in enumerate(zip(m['alpha'],m['alpha_fits'],grouped(table,m['u']))):
        k0,f0,k1,f1=row;n0=k0+f0;n1=k1+f1;delta=m['delta'][m['z'][s]]
        p0=sigmoid(a-.5*delta);p1=sigmoid(a+.5*delta)
        ll=k0*math.log(p0)+f0*math.log1p(-p0)+k1*math.log(p1)+f1*math.log1p(-p1)
        g=n0*p0+n1*p1-k0-k1+a;h=n0*p0*(1-p0)+n1*p1*(1-p1)+1
        near(-ll+.5*a*a,fit['objective']);near(g,fit['gradient']);near(h,fit['hessian']);assert abs(g)<=1e-6;alpha_checks+=1
for name in ('CONDITIONAL','GLOBAL_CONDITIONAL','SEPARATE_CONDITIONAL'):alpha_check(model['models'][name],tab)
fixtures=load(H/'CALIBRATION_FIXTURES.json');assert [f['label'] for f in fixtures]==['EMPTY','ZERO_SUCCESS','ALL_SUCCESS']
for f in fixtures:alpha_check(f['model'],f['counts'])
assert fixtures[0]['model']['alpha']==[0.]*4
assert all(a<0 for a in fixtures[1]['model']['alpha']) and all(a>0 for a in fixtures[2]['model']['alpha'])
assert scalar_checks==168 and multi_checks==130 and alpha_checks==24 and sum(map(len,records.values()))==210
# Enumerate actual binary patterns with k=3 and verify removal of three distinct intercepts.
enumerations=0;delta=.7
patterns=[]
for selected in combinations(range(6),3):patterns.append([int(j in selected) for j in range(6)])
weights=[math.exp(delta*sum(y[3:])) for y in patterns];den=math.fsum(weights)
for a in (-2.,0.,2.):
    p=[sigmoid(a-delta/2)]*3+[sigmoid(a+delta/2)]*3
    masses=[math.prod(pi if yi else 1-pi for pi,yi in zip(p,y)) for y in patterns];z=math.fsum(masses)
    for mass,w in zip(masses,weights):near(mass/z,w/den,1e-12);enumerations+=1
for row in [[0,3,0,3],[3,0,3,0],[1,2,0,0],[0,0,1,2]]:
    for d in (-2.,0.,2.):near(conditional(d,[row])[3],conditional(0,[row])[3],1e-12)
assert math.log(math.comb(6,3))!=2*math.log(math.comb(3,1))
# Rebuild common full-support parent from raw FIT, not previous MODEL weights.
parent=load(H/'LEGAL_PARENT.json');chars=Counter(c for t in train for c in t if c!=' ')
assert parent['chars']=={key(c):n for c,n in chars.items()} and parent['char_total']==sum(chars.values())
white=[z for z in range(EOS) if not 0xd800<=z<=0xdfff and chr(z).isspace()]
U=EOS-2048-len(white);assert parent['U']==U;near((sum(chars.values())+1)/(parent['char_total']+1),1)
near((sum(parent['boundary_counts'].values())+len(white)+1)/(parent['chunks']+parent['boundary_size']),1)
def cp(c):
    assert not c.isspace() and not 0xd800<=ord(c)<=0xdfff
    return (chars.get(c,0)+1/U)/(sum(chars.values())+1)
def logG(w):return math.log(parent['stop'])+math.fsum(math.log1p(-parent['stop'])+math.log(cp(c)) for c in w)
gs=[math.exp(logG(w)) for w in S];K=.75+.25*sum(gs)
def logword(p,w,d):
    v=math.log(K*(p if w==S[0] else 1-p)) if w in S else math.log(.25)+logG(w)
    return v+math.log((parent['boundary_counts'].get(str(d),0)+1)/(parent['chunks']+parent['boundary_size']))
def logprefix(p,u):
    matches=[i for i,w in enumerate(S) if w.startswith(u)]
    if not matches:return math.log(.25)+logG(u)-math.log(parent['stop'])
    gp=math.exp(logG(u))/parent['stop']
    return math.log(.25*(gp-sum(gs[i] for i in matches))+K*sum(p if i==0 else 1-p for i in matches))
sourceN=[sum(map(sum,t)) for t in tab];assert sourceN==model['source_N']
sourceKT=[(sum(r[0] for r in t)+.5)/(sum(map(sum,t))+1) for t in tab];globalKT=(sum(r[0] for t in tab for r in t)+.5)/(sum(sourceN)+1)
vec(sourceKT,model['source_KT']);near(globalKT,model['global_KT'])
def read(name,sword,aword):
    s=src.get(sword);a=ctx.get(aword)
    if s is None:return globalKT
    if name=='SOURCE_KT':return sourceKT[s]
    if name=='GLOBAL_KT':return globalKT
    m=model['models'][name]
    if 'alpha' in m:return sigmoid(m['alpha'][s]+m['delta'][m['z'][s]]*(m['u'][a]-.5 if a is not None else 0))
    if a is None:return sourceKT[s] if m['kind']=='ABSOLUTE' else sigmoid(m['coefficients'][s])
    return sigmoid(sum(x*v for x,v in zip(features(m['kind'],s,a,m['z'],m['u']),m['coefficients'])))
prediction=load(H/'PREDICTIONS.json');names=prediction['models'];result=load(H/'RESULT.json');docs=load(H/'DEVELOPMENT_DOCS.json')
inverse={e['key']:e['word'] for k in ('sources','contexts') for e in oldbook[k]};expected_docs=Counter()
for r in load(OLD/'HIDDEN.json'):
    for y,n in [(0,r['output0']),(1,r['n']-r['output0'])]:expected_docs[inverse[r['context']]+' '+inverse[r['source']]+' '+S[y]]+=n
assert Counter(docs)==expected_docs
assert len(docs)==400 and names==result['models'];loss=[0.]*len(names);i=0;N=0
for di,text in enumerate(docs):
    history=[]
    for w,d in [(w,32 if j<2 else EOS) for j,w in enumerate(text.split(' '))]:
        sw=history[-1] if history else '';aw=history[-2] if len(history)>=2 else '';row=prediction['rows'][i];i+=1
        assert (row['doc'],row['word'],row['boundary'],row['source_word'],row['context_word'])==(di,w,d,sw,aw)
        p=[read(name,sw,aw) for name in names];vec(p,row['p']);logs=[logword(v,w,d) for v in p];vec(logs,row['log_probability'])
        prefix=[[logprefix(v,w[:j]) for v in p] for j in range(len(w)+1)]
        for actual,expected in zip(row['prefix_log_probability'],prefix):vec(actual,expected)
        steps=[[prefix[j+1][a]-prefix[j][a] for a in range(len(names))] for j in range(len(w))]+[[logs[a]-prefix[-1][a] for a in range(len(names))]]
        assert len(steps)==len(row['next_symbol_log_probability'])
        for actual,expected in zip(row['next_symbol_log_probability'],steps):vec(actual,expected)
        for a,v in enumerate(logs):loss[a]-=v/math.log(2)
        N+=len(w)+1;history.append(w)
assert i==1200 and N==2400 and len(prediction['rows'])==i;vec(loss,result['bits'],2e-6)
assert result['provided_parents'] is False and result['independent_test'] is False and result['previously_exposed_development'] is True
gate=all((loss[j]-loss[0])/N>=.002 for j in range(1,len(names)));assert gate==result['quality_gate']
runtime=load(H/'RUNTIME_CHECKS.json');legal_checks=read_checks=0
for r in runtime:
    if r.get('zero_source_N'):near(r['p'],globalKT)
    elif 'model' in r:near(r['p'],read(r['model'],r['source'],r['context']));read_checks+=1
    else:
        p=r['legal_p'];u=r['word'];near(r['log_prefix'],logprefix(p,u));near(r['log_word'],logword(p,u,EOS))
        gp=math.exp(logG(u))/parent['stop'];extended=[j for j,w in enumerate(S) if w.startswith(u) and len(w)>len(u)]
        children=.25*((1-parent['stop'])*gp-sum(gs[j] for j in extended))+K*sum(p if j==0 else 1-p for j in extended)
        ended=K*(p if u==S[0] else 1-p) if u in S else .25*math.exp(logG(u))
        near((children+ended)/math.exp(logprefix(p,u)),1,1e-10);legal_checks+=1
assert read_checks==225 and legal_checks==15 and len(runtime)==249
locked();out={'verdict':'PASS','conditional_scalar_stationarity_checks':scalar_checks,'joint_multiscalar_checks':multi_checks,
    'alpha_restore_checks':alpha_checks,'partition_checks':partition_checks,'zero_delta_reference_invariant':True,
    'uninformative_conditional_fits':unidentifiable,'intercept_elimination_pattern_checks':enumerations,
    'production_raw_events_compared':i,'raw_symbols':N,'production_fallback_reads':read_checks,'legal_analytical_fixtures':legal_checks,
    'quality_gate':gate,'previously_exposed_development':True,'natural_transfer_proven':False,'B140_regret_bound_inherited':False,
    'seconds_internal':time.perf_counter()-tick}
p=H/'AUDIT.json';assert not p.exists();p.write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8');print(json.dumps(out))
