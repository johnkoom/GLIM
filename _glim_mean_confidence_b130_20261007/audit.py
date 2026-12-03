"""Independent Unicode/Counter verification of all fixed interventions."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
import hashlib,importlib.util,json,math,time
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent
OLD=ROOT/'_glim_parent_excluded_credit_b128_20261007'
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def verify():
    for x in load(H/'LOCK.json')['files']:assert sha(x['path'])==x['sha256'],x['path']
verify();tick=time.perf_counter();assert not(H/'AUDIT.json').exists()
sp=importlib.util.spec_from_file_location('b130_unicode_reference',ROOT/'_glim_node_credit_b117_20261006'/'reference.py')
ref=importlib.util.module_from_spec(sp);sp.loader.exec_module(ref)
sp=importlib.util.spec_from_file_location('b130_encoder_check',ROOT/'glim_encoder.py')
enc=importlib.util.module_from_spec(sp);sp.loader.exec_module(enc)
codec=load(ROOT/'_glim_witness_conditions_b119_20261007'/'CODEC.json')
assert [int(enc.encode_syllable(chr(0xac00+i)),2) for i in range(11172)]==codec['native58']
inverse={v:chr(0xac00+i) for i,v in enumerate(codec['native58'])}
def word(key):return ''.join(inverse[v] if t=='G' else chr(v) for t,v in key)
def decoded_key(name,key):
    if name in ('U','c1','c2'):return tuple(key)
    if name=='u':return word(key)
    assert name=='RECENT';return tuple(word(k) for k in key)
frozen={}
for name,rows in load(ROOT/'_glim_conditional_fields_b114_20261006'/'PARENT.json').items():
    frozen[name]={decoded_key(name,k):(dict(c),n) for k,c,n in rows}
assert set(frozen)=={n for n,a in ref.LAYERS}
A=[0,9,13,24,28,32,38,49,53,69,80,84,88];B=[2,11,22,26,30,34,47,51,55,78,82,86,90]
assert not(set(A)&set(B))
with np.load(ROOT/'_glim_natural_transport_b71_20261003'/'TRAIN_ROWS.npz') as z:
    docs={d:list(map(int,z['y'][z['doc']==d])) for d in A+B}
R={n:defaultdict(Counter) for n,a in ref.LAYERS};counts=[Counter() for _ in range(28)];pool=Counter()
for d in A:
    state=(ref.START,ref.START,'',());two=[]
    for y in docs[d]:
        for name,tau in ref.LAYERS:
            if name in ('u','RECENT') and not ref.enabled(state):continue
            R[name][ref.key(state,name)][y]+=1
        if len(two)==2 and ref.han(y):
            source=(two[-1]-0xac00)%28;c=(y-0xac00)//588;counts[source][c]+=1;pool[y]+=1
        if ref.han(y):two=(two+[y])[-2:]
        state=ref.advance(state,y)
parent={};parent_cells=0
for name,book in R.items():
    assert set(book)==set(frozen[name]);parent[name]={}
    for k,counter in book.items():
        hist,N=frozen[name][k];assert dict(counter)==hist and sum(hist.values())==N;parent_cells+=len(hist)
        han=Counter({y:n for y,n in hist.items() if ref.han(y)});hg,nh,C,CV=ref.stats(han)
        parent[name][k]=(hist,N,nh,C,CV)
del R,frozen
sm=load(ROOT/'_glim_partial_output_merge_b126_20261007'/'MODEL.json')['SEPARATE_C_TRUE']
assert sm['groups']==[1<<s for s in range(28)]
pooledC=Counter();pooledCV=Counter()
for y,n in pool.items():
    c,v,t=ref.fields(y);pooledC[c]+=n;pooledCV[c,v]+=n
assert [dict(c) for c in counts]+[dict(pooledC)]==[dict(c) for c in sm['hist']]
assert dict(pool)=={0xac00+y:n for y,n in load(OLD/'POOLED_GLYPH_COUNTS.json')}
w=load(OLD/'MODEL.json')['RLOO_D_WHOLE_TRUE'];groups=w['groups']
members=[[s for s in range(28) if mask&(1<<s)] for mask in groups]
assert all(not(a&b) for i,a in enumerate(groups) for b in groups[i+1:])
gcounts=[sum((counts[s] for s in m),Counter()) for m in members]
assert [dict(c) for c in gcounts]+[dict(pooledC)]==[dict(c) for c in w['hist']]
Ns=[sum(c.values()) for c in counts];Ng=[sum(c.values()) for c in gcounts];Np=sum(pool.values())
def group(source):return next((g for g,m in enumerate(members) if source in m),-1)
def predict(y,base,source,g):
    r,h,rc,rcv=base
    if source<0 or not ref.han(y):return [r]*4
    c,v,t=ref.fields(y);prior=rc/h
    n=Ns[source]
    if n==0 or (g>=0 and Ng[g]==0):
        E=pooledC.get(c,0)/Np;n=Np;Eg=E;gn=n
    else:
        E=counts[source].get(c,0)/n
        Eg=gcounts[g].get(c,0)/Ng[g] if g>=0 else E;gn=Ng[g] if g>=0 else n
    pv=(pooledCV.get((c,v),0)+64*rcv/rc)/(pooledC.get(c,0)+64)
    pt=(pool.get(y,0)+64*r/rcv)/(pooledCV.get((c,v),0)+64)
    return [(r+h*((N*e+64*prior)/(N+64))*pv*pt)/2 for e,N in ((E,n),(E,gn),(Eg,n),(Eg,gn))]
with np.load(H/'PREDICTIONS.npz') as z:q=z['probability'];stored=z['rows'];storedbase=z['base']
with np.load(OLD/'PREDICTIONS.npz') as z:oldq=z['probability'];oldmeta=z['rows']
assert q.shape==(24040,4) and np.all((q>0)&(q<=1));computed=[];rows=[];states={};maxerror=0.;maxbase=0.;i=0
for d in B:
    two=[];state=(ref.START,ref.START,'',())
    for pos,y in enumerate(docs[d]):
        act=len(two)==2 and ref.han(y);s=(two[-1]-0xac00)%28 if act else -1;g=group(s) if act else -1
        row=(d,pos,y,int(len(two)==2),int(not state[2]),s,g if g>=0 else (3 if act else -1),(y-0xac00)//588 if act else -1)
        assert row==tuple(stored[i]) and row[:5]==tuple(oldmeta[i]);base=ref.prior(parent,state,y)
        maxbase=max(maxbase,max(abs(math.log2(a/b)) for a,b in zip(base,storedbase[i])))
        pred=predict(y,base,s,g)
        maxerror=max(maxerror,max(abs(math.log2(a/b)) for a,b in zip(pred,q[i])))
        assert abs(math.log2(pred[0]/oldq[i,7]))<1e-12
        if g>=0:assert abs(math.log2(pred[3]/oldq[i,33]))<1e-12
        else:assert max(abs(math.log2(v/pred[0])) for v in pred)<1e-12
        values=[math.log2(pred[0]/v) for v in pred];computed.append(values);rows.append(row);states[d,pos]=(state,s,g)
        if ref.han(y):two=(two+[y])[-2:]
        state=ref.advance(state,y);i+=1
assert i==24040 and maxerror<1e-12 and maxbase<1e-12
res=load(H/'RESULT.json');assert res['status']=='ANALYSIS_PENDING_AUDIT' and res['arms']==['SS','SG','GS','GG']
tot=[math.fsum(v[j] for v in computed) for j in range(4)]
bits=[math.fsum(-math.log2(float(v[j])) for v in q) for j in range(4)]
assert max(abs(a-b) for a,b in zip(tot,res['loss_vs_SS_bits']))<1e-8
assert max(abs(a-b) for a,b in zip(bits,res['bits']))<1e-7
def effects(v):
    ss,sg,gs,gg=v
    return {'mean_at_source_N':gs-ss,'mean_at_group_N':gg-sg,'N_at_source_mean':sg-ss,'N_at_group_mean':gg-gs,
        'interaction':gg-gs-sg+ss,'symmetric_mean':(gs-ss+gg-sg)/2,'symmetric_N':(sg-ss+gg-gs)/2,'joint':gg-ss}
assert max(abs(v-res['effects'][k]) for k,v in effects(tot).items())<1e-8
assert abs(res['effects']['symmetric_mean']+res['effects']['symmetric_N']-tot[3])<1e-9
parts=load(H/'LOSS_PARTITIONS.json');checked=0
for name,col in [('by_group',6),('by_source',5),('by_document',0)]:
    bins=defaultdict(list)
    for row,v in zip(rows,computed):bins[row[col]].append(v)
    records={r['key']:r for r in parts[name]};assert set(records)==set(bins)
    for k,vs in bins.items():
        rec=records[k];assert rec['events']==len(vs)
        total=[math.fsum(v[j] for v in vs) for j in range(4)]
        pos=[math.fsum(max(v[j],0) for v in vs) for j in range(4)]
        neg=[math.fsum(min(v[j],0) for v in vs) for j in range(4)]
        assert max(abs(a-b) for a,b in zip(total,rec['loss_vs_SS_bits']))<1e-8
        assert max(abs(a-b) for a,b in zip(pos,rec['positive_loss_bits']))<1e-8
        assert max(abs(a-b) for a,b in zip(neg,rec['negative_loss_bits']))<1e-8
        assert max(abs(v-rec['effects'][key]) for key,v in effects(total).items())<1e-8;checked+=21
state=load(H/'COUNT_STATE.json')
assert state['groups']==groups and state['singleton_N']==Ns and state['group_N']==Ng
assert state['singleton_C']==[[c.get(k,0) for k in range(19)] for c in counts]+[[pooledC.get(k,0) for k in range(19)]]
assert state['group_C']==[[c.get(k,0) for k in range(19)] for c in gcounts]
empty_events=sum(0<=row[6]<3 and (Ns[row[5]]==0 or Ng[row[6]]==0) for row in rows)
assert state['natural_empty_group_events']==empty_events
with np.load(H/'DENSE_CHECKS.npz') as z:dq=z['probability'];db=z['base'];contexts=z['contexts']
assert dq.shape==(3,11172,4) and db.shape==(3,11172,4)
densemax=basemax=massmax=0.;densechecked=0
for j,(d,pos,s,g) in enumerate(contexts):
    st,src,gp=states[int(d),int(pos)];assert src==s and gp==g==j
    first=next(row for row in rows if row[6]==g);assert (d,pos)==first[:2]
    values=[];h=None
    for n in range(11172):
        y=0xac00+n;base=ref.prior(parent,st,y);p=predict(y,base,int(s),int(g));values.append(p)
        h=base[1];basemax=max(basemax,max(abs(math.log2(a/b)) for a,b in zip(base,db[j,n])))
        densemax=max(densemax,max(abs(math.log2(a/b)) for a,b in zip(p,dq[j,n])));densechecked+=4
    for k in range(4):
        mass=math.fsum(p[k] for p in values);massmax=max(massmax,abs(mass-h));assert abs(mass-h)<1e-12
assert densemax<1e-12 and basemax<1e-12 and densechecked==134064
def cross(a,b,ns,ng,prior):return [[(N*e+64*p)/(N+64) for e,p in zip(E,prior)] for E,N in ((a,ns),(a,ng),(b,ns),(b,ng))]
fixture=load(H/'FIXTURES.json');same=[cross([.5,.5],[.5,.5],n,44,[.8,.2]) for n in (4,40)]
equal_n=cross([1.,0.],[.5,.5],8,8,[.7,.3]);fallback=[(n+64*p)/71 for n,p in zip((4,3),(.6,.4))]
assert np.max(np.abs(np.array(fixture['equal_mean'])-same))<1e-15
assert np.max(np.abs(np.array(fixture['different_mean_equal_N_intervention'])-equal_n))<1e-15
assert np.max(np.abs(np.array(fixture['empty_source'])[0]-fallback))<1e-15
assert np.max(np.abs(np.array(fixture['empty_group'])-np.array([.6,.4])))<1e-15
assert np.array_equal(np.array(equal_n)[0],np.array(equal_n)[1]) and np.array_equal(np.array(equal_n)[2],np.array(equal_n)[3])
assert max(abs(a-b) for a,b in zip(same[0][0],same[0][1]))>.01
verify()
out={'status':'PASS','events_checked':i,'probabilities_checked':i*4,'metadata_and_native_encoder_checked':11172,
    'parent_count_cells_reconstructed':parent_cells,'singleton_and_pool_count_cells_checked':29*19,
    'partition_effect_values_checked':checked,'dense_probabilities_checked':densechecked,'max_prediction_log2_error':maxerror,
    'max_parent_log2_error':maxbase,'max_dense_log2_error':densemax,'max_dense_parent_log2_error':basemax,'max_H_mass_error':massmax,
    'empty_group_events':empty_events,'synthetic_factor_and_fallback_checks':'PASS','new_main_imported':False,
    'independent_final_test':False,'new_model_adoption':False,'seconds_internal':time.perf_counter()-tick}
(H/'AUDIT.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8');print(json.dumps(out))
