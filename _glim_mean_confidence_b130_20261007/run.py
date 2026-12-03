"""Fixed distribution/count-size interventions, with native GLIM addresses."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
import hashlib,importlib.util,json,math,time
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent
OLD=ROOT/'_glim_parent_excluded_credit_b128_20261007'
LOSS=ROOT/'_glim_frozen_sharing_loss_b129_20261007'
SEP=ROOT/'_glim_partial_output_merge_b126_20261007'
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def verify():
    for x in load(H/'LOCK.json')['files']:assert sha(x['path'])==x['sha256'],x['path']
def save(n,x):
    p=H/n;assert not p.exists();p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
verify();tick=time.perf_counter()
sp=importlib.util.spec_from_file_location('b130_native_parent',ROOT/'_glim_conditional_fields_b114_20261006'/'core.py')
chain=importlib.util.module_from_spec(sp);sp.loader.exec_module(chain)
codec=load(ROOT/'_glim_witness_conditions_b119_20261007'/'CODEC.json')
chain.CODE=codec['native58'];chain.FIELDS=codec['legal_fields']
keys={v:i for i,v in enumerate(codec['jong_values'])};assert len(keys)==28
assert all(chain.FIELDS[i]==[i//588,(i//28)%21,i%28] for i in range(11172))
raw=chain.parent.parent_unjson(load(ROOT/'_glim_conditional_fields_b114_20261006'/'PARENT.json'))
parent=chain.prepare_parent(raw);del raw
old=load(OLD/'RESULT.json');B=old['doc_ids']
with np.load(ROOT/'_glim_natural_transport_b71_20261003'/'TRAIN_ROWS.npz') as z:
    docs={d:list(map(int,z['y'][z['doc']==d])) for d in B}
w=load(OLD/'MODEL.json')['RLOO_D_WHOLE_TRUE'];groups=w['groups'];assert w['field']=='C' and len(groups)==3
packed=int.from_bytes((OLD/'RLOO_D_WHOLE_TRUE_SELECTOR.bin').read_bytes(),'little')
assert packed&3==0 and (packed>>2)&31==3 and packed>>(7+28*3)==0
assert groups==[(packed>>(7+28*i))&((1<<28)-1) for i in range(3)]
assert all(a&b==0 for i,a in enumerate(groups) for b in groups[i+1:])
sm=load(SEP/'MODEL.json')['SEPARATE_C_TRUE'];assert sm['groups']==[1<<s for s in range(28)]
tab=np.zeros((29,19),dtype=np.int64)
for i,hist in enumerate(sm['hist']):
    for c,n in hist:tab[i,c]=n
assert np.array_equal(tab[-1],tab[:-1].sum(axis=0))
gt=np.zeros((3,19),dtype=np.int64);mapping=np.full(28,-1,dtype=np.int64)
for g,mask in enumerate(groups):
    members=[s for s in range(28) if mask>>s&1];mapping[members]=g;gt[g]=tab[members].sum(axis=0)
    assert dict(enumerate(gt[g]))=={c:dict(w['hist'][g]).get(c,0) for c in range(19)}
ns=tab[:-1].sum(axis=1);ng=gt.sum(axis=1)
pool=np.zeros(11172,dtype=np.int64)
for y,n in load(OLD/'POOLED_GLYPH_COUNTS.json'):pool[y]=n
pcnt=pool.reshape(19,21,28).sum(axis=(1,2));vcnt=pool.reshape(399,28).sum(axis=1)
assert np.array_equal(pcnt,tab[-1]);npool=int(pool.sum())
records=[];rows=[];bases=[]
for d in B:
    two=[];state=(chain.START,chain.START,(),())
    for pos,y in enumerate(docs[d]):
        prior=chain.prior(parent,state,y);active=len(two)==2 and chain.han(y)
        source=keys[codec['native58'][two[-1]-0xac00]&((1<<23)-1)] if active else -1
        group=int(mapping[source]) if active else -1
        c=chain.FIELDS[y-0xac00][0] if active else -1
        rows.append((d,pos,y,int(len(two)==2),int(not state[2]),source,group if group>=0 else (3 if active else -1),c))
        records.append((d,pos,y,tuple(two),state));bases.append(prior)
        if chain.han(y):two=(two+[y])[-2:]
        state=chain.parent.advance(state,y)
rows=np.array(rows,dtype=np.int64);base=np.array(bases);del bases
with np.load(LOSS/'FROZEN_ROWS.npz') as z:assert np.array_equal(rows,z['rows'])
with np.load(OLD/'PREDICTIONS.npz') as z:previous=z['probability'];assert np.array_equal(rows[:,:5],z['rows'])
assert np.max(np.abs(np.log2(previous[:,0]/base[:,0])))<1e-12
ARMS=['SS','SG','GS','GG']
def estimate(src,c,pri):
    src=np.asarray(src,dtype=np.int64);c=np.asarray(c,dtype=np.int64);pri=np.asarray(pri,dtype=np.float64)
    gp=mapping[src];safe=np.maximum(gp,0);N=ns[src];GN=ng[safe]
    fallback=(N==0)|((gp>=0)&(GN==0))
    shared=(gp>=0)&(~fallback)
    a=tab[src,c]/np.maximum(N,1)
    b=gt[safe,c]/np.maximum(GN,1)
    Nbase=N.copy();Nbase[fallback]=npool
    a=np.where(fallback,pcnt[c]/npool,a)
    b=np.where(shared,b,a);GN=np.where(shared,GN,Nbase)
    out=np.empty((len(src),4))
    for j,(emp,Nw) in enumerate(((a,Nbase),(a,GN),(b,Nbase),(b,GN))):
        out[:,j]=(Nw*emp+64*pri)/(Nw+64)
    return out
active=np.flatnonzero(rows[:,6]>=0);yy=rows[active,2]-0xac00;cc=rows[active,7];cv=np.array([chain.FIELDS[int(y)][0]*21+chain.FIELDS[int(y)][1] for y in yy])
r,h,rc,rcv=base[active].T
pp=estimate(rows[active,5],cc,rc/h)
pv=(vcnt[cv]+64*rcv/rc)/(pcnt[cc]+64)
pt=(pool[yy]+64*r/rcv)/(vcnt[cv]+64)
q=np.tile(base[:,0,None],(1,4));q[active]=(r[:,None]+h[:,None]*pp*pv[:,None]*pt[:,None])/2
assert np.all(np.isfinite(q)) and np.all((q>0)&(q<=1))
assert q.shape==(24040,4) and np.max(np.abs(np.log2(q[:,0]/previous[:,7])))<1e-12
inside=(rows[:,6]>=0)&(rows[:,6]<3);outside=rows[:,6]==3;inactive=rows[:,6]<0
assert np.max(np.abs(np.log2(q[inside,3]/previous[inside,33])))<1e-12
assert np.max(np.abs(np.log2(q[outside]/q[outside,0,None])))<1e-12
assert np.max(np.abs(np.log2(q[inactive]/base[inactive,0,None])))<1e-12
np.savez_compressed(H/'PREDICTIONS.npz',probability=q,rows=rows,base=base)
with np.load(H/'PREDICTIONS.npz') as z:assert np.array_equal(q,z['probability']) and np.array_equal(rows,z['rows'])
dense=[];dbase=[];contexts=[];masses=[]
for g in range(3):
    i=int(np.flatnonzero(rows[:,6]==g)[0]);rec=records[i];src=int(rows[i,5]);ys=np.arange(11172,dtype=np.int64)
    b=np.array([chain.prior(parent,rec[4],int(0xac00+y)) for y in ys]);rr,hh,rc,rcv=b.T
    c=np.array([chain.FIELDS[int(y)][0] for y in ys]);cv=np.array([chain.FIELDS[int(y)][0]*21+chain.FIELDS[int(y)][1] for y in ys])
    cp=estimate(np.full(11172,src),c,rc/hh)
    vv=(vcnt[cv]+64*rcv/rc)/(pcnt[c]+64);tt=(pool[ys]+64*rr/rcv)/(vcnt[cv]+64)
    prob=(rr[:,None]+hh[:,None]*cp*vv[:,None]*tt[:,None])/2
    assert np.max(np.abs(prob.sum(axis=0)-hh[0]))<1e-12
    dense.append(prob);dbase.append(b);contexts.append([int(rows[i,0]),int(rows[i,1]),src,g]);masses.append(prob.sum(axis=0).tolist())
np.savez_compressed(H/'DENSE_CHECKS.npz',probability=np.array(dense),base=np.array(dbase),contexts=np.array(contexts))
loss=np.log2(q[:,0,None]/q);loss[:,0]=0.
def effects(values):
    ss,sg,gs,gg=map(float,values)
    return {'mean_at_source_N':gs-ss,'mean_at_group_N':gg-sg,'N_at_source_mean':sg-ss,'N_at_group_mean':gg-gs,
        'interaction':gg-gs-sg+ss,'symmetric_mean':((gs-ss)+(gg-sg))/2,'symmetric_N':((sg-ss)+(gg-gs))/2,'joint':gg-ss}
def aggregate(column):
    out=[]
    for v in sorted(set(map(int,rows[:,column]))):
        mask=rows[:,column]==v;s=loss[mask].sum(axis=0)
        out.append({'key':v,'events':int(mask.sum()),'loss_vs_SS_bits':s.tolist(),'effects':effects(s),
            'positive_loss_bits':np.maximum(loss[mask],0).sum(axis=0).tolist(),'negative_loss_bits':np.minimum(loss[mask],0).sum(axis=0).tolist()})
    return out
parts={'by_group':aggregate(6),'by_source':aggregate(5),'by_document':aggregate(0)}
save('LOSS_PARTITIONS.json',parts)
tot=loss.sum(axis=0);ef=effects(tot)
assert abs(ef['symmetric_mean']+ef['symmetric_N']-ef['joint'])<1e-9
prior_parts=load(LOSS/'LOSS_PARTITIONS.json');expected=sum(x['signed_bits'][0] for x in prior_parts['by_group'] if 0<=x['key'][0]<3)
assert abs(tot[3]-expected)<1e-8
save('COUNT_STATE.json',{'arms':ARMS,'groups':groups,'singleton_C':tab.tolist(),'group_C':gt.tolist(),
    'singleton_N':ns.tolist(),'group_N':ng.tolist(),'outside_policy':'SEPARATE_C','empty_policy':'ALL_ARMS_POOLED',
    'natural_empty_group_events':int(np.sum(inside&np.array([False if s<0 else ns[s]==0 or ng[max(int(mapping[s]),0)]==0 for s in rows[:,5]])))})
def fixture(tab2,groups2,prior):
    n=tab2.sum(axis=1);G=tab2[groups2].sum(axis=0);GN=G.sum();out=[]
    for s in groups2:
        if n[s]==0 or GN==0:
            pool2=tab2.sum(axis=0);p=(pool2+64*prior)/(pool2.sum()+64);out.append(np.tile(p,(4,1)));continue
        a=tab2[s]/n[s];b=G/GN
        out.append(np.array([(N*E+64*prior)/(N+64) for E,N in ((a,n[s]),(a,GN),(b,n[s]),(b,GN))]))
    return np.array(out)
same=fixture(np.array([[2,2],[20,20]]),[0,1],np.array([.8,.2]))
equal_n=np.array([(8*E+64*np.array([.7,.3]))/72 for E in
    (np.array([1.,0.]),np.array([1.,0.]),np.array([.5,.5]),np.array([.5,.5]))])
empty=fixture(np.array([[0,0],[4,3]]),[0,1],np.array([.6,.4]))
all_empty=fixture(np.zeros((2,2),dtype=np.int64),[0,1],np.array([.6,.4]))
assert np.max(np.abs(same[:,0]-same[:,2]))<1e-15 and np.max(np.abs(same[:,1]-same[:,3]))<1e-15
assert np.max(np.abs(equal_n[0]-equal_n[2]))>0.01
assert np.array_equal(equal_n[0],equal_n[1]) and np.array_equal(equal_n[2],equal_n[3])
assert np.max(np.abs(empty[0]-empty[0,0]))<1e-15 and np.max(np.abs(all_empty-np.array([.6,.4])))<1e-15
for x in (same,empty,all_empty):assert np.max(np.abs(x.sum(axis=2)-1))<1e-15
assert np.max(np.abs(equal_n.sum(axis=1)-1))<1e-15
save('FIXTURES.json',{'equal_mean':same.tolist(),'different_mean_equal_N_intervention':equal_n.tolist(),
    'empty_source':empty.tolist(),'empty_group':all_empty.tolist(),'scope':'Algebra and fallback checks only'})
bits=-np.log2(q).sum(axis=0)
verify();save('RESULT.json',{'status':'ANALYSIS_PENDING_AUDIT','arms':ARMS,'symbols':len(rows),'doc_ids':B,
    'bits':bits.tolist(),'bpc':(bits/len(rows)).tolist(),'loss_vs_SS_bits':tot.tolist(),'effects':ef,
    'recorded_group_loss_reproduced_bits':expected,'old_whole_outside_loss_excluded_bits':float(old['bits'][33]-old['bits'][7]-expected),
    'old_control_names':old['models'],'old_control_bpc':old['bpc'],'new_parent_fits':0,'new_count_fits':0,
    'new_frozen_probability_policies':4,'new_learned_groups':0,'quality_adoption_gate_applied':False,
    'independent_final_test':False,'native_exclusive_quality_proven':False,'whole_goal_status':'active',
    'stage2_percent':83,'goal_percent':0,'dense_contexts':contexts,'dense_H_masses':masses,
    'seconds_internal':time.perf_counter()-tick})
print(json.dumps({'status':'ANALYSIS_PENDING_AUDIT','bpc':(bits/len(rows)).tolist(),'effects':ef}))
