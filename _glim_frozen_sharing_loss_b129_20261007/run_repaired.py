"""Frozen prediction analysis with native field addresses; no fitting or new model."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import hashlib,json,math,time
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent
OLD=ROOT/'_glim_parent_excluded_credit_b128_20261007';SEP=ROOT/'_glim_partial_output_merge_b126_20261007'
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def verify():
    for row in load(H/'LOCK_REPAIR.json')['files']:assert sha(row['path'])==row['sha256'],row['path']
def save(name,x):
    p=H/name;assert not p.exists();p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
verify();tick=time.perf_counter()
r=load(OLD/'RESULT.json');models=load(OLD/'MODEL.json');w=models['RLOO_D_WHOLE_TRUE'];p=models['RLOO_D_PARTIAL_TRUE']
assert w['groups'][1:]==p['groups'] and w['hist'][1:]==p['hist'] and w['field']==p['field']=='C'
for name,m in [('RLOO_D_WHOLE_TRUE',w),('RLOO_D_PARTIAL_TRUE',p)]:
    blob=(OLD/(name+'_SELECTOR.bin')).read_bytes();v=int.from_bytes(blob,'little');K=(v>>2)&31
    assert v&3==0 and K==len(m['groups']) and v>>(7+28*K)==0
    assert [(v>>(7+28*i))&((1<<28)-1) for i in range(K)]==m['groups']
codec=load(ROOT/'_glim_witness_conditions_b119_20261007'/'CODEC.json')['native58']
keys=[v&((1<<23)-1) for v in codec[:28]];lookup={key:s for s,key in enumerate(keys)};assert len(lookup)==28
A=[0,9,13,24,28,32,38,49,53,69,80,84,88];B=r['doc_ids']
with np.load(ROOT/'_glim_natural_transport_b71_20261003'/'TRAIN_ROWS.npz') as z:
    docs={d:list(map(int,z['y'][z['doc']==d])) for d in A+B}
with np.load(OLD/'PREDICTIONS.npz') as z:prob=z['probability'];meta=z['rows']
assert prob.shape==(24040,43) and np.max(np.abs(np.log2(prob[:,35]/prob[:,3])))<1e-12
row=[]
for d in B:
    two=[];word=''
    for pos,y in enumerate(docs[d]):
        source=lookup[codec[two[-1]-0xac00]&((1<<23)-1)] if len(two)==2 else -1
        active=len(two)==2 and 0xac00<=y<=0xd7a3
        group=next((i for i,mask in enumerate(w['groups']) if mask>>source&1),3) if active else -1
        outc=((codec[y-0xac00]>>37)&((1<<21)-1)) if active else -1
        if active:
            ckeys=[(codec[c*588]>>37)&((1<<21)-1) for c in range(19)]
            outc=ckeys.index(outc)
        row.append((d,pos,y,int(len(two)==2),int(not word),source if active else -1,group,outc))
        if 0xac00<=y<=0xd7a3:two=(two+[y])[-2:]
        if y==0x110000 or chr(y).isspace():word=''
        else:word+=chr(y)
row=np.array(row,dtype=np.int64);assert np.array_equal(row[:,:5],meta)
comparisons=[('WHOLE_MINUS_SEPARATE',33,7),('PARTIAL_MINUS_SEPARATE',34,7),('PARTIAL_MINUS_WHOLE',34,33),('SEPARATE_MINUS_POOL',7,3),('WHOLE_MINUS_POOL',33,3)]
loss=np.column_stack([np.log2(prob[:,b]/prob[:,a]) for name,a,b in comparisons])
assert np.max(np.abs(loss[:,1]-loss[:,0]-loss[:,2]))<1e-12
inactive=row[:,6]<0;assert np.max(np.abs(loss[inactive]))<1e-12
outside=row[:,6]==3;assert np.max(np.abs(np.log2(prob[outside,33]/prob[outside,3])))<1e-12
np.savez_compressed(H/'FROZEN_ROWS.npz',rows=row,loss_bits=loss)
def aggregate(columns):
    labels,inverse=np.unique(row[:,columns],axis=0,return_inverse=True);records=[]
    for k,key in enumerate(labels):
        v=loss[inverse==k];records.append({'key':list(map(int,key)),'events':len(v),'signed_bits':v.sum(axis=0).tolist(),
            'positive_bits':np.maximum(v,0).sum(axis=0).tolist(),'negative_bits':np.minimum(v,0).sum(axis=0).tolist(),
            'loss_events':(v>1e-12).sum(axis=0).tolist(),'gain_events':(v < -1e-12).sum(axis=0).tolist(),'numerically_neutral_events':(np.abs(v)<=1e-12).sum(axis=0).tolist()})
    assert np.max(np.abs(np.array([v['signed_bits'] for v in records]).sum(axis=0)-loss.sum(axis=0)))<1e-8
    return records
save('LOSS_PARTITIONS.json',{'comparisons':[n for n,a,b in comparisons],
    'by_group':aggregate([6]),'by_source':aggregate([5]),'by_output_C':aggregate([7]),'by_document':aggregate([0]),
    'by_group_source_output_document':aggregate([6,5,7,0]),'group_labels':{'-1':'INACTIVE','0':str(w['groups'][0]),'1':str(w['groups'][1]),'2':str(w['groups'][2]),'3':'OUTSIDE_WHOLE'}})
sm=load(SEP/'MODEL.json')['SEPARATE_C_TRUE'];assert sm['groups']==[1<<s for s in range(28)]
tab=np.zeros((29,19),dtype=np.int64)
for i,hist in enumerate(sm['hist']):
    for c,n in hist:tab[i,c]=n
assert np.array_equal(tab[-1],tab[:-1].sum(axis=0))
cw=np.zeros((4,19),dtype=np.int64)
for i,hist in enumerate(w['hist']):
    for c,n in hist:cw[i,c]=n
assert np.array_equal(cw[-1],tab[-1])
def js_bits(t):
    total=t.sum(axis=0);N=total.sum();value=0.
    if not N:return value
    mean=total/N
    for count in t:
        n=count.sum()
        if n:
            use=count>0;value+=float(np.sum(count[use]*np.log2((count[use]/n)/mean[use])))
    return value
groups=[]
for i,mask in enumerate(w['groups']):
    sources=[s for s in range(28) if mask>>s&1];t=tab[sources];assert np.array_equal(t.sum(axis=0),cw[i])
    members=[]
    for s in sources:
        count=tab[s];n=int(count.sum());members.append({'source':s,'N':n,'count':list(map(int,count)),
            'empirical_C':(count/n).tolist() if n else [0.]*19,'parent_weight_tau64':64/(n+64)})
    N=int(cw[i].sum());groups.append({'group':i,'mask':mask,'N':N,'parent_weight_tau64':64/(N+64),
        'count':list(map(int,cw[i])),'weighted_empirical_divergence_bits':js_bits(t),'members':members})
same=np.array([[2,2],[20,20]],dtype=np.int64);different=np.array([[8,0],[0,8]],dtype=np.int64)
assert abs(js_bits(same))<1e-12 and abs(js_bits(different)-16)<1e-12
prior=np.array([.8,.2]);individual=(same[0]+64*prior)/(same[0].sum()+64);shared=(same.sum(axis=0)+64*prior)/(same.sum()+64)
assert np.max(np.abs(individual-shared))>0.01
save('COUNT_DISTINCTIONS.json',{'groups':groups,'singleton_count_cells_nonzero':int(np.count_nonzero(tab[:-1])),
    'synthetic_equal_empirical_JS_bits':js_bits(same),'synthetic_equal_empirical_smoothed_difference':(shared-individual).tolist(),
    'synthetic_different_empirical_JS_bits':js_bits(different),'quality_cause_identified':False})
totals=loss.sum(axis=0).tolist();expected=[r['bits'][a]-r['bits'][b] for n,a,b in comparisons]
assert np.max(np.abs(np.array(totals)-expected))<1e-7
verify();save('RESULT.json',{'status':'ANALYSIS_PENDING_AUDIT','events':len(row),'comparisons':[n for n,a,b in comparisons],
    'total_signed_loss_bits':totals,'frozen_result_bit_differences':expected,'whole_groups':w['groups'],'partial_groups':p['groups'],
    'new_fits':0,'new_models':0,'independent_final_test':False,'loss_not_pure_empirical_distinction_effect':True,
    'stage2_percent':83,'ultimate_percent':0,'whole_goal_status':'active','seconds_internal':time.perf_counter()-tick})
print(json.dumps({'status':'ANALYSIS_PENDING_AUDIT','total_signed_loss_bits':totals,'group_divergence_bits':[x['weighted_empirical_divergence_bits'] for x in groups]}))
