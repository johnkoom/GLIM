import core as c
import time,json
c.verify();start=time.perf_counter();codec=c.chain.make_codec();docs=c.chain.documents()
perm=c.np.random.default_rng(11901).permutation(11172).tolist()
c.save('CODEC.json',codec);c.save('PERMUTATION.json',perm);c.save('FIXTURE.json',c.fixture())
assert set(c.PROPOSE)|set(c.CONFIRM)==c.chain.A and not set(c.PROPOSE)&set(c.CONFIRM)
g=c.rows(docs,c.PROPOSE);confirm=c.rows(docs,c.CONFIRM);a=c.rows(docs,c.chain.A)
prop_tables=c.chain.parent.parent_fit(docs,set(c.PROPOSE))
c.save('PROPOSE_PARENT.json',c.chain.parent.parent_json(prop_tables))
prop_projected=c.chain.prepare_parent(prop_tables)
gbase=c.base_prob(g,prop_projected);cbase=c.base_prob(confirm,prop_projected)
models={};births={};selection={};cost={}
for name,kind,mode in c.ARMS:
    t=time.perf_counter();xg=c.x_values(g,kind,codec,perm);xc=c.x_values(confirm,kind,codec,perm)
    candidates,trace=c.proposals(g,xg,gbase,kind,mode)
    condition,checks=c.confirmation(g,confirm,xg,xc,cbase,candidates,kind)
    xa=c.x_values(a,kind,codec,perm);hist=c.fit_hist(a,xa,condition)
    models[name]={'kind':kind,'condition':condition,'hist':c.encode_hist(hist)}
    births[name]=trace;selection[name]=checks
    cost[name]={'seconds':time.perf_counter()-t,'candidates':len(candidates),'witnesses':trace['witnesses'],
                'condition_selected':condition is not None,'han_count_slots':int(c.np.count_nonzero(hist)),
                'dense_temporary_count_bytes':int(hist.nbytes),'logical_mask_bit_width':2*c.WIDTH[kind] if condition else 0,
                'compact_model_json_bytes':len(json.dumps(models[name],separators=(',',':')).encode('utf-8'))}
shared=c.fit_hist(a,c.x_values(a,'TRUE',codec,perm),None)
models['SHARED']={'kind':'TRUE','condition':None,'hist':c.encode_hist(shared)}
c.save('MODEL.json',models);c.save('BIRTHS.json',births);c.save('CONFIRMATION.json',selection);c.save('ALGORITHM_COST.json',cost)
c.save('MODEL_FREEZE.json',{'model_sha256':c.sha(c.H/'MODEL.json'),'B_scored':False,'B_rows_constructed':False,
                          'parent_sha256':c.sha(c.P/'PARENT.json'),'propose_doc_ids':c.PROPOSE,'confirm_doc_ids':c.CONFIRM})
# Development data may now be scored. No outcome affects proposals or models.
records=c.rows(docs,c.chain.B)
full_tables=c.chain.parent.parent_unjson(c.load(c.P/'PARENT.json'));projected=c.chain.prepare_parent(full_tables)
base=c.base_prob(records,projected);xs={k:c.x_values(records,k,codec,perm) for k in c.KINDS}
with c.np.load(c.P/'PREDICTIONS.npz') as z:old=z['probability']
oldmeta=c.load(c.P/'SCORE_META.json')
assert [[m['doc'],m['pos'],m['target']] for m in oldmeta]==[[r[0],r[1],r[2]] for r in records]
del oldmeta
with c.np.load(c.ROOT/'_glim_prefix_use_b115_20261006'/'DEVELOPMENT_PREDICTIONS.npz') as z:
    support=z['probability'];oldrows=z['rows']
assert c.np.all(oldrows[:,0]==[r[0] for r in records])
assert c.np.all(oldrows[:,1]==[r[1] for r in records])
assert c.np.max(c.np.abs(oldrows[:,2]-old[:,0]))<1e-14
assert len(records)==24040 and c.np.max(c.np.abs(base[:,0]-old[:,0]))<1e-14
assert c.np.max(c.np.abs(support[:,0]-old[:,0]))<1e-14
prob=[base[:,0],old[:,3],support[:,3]]
for name in ['SHARED']+[r[0] for r in c.ARMS]:
    m=models[name];prob.append(c.probability(records,xs[m['kind']],m['condition'],c.decode_hist(m['hist']),base))
prob=c.np.column_stack(prob)
c.np.savez_compressed(c.H/'PREDICTIONS.npz',probability=prob,rows=c.np.array([[r[0],r[1],r[2],len(r[3])==2,r[5]] for r in records],dtype=c.np.int64))
dense=[];densebase=[];snapmeta=[]
for row in [r for r in records if len(r[3])==2 and c.chain.han(r[2])][:2]:
    grid=[(row[0],row[1],y,row[3],row[4],row[5]) for y in range(0xac00,0xd7a4)]
    gb=c.base_prob(grid,projected);one=[]
    for name in ['SHARED']+[r[0] for r in c.ARMS]:
        m=models[name];gx=c.x_values(grid,m['kind'],codec,perm)
        one.append(c.probability(grid,gx,m['condition'],c.decode_hist(m['hist']),gb))
    dense.append(one);densebase.append(gb);snapmeta.append([row[0],row[1],*row[3]])
c.np.savez_compressed(c.H/'DENSE_CHECKS.npz',probability=c.np.array(dense),base=c.np.array(densebase),rows=c.np.array(snapmeta))
result=c.summarize(prob,records);result.update(seconds_internal=time.perf_counter()-start,
                    condition_selected={k:v['condition'] for k,v in models.items()},
                    propose_symbols=len(g),confirm_symbols=len(confirm),fit_symbols=len(a),
                    whole_LM_cost_advantage_measured=False,new_relation_roles_discovered=False)
c.save('RESULT.json',result);c.verify();assert c.sha(c.H/'MODEL.json')==c.load(c.H/'MODEL_FREEZE.json')['model_sha256']
print(json.dumps({'status':result['status'],'bpc':dict(zip(c.NAMES,result['bpc'])),'ci':result['strongest_doc_ci'],
                  'selected':result['condition_selected'],'seconds':result['seconds_internal']},ensure_ascii=False))
