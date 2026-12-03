import core as c
import json,struct,time
c.verify();start=time.perf_counter();codec=json.loads(json.dumps(c.chain.make_codec()));assert codec==c.load(c.old.OLD/'CODEC.json')
perm=c.load(c.old.OLD/'PERMUTATION.json');docs=c.chain.documents();c.save('FIXTURE.json',c.fixtures())
g=c.parent.rows(docs,c.PROP);confirm=c.parent.rows(docs,c.CONF);a=c.parent.rows(docs,c.chain.A)
prop=c.chain.prepare_parent(c.chain.parent.parent_unjson(c.load(c.old.OLD/'PROPOSE_PARENT.json')))
gb=c.parent.base_prob(g,prop);cb=c.parent.base_prob(confirm,prop);models={};births={};checks={};cost={}
for kind in c.KINDS:
    t=time.perf_counter();c.save(kind+'_START.json',{'B_rows_constructed':False,'seconds_since_start':t-start})
    sg=c.source(g,kind,codec,perm);sc=c.source(confirm,kind,codec,perm);sa=c.source(a,kind,codec,perm)
    gd=c.data(g,sg,gb);cd=c.data(confirm,sc,cb);birth=c.fit(gd);births[kind]=birth;c.save(kind+'_BIRTH.json',birth)
    groups,check=c.confirm(gd,cd,birth);checks[kind]=check;c.save(kind+'_CONFIRMATION.json',check);ad=c.data(a,sa)
    for mode,partition in [('SEPARATE',[1<<i for i in range(28)]),('MERGE',groups)]:
        name=mode+'_'+kind;tab=c.tables(ad,partition);model={'kind':kind,'groups':partition,'hist':c.sparse(tab),'fallback_is_pooled':True}
        models[name]=model;c.save(name+'_MODEL.json',model)
        keys=[codec['native58'][i]&c.FIELD_MASK for i in range(28)] if kind!='JAMO' else list(range(28))
        mapping=c.mapping(partition);blob=struct.pack('<4sHH',b'B125',28,len(partition))+b''.join(struct.pack('<QB',k,int(v)) for k,v in zip(keys,mapping))+b''.join(struct.pack('<I',m) for m in partition)
        (c.H/(name+'_ADDRESS.bin')).write_bytes(blob)
        cost[name]={'groups':len(partition),'count_slots_including_pooled':int(c.np.count_nonzero(tab)),
            'dense_count_bytes':tab.nbytes,'address_binary_bytes':len(blob),'model_json_bytes':(c.H/(name+'_MODEL.json')).stat().st_size}
        reload=c.load(c.H/(name+'_MODEL.json'));assert c.np.array_equal(c.dense(reload['hist']),tab)
    cost[kind]={'seconds':time.perf_counter()-t,'proposal_pair_evaluations':len(birth['pair_evaluations']),
        'merge_count':len(birth['merges']),'CONF_path_candidates':len(check),'source_arrays_bytes':sg.nbytes+sc.nbytes+sa.nbytes}
    c.save(kind+'_COST.json',cost[kind])
c.save('MODEL.json',models);c.save('BIRTHS.json',births);c.save('CONFIRMATION.json',checks);c.save('ALGORITHM_COST.json',cost)
assert models['MERGE_TRUE']['groups']==models['MERGE_JAMO']['groups']
c.save('MODEL_FREEZE.json',{'sha256':c.sha(c.H/'MODEL.json'),'B_rows_constructed':False,'B_scored':False,'new_parent_fits':0})
del prop,g,confirm,a,gb,cb,gd,cd,ad,sg,sc,sa
b=c.parent.rows(docs,c.chain.B);full=c.chain.prepare_parent(c.chain.parent.parent_unjson(c.load(c.parent.P/'PARENT.json')));base=c.parent.base_prob(b,full)
with c.np.load(c.ROOT/'_glim_doc_excluded_growth_b124_20261007'/'PREDICTIONS.npz') as z:old=z['probability'];meta=z['rows']
assert c.np.array_equal(meta,c.np.array([[r[0],r[1],r[2],len(r[3])==2,r[5]] for r in b]))
assert c.np.max(c.np.abs(old[:,0]-base[:,0]))<1e-14
q=[old[:,i] for i in [0,1,2,3,4,6]]
for name in c.NAMES[6:]:
    m=models[name];src=c.source(b,m['kind'],codec,perm);q.append(c.probability(b,src,m['groups'],c.dense(m['hist']),base))
q=c.np.column_stack(q);assert c.np.array_equal(q[:,7],q[:,11]);c.np.savez_compressed(c.H/'PREDICTIONS.npz',probability=q,rows=meta)
dense=[];bases=[];snap=[]
for row in [r for r in b if len(r[3])==2 and c.chain.han(r[2])][:2]:
    grid=[(row[0],row[1],y,row[3],row[4],row[5]) for y in range(0xac00,0xd7a4)];bb=c.parent.base_prob(grid,full);one=[]
    for name in c.NAMES[6:]:
        m=models[name];one.append(c.probability(grid,c.source(grid,m['kind'],codec,perm),m['groups'],c.dense(m['hist']),bb))
    dense.append(one);bases.append(bb);snap.append([row[0],row[1],*row[3]])
c.np.savez_compressed(c.H/'DENSE_CHECKS.npz',probability=c.np.array(dense),base=c.np.array(bases),rows=c.np.array(snap))
result=c.summarize(q,b);result.update({'selected_groups':{k:v['groups'] for k,v in models.items()},'seconds_internal':time.perf_counter()-start,
    'TRUE_JAMO_predictions_equal':True,'R_doc_excluded':False,'full_OOF':False,'whole_LM_cost_advantage_measured':False,'roles_or_long_range_relation_discovered':False})
c.save('RESULT.json',result);c.verify();assert c.sha(c.H/'MODEL.json')==c.load(c.H/'MODEL_FREEZE.json')['sha256']
print(json.dumps({'status':result['status'],'bpc':dict(zip(c.NAMES,result['bpc'])),'ci':result['strongest_doc_ci'],
    'selected_groups':{k:v['groups'] for k,v in models.items() if k.startswith('MERGE')},'seconds':result['seconds_internal']}))
