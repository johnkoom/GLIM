import core as c
import json,struct,time
c.verify();start=time.perf_counter();codec=json.loads(json.dumps(c.chain.make_codec()));assert codec==c.load(c.old.old.OLD/'CODEC.json')
perm=c.load(c.old.old.OLD/'PERMUTATION.json');docs=c.chain.documents();c.save('FIXTURE.json',c.fixtures())
g=c.parent.rows(docs,c.PROP);conf=c.parent.rows(docs,c.CONF);a=c.parent.rows(docs,c.chain.A)
prop=c.chain.prepare_parent(c.chain.parent.parent_unjson(c.load(c.old.old.OLD/'PROPOSE_PARENT.json')))
gb=c.parent.base_prob(g,prop);cb=c.parent.base_prob(conf,prop);models={};births={};checks={};cost={}
for kind in c.KINDS:
    t=time.perf_counter();c.save(kind+'_START.json',{'B_rows_constructed':False,'seconds_since_start':t-start})
    sg=c.source(g,kind,codec,perm);sc=c.source(conf,kind,codec,perm);sa=c.source(a,kind,codec,perm);gd=c.data(g,sg,gb);cd=c.data(conf,sc,cb);ad=c.data(a,sa)
    gloo=c.pooled_parts(gd,c.glyph_tables(gd,True),True);gfull=c.pooled_parts(gd,c.glyph_tables(gd));cpool=c.pooled_parts(cd,c.glyph_tables(gd));paths={}
    for field in c.FIELDS:
        paths[field]=c.fit(c.field_data(gd,field,gloo));c.save(kind+'_'+field+'_BIRTH.json',paths[field])
    births[kind]=paths;selected,check=c.confirm(gd,cd,paths,gfull,cpool);checks[kind]=check;c.save(kind+'_CONFIRMATION.json',check)
    for label,candidate in [(('SEPARATE_'+f),{'field':f,'groups':[1<<i for i in range(28)]}) for f in c.FIELDS]+[('MERGE',selected)]:
        name=label+'_'+kind;f=candidate['field'];groups=candidate['groups'];tab=c.stage_tables(c.field_data(ad,f,None),groups) if f else None
        model={'kind':kind,'field':f,'groups':groups,'hist':c.sparse(tab) if f else [],'fallback_is_pooled_stage':True};models[name]=model;c.save(name+'_MODEL.json',model)
        keys=[codec['native58'][i]&((1<<23)-1) for i in range(28)] if kind!='JAMO' else list(range(28));mapping=c.mapping(groups)
        blob=struct.pack('<4sHHB',b'B126',28,len(groups),c.FI[f] if f else 255)+b''.join(struct.pack('<QB',k,int(v)) for k,v in zip(keys,mapping))+b''.join(struct.pack('<I',m) for m in groups)
        (c.H/(name+'_ADDRESS.bin')).write_bytes(blob);reloaded=c.load(c.H/(name+'_MODEL.json'))
        if f:assert c.np.array_equal(c.dense(reloaded['hist'],f),tab)
        cost[name]={'field':f,'groups':len(groups),'stage_count_slots':int(c.np.count_nonzero(tab)) if f else 0,'stage_dense_bytes':tab.nbytes if f else 0,
            'address_binary_bytes':len(blob),'model_json_bytes':(c.H/(name+'_MODEL.json')).stat().st_size}
    cost[kind]={'seconds':time.perf_counter()-t,'pair_evaluations':sum(len(b['pair_evaluations']) for b in paths.values()),'CONF_candidates':len(check)};c.save(kind+'_COST.json',cost[kind])
pool=c.glyph_tables(ad);c.save('POOLED_GLYPH_COUNTS.json',[[int(i),int(pool[i])] for i in c.np.flatnonzero(pool)])
c.save('MODEL.json',models);c.save('BIRTHS.json',births);c.save('CONFIRMATION.json',checks);c.save('ALGORITHM_COST.json',cost)
assert models['MERGE_TRUE']['field']==models['MERGE_JAMO']['field'] and models['MERGE_TRUE']['groups']==models['MERGE_JAMO']['groups']
c.save('MODEL_FREEZE.json',{'sha256':c.sha(c.H/'MODEL.json'),'pooled_sha256':c.sha(c.H/'POOLED_GLYPH_COUNTS.json'),'B_rows_constructed':False,'B_scored':False})
del prop,g,conf,a,gb,cb,gd,cd,ad,sg,sc,sa,gloo,gfull,cpool,tab
b=c.parent.rows(docs,c.chain.B);full=c.chain.prepare_parent(c.chain.parent.parent_unjson(c.load(c.parent.P/'PARENT.json')));base=c.parent.base_prob(b,full)
with c.np.load(c.ROOT/'_glim_relation_group_merge_b125_20261007'/'PREDICTIONS.npz') as z:previous=z['probability'];meta=z['rows']
assert c.np.array_equal(meta,c.np.array([[r[0],r[1],r[2],len(r[3])==2,r[5]] for r in b])) and c.np.max(c.np.abs(previous[:,0]-base[:,0]))<1e-14
q=[previous[:,i] for i in range(7)]
for name in c.NAMES[7:]:
    m=models[name];q.append(c.probability(b,c.source(b,m['kind'],codec,perm),m,pool,base))
q=c.np.column_stack(q);assert c.np.array_equal(q[:,10],q[:,18]);c.np.savez_compressed(c.H/'PREDICTIONS.npz',probability=q,rows=meta)
dense=[];bases=[];snap=[]
for row in [r for r in b if len(r[3])==2 and c.chain.han(r[2])][:2]:
    grid=[(row[0],row[1],y,row[3],row[4],row[5]) for y in range(0xac00,0xd7a4)];bb=c.parent.base_prob(grid,full);one=[]
    for name in c.NAMES[7:]:
        m=models[name];one.append(c.probability(grid,c.source(grid,m['kind'],codec,perm),m,pool,bb))
    dense.append(one);bases.append(bb);snap.append([row[0],row[1],*row[3]])
c.np.savez_compressed(c.H/'DENSE_CHECKS.npz',probability=c.np.array(dense),base=c.np.array(bases),rows=c.np.array(snap))
result=c.summarize(q,b);result.update({'selected':{k:{'field':v['field'],'groups':v['groups']} for k,v in models.items() if k.startswith('MERGE')},
    'TRUE_JAMO_predictions_equal':True,'whole_LM_cost_advantage_measured':False,'new_long_range_relation_roles_discovered':False,'seconds_internal':time.perf_counter()-start})
c.save('RESULT.json',result);c.verify();assert c.sha(c.H/'MODEL.json')==c.load(c.H/'MODEL_FREEZE.json')['sha256']
print(json.dumps({'status':result['status'],'bpc':dict(zip(c.NAMES,result['bpc'])),'ci':result['strongest_doc_ci'],'selected':result['selected'],'seconds':result['seconds_internal']}))
