import core as c
import json,time
c.verify();start=time.perf_counter();codec=json.loads(json.dumps(c.chain.make_codec()));OLD=c.OLD
assert codec==c.load(OLD/'CODEC.json');perm=c.load(OLD/'PERMUTATION.json');docs=c.chain.documents();c.save('FIXTURE.json',c.fixtures())
g=c.parent.rows(docs,c.PROP);conf=c.parent.rows(docs,c.CONF);a=c.parent.rows(docs,c.chain.A)
prop=c.chain.prepare_parent(c.chain.parent.parent_unjson(c.load(OLD/'PROPOSE_PARENT.json')));gb=c.parent.base_prob(g,prop);cb=c.parent.base_prob(conf,prop);gb=c.credit_parents(docs,g,gb,cb,conf)
models={};births={};checks={};cost={}
for kind in c.KINDS:
    c.save(kind+'_START.json',{'B_rows_constructed':False,'seconds_since_start':time.perf_counter()-start})
    sg=c.source(g,kind,codec,perm);sc=c.source(conf,kind,codec,perm);sa=c.source(a,kind,codec,perm);gd=c.data(g,sg,gb);cd=c.data(conf,sc,cb);ad=c.data(a,sa)
    gloo=c.pooled_parts(gd,c.glyph_tables(gd,True),True);gfull=c.pooled_parts(gd,c.glyph_tables(gd));cpool=c.pooled_parts(cd,c.glyph_tables(gd));births[kind]={};checks[kind]={}
    for mode in c.MODES:
        paths={}
        for f in c.FIELDS:
            paths[f]=c.fit(c.field_data(gd,f,gloo),mode);c.save(kind+'_'+mode+'_'+f+'_BIRTH.json',paths[f])
        births[kind][mode]=paths;selected,check=c.confirm(gd,cd,paths,gfull,cpool);checks[kind][mode]=check;c.save(kind+'_'+mode+'_CONFIRMATION.json',check)
        for policy in ('WHOLE','PARTIAL'):
            candidate=selected[policy];name='RLOO_'+mode+'_'+policy+'_'+kind;f=candidate['field'];groups=candidate['groups'];tab=c.stage_tables(c.field_data(ad,f,None),groups) if f else None
            model={'kind':kind,'mode':mode,'policy':policy,'field':f,'groups':groups,'hist':c.sparse(tab) if f else [],'fallback_is_pooled_stage':True}
            models[name]=model;c.save(name+'_MODEL.json',model);blob=c.pack(f,groups);(c.H/(name+'_SELECTOR.bin')).write_bytes(blob)
            restored=c.unpack((c.H/(name+'_SELECTOR.bin')).read_bytes());assert restored==(f,groups)
            loaded=c.load(c.H/(name+'_MODEL.json'))
            if f:assert c.np.array_equal(c.dense(loaded['hist'],f),tab)
            loaded['field'],loaded['groups']=restored;models[name]=loaded
            cost[name]={'field':f,'groups':len(groups),'stage_count_slots':int(c.np.count_nonzero(tab)) if f else 0,'stage_dense_bytes':tab.nbytes if f else 0,
                'selector_binary_bytes':len(blob),'model_json_bytes':(c.H/(name+'_MODEL.json')).stat().st_size,'description_bits':c.description(groups)}
pool=c.glyph_tables(ad);c.save('POOLED_GLYPH_COUNTS.json',[[int(i),int(pool[i])] for i in c.np.flatnonzero(pool)])
c.save('MODEL.json',models);c.save('BIRTHS.json',births);c.save('CONFIRMATION.json',checks);c.save('ALGORITHM_COST.json',cost)
for label in c.LABELS:assert models[label+'_TRUE']['field']==models[label+'_JAMO']['field'] and models[label+'_TRUE']['groups']==models[label+'_JAMO']['groups']
c.save('MODEL_FREEZE.json',{'sha256':c.sha(c.H/'MODEL.json'),'pooled_sha256':c.sha(c.H/'POOLED_GLYPH_COUNTS.json'),'B_rows_constructed':False,'B_scored':False})
del prop,g,conf,a,gb,cb,gd,cd,ad,sg,sc,sa,gloo,gfull,cpool,tab
b=c.parent.rows(docs,c.chain.B);full=c.chain.prepare_parent(c.chain.parent.parent_unjson(c.load(c.parent.P/'PARENT.json')));base=c.parent.base_prob(b,full)
with c.np.load(c.ROOT/'_glim_sparse_relation_write_b127_20261007'/'PREDICTIONS.npz') as z:previous=z['probability'];meta=z['rows']
assert c.np.array_equal(meta,c.np.array([[r[0],r[1],r[2],len(r[3])==2,r[5]] for r in b])) and c.np.max(c.np.abs(previous[:,0]-base[:,0]))<1e-14
q=[previous[:,i] for i in range(31)]
for name in c.NAMES[31:]:
    m=models[name];q.append(c.probability(b,c.source(b,m['kind'],codec,perm),m,pool,base))
q=c.np.column_stack(q)
for i in range(4):assert c.np.array_equal(q[:,31+i],q[:,39+i])
c.np.savez_compressed(c.H/'PREDICTIONS.npz',probability=q,rows=meta)
dense=[];bases=[];snap=[]
for row in [r for r in b if len(r[3])==2 and c.chain.han(r[2])][:2]:
    grid=[(row[0],row[1],y,row[3],row[4],row[5]) for y in range(0xac00,0xd7a4)];bb=c.parent.base_prob(grid,full);one=[]
    for name in c.NAMES[31:]:
        m=models[name];one.append(c.probability(grid,c.source(grid,m['kind'],codec,perm),m,pool,bb))
    dense.append(one);bases.append(bb);snap.append([row[0],row[1],*row[3]])
c.np.savez_compressed(c.H/'DENSE_CHECKS.npz',probability=c.np.array(dense),base=c.np.array(bases),rows=c.np.array(snap))
r=c.summarize(q,b);r.update({'selected':{k:{'field':v['field'],'groups':v['groups']} for k,v in models.items()},'TRUE_JAMO_predictions_equal':True,
    'whole_LM_cost_advantage_measured':False,'seconds_internal':time.perf_counter()-start})
c.save('RESULT.json',r);c.verify();assert c.sha(c.H/'MODEL.json')==c.load(c.H/'MODEL_FREEZE.json')['sha256']
print(json.dumps({'status':r['status'],'bpc':dict(zip(c.NAMES,r['bpc'])),'selected':r['selected'],'ci':r['strongest_doc_ci'],'seconds':r['seconds_internal']}))
