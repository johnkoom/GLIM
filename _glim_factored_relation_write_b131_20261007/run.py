"""Bounded discovery, confirmation, freeze, then exposed development scoring."""
import core as c
import json,time
c.verify();tick=time.perf_counter();codec=json.loads(json.dumps(c.chain.make_codec()))
OLD=c.ROOT/'_glim_parent_excluded_credit_b128_20261007'
assert codec==c.load(c.ROOT/'_glim_witness_conditions_b119_20261007'/'CODEC.json')
perm=c.load(c.ROOT/'_glim_witness_conditions_b119_20261007'/'PERMUTATION.json')
c.save('FIXTURE.json',c.fixtures())
with c.np.load(c.ROOT/'_glim_natural_transport_b71_20261003'/'TRAIN_ROWS.npz') as z:
    docs={d:list(map(int,z['y'][z['doc']==d])) for d in sorted(c.chain.A)}
g=c.parent.rows(docs,c.PROP);conf=c.parent.rows(docs,c.CONF);a=c.parent.rows(docs,c.chain.A)
with c.np.load(OLD/'CREDIT_PRIORS.npz') as z:
    gb=z['excluded'];cb=z['confirm']
    assert c.np.array_equal(z['rows_g'],c.np.array([[r[0],r[1],r[2],len(r[3])==2,r[5]] for r in g]))
    assert c.np.array_equal(z['rows_conf'],c.np.array([[r[0],r[1],r[2],len(r[3])==2,r[5]] for r in conf]))
models={};births={};checks={};cost={};states={};fall={};pool=None
for kind in c.KINDS:
    c.save(kind+'_START.json',{'B_rows_constructed':False})
    gd=c.old.data(g,c.old.source(g,kind,codec,perm),gb);cd=c.old.data(conf,c.old.source(conf,kind,codec,perm),cb)
    ad=c.old.data(a,c.old.source(a,kind,codec,perm))
    gt=c.tables(gd);at=c.tables(ad);poolg=c.old.glyph_tables(gd,True)
    c.save(kind+'_PROP_COUNT_STATE.json',{'doc_ids':sorted(c.PROP),'doc_source_C':c.sparse(gt.reshape(-1,19))})
    gparts=c.old.pooled_parts(gd,poolg,True);cparts=c.old.pooled_parts(cd,poolg.sum(axis=0))
    gp=c.prepare(gd,gt,gparts,True);cp=c.prepare(cd,gt,cparts)
    fall[kind]={'PROP_source_count0_events':int(c.np.sum(gp['source_n']==0)),
        'CONF_source_count0_events':int(c.np.sum(cp['source_n']==0))}
    birth={};check={};state={'kind':kind,'source_C':c.sparse(at.sum(axis=0)),'fit_doc_ids':sorted(c.chain.A)}
    statefile=kind+'_COUNT_STATE.json';c.save(statefile,state);states[kind]=c.dense(c.load(c.H/statefile)['source_C'])
    assert c.np.array_equal(states[kind],at.sum(axis=0))
    for mode in c.MODES:
        b=c.fit(gp,mode);birth[mode]=b;c.save(kind+'_'+mode+'_BIRTH.json',b)
        nodes,record=c.confirm(gp,cp,b);check[mode]=record;c.save(kind+'_'+mode+'_CONFIRMATION.json',record)
        name=mode+'_'+kind;group=c.np.array([states[kind][c.members(mask)].sum(axis=0) for mask,op in nodes],dtype=c.np.int64).reshape(-1,19)
        model={'kind':kind,'mode':mode,'nodes':nodes,'group_C':c.sparse(group),'source_state_file':statefile,'source_state_sha256':c.sha(c.H/statefile),
            'outside_policy':'SEPARATED_C','empty_source_policy':'POOLED_C'}
        c.save(name+'_MODEL.json',model);blob=c.pack(nodes);(c.H/(name+'_SELECTOR.bin')).write_bytes(blob)
        loaded=c.load(c.H/(name+'_MODEL.json'));loaded['nodes']=c.unpack((c.H/(name+'_SELECTOR.bin')).read_bytes())
        assert loaded==model and c.np.array_equal(c.dense(loaded['group_C']),group);models[name]=loaded
        cost[name]={'source_C_payload_bytes':int(states[kind].nbytes),'group_C_payload_bytes':int(group.nbytes),
            'source_C_nonzero_slots':int(c.np.count_nonzero(states[kind])),'group_C_nonzero_slots':int(c.np.count_nonzero(group)),
            'selector_binary_bytes':len(blob),'model_json_bytes':(c.H/(name+'_MODEL.json')).stat().st_size,
            'shared_source_state_json_bytes':(c.H/statefile).stat().st_size,'description_bits':c.description(nodes)}
    births[kind]=birth;checks[kind]=check
    p=c.old.glyph_tables(ad)
    if pool is None:pool=p
    else:assert c.np.array_equal(pool,p)
c.save('MODEL.json',models);c.save('BIRTHS.json',births);c.save('CONFIRMATION.json',checks);c.save('ALGORITHM_COST.json',cost)
c.save('POOLED_GLYPH_COUNTS.json',[[int(y),int(pool[y])] for y in c.np.flatnonzero(pool)])
assert c.load(c.H/'POOLED_GLYPH_COUNTS.json')==c.load(OLD/'POOLED_GLYPH_COUNTS.json')
for mode in c.MODES:assert models[mode+'_TRUE']['nodes']==models[mode+'_JAMO']['nodes']
c.save('MODEL_FREEZE.json',{'sha256':c.sha(c.H/'MODEL.json'),'pool_sha256':c.sha(c.H/'POOLED_GLYPH_COUNTS.json'),
    'B_rows_constructed':False,'B_scored':False,'count_state_hashes':{k:c.sha(c.H/(k+'_COUNT_STATE.json')) for k in c.KINDS}})
del gd,cd,ad,gp,cp,gt,at,gparts,cparts,g,conf,a,gb,cb
with c.np.load(c.ROOT/'_glim_natural_transport_b71_20261003'/'TRAIN_ROWS.npz') as z:
    docs={d:list(map(int,z['y'][z['doc']==d])) for d in sorted(c.chain.B)}
b=c.parent.rows(docs,c.chain.B)
full=c.chain.prepare_parent(c.chain.parent.parent_unjson(c.load(c.ROOT/'_glim_conditional_fields_b114_20261006'/'PARENT.json')))
base=c.parent.base_prob(b,full)
with c.np.load(OLD/'PREDICTIONS.npz') as z:previous=z['probability'];meta=z['rows']
assert c.np.array_equal(meta,c.np.array([[r[0],r[1],r[2],len(r[3])==2,r[5]] for r in b]))
assert c.np.max(c.np.abs(c.np.log2(previous[:,0]/base[:,0])))<1e-12
q=[previous[:,i] for i in range(43)]
for kind,refidx in zip(c.KINDS,(7,11,15)):
    d=c.old.data(b,c.old.source(b,kind,codec,perm),base)
    pp=c.prepare(d,states[kind][None],c.old.pooled_parts(d,pool))
    assert c.np.max(c.np.abs(c.np.log2(pp['sep_q']/previous[d['idx'],refidx])))<1e-12
    fall[kind]['DEV_source_count0_events']=int(c.np.sum(pp['source_n']==0))
    for mode in c.MODES:
        out=base[:,0].copy();out[d['idx']]=c.program_q(pp,models[mode+'_'+kind]['nodes']);q.append(out)
q=c.np.column_stack(q);assert q.shape==(24040,49) and c.np.all((q>0)&(q<=1))
assert c.np.array_equal(q[:,43:45],q[:,47:49])
c.np.savez_compressed(c.H/'PREDICTIONS.npz',probability=q,rows=meta)
dense=[];bases=[];snap=[]
for row in [r for r in b if len(r[3])==2 and c.chain.han(r[2])][:2]:
    grid=[(row[0],row[1],y,row[3],row[4],row[5]) for y in range(0xac00,0xd7a4)];bb=c.parent.base_prob(grid,full);one=[]
    for kind in c.KINDS:
        d=c.old.data(grid,c.old.source(grid,kind,codec,perm),bb);p=c.prepare(d,states[kind][None],c.old.pooled_parts(d,pool))
        for mode in c.MODES:
            out=c.program_q(p,models[mode+'_'+kind]['nodes']);assert abs(float(out.sum())-bb[0,1])<1e-12;one.append(out)
    dense.append(one);bases.append(bb);snap.append([row[0],row[1],*row[3]])
c.np.savez_compressed(c.H/'DENSE_CHECKS.npz',probability=c.np.array(dense),base=c.np.array(bases),rows=c.np.array(snap))
r=c.summarize(q,b);r.update({'selected':{k:v['nodes'] for k,v in models.items()},'fallback_events':fall,
    'new_learning_paths':6,'new_opcode_membership_models':6,'proposals_total':sum(len(p['evaluations']) for k in births.values() for p in k.values()),
    'quality_gate_is_development_only':True,'prediction_policies_more_op_search_capacity':True,
    'whole_LM_cost_advantage_measured':False,'seconds_internal':time.perf_counter()-tick})
c.save('RESULT.json',r);c.verify();assert c.sha(c.H/'MODEL.json')==c.load(c.H/'MODEL_FREEZE.json')['sha256']
print(json.dumps({'status':r['status'],'new_bpc':dict(zip(c.NAMES[43:],r['bpc'][43:])),'selected':r['selected'],
    'proposals':r['proposals_total'],'ci':r['strongest_doc_ci']}))
