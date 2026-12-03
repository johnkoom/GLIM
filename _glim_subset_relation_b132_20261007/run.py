"""Bounded subset rule selection before constructing development records."""
import core as c
import time
c.verify();tick=time.perf_counter();codec=c.json.loads(c.json.dumps(c.chain.make_codec()));c.BANK=c.bank(codec)
assert c.BANK==c.load(c.H/'BANK.json')
assert codec==c.load(c.ROOT/'_glim_witness_conditions_b119_20261007'/'CODEC.json')
perm=c.load(c.ROOT/'_glim_witness_conditions_b119_20261007'/'PERMUTATION.json')
c.save('FIXTURE.json',c.synthetic());OLD=c.ROOT/'_glim_parent_excluded_credit_b128_20261007'
with c.np.load(c.ROOT/'_glim_natural_transport_b71_20261003'/'TRAIN_ROWS.npz') as z:
    docs={d:list(map(int,z['y'][z['doc']==d])) for d in sorted(c.chain.A)}
g=c.parent.rows(docs,c.PROP);conf=c.parent.rows(docs,c.CONF);a=c.parent.rows(docs,c.chain.A)
with c.np.load(OLD/'CREDIT_PRIORS.npz') as z:gb=z['excluded'];cb=z['confirm']
gpc=c.np.empty((len(g),19))
for held in c.PROP:
    full=c.chain.prepare_parent(c.chain.parent.parent_unjson(c.load(OLD/('PARENT_EXCLUDE_'+str(held)+'.json'))))
    ix=[i for i,r in enumerate(g) if r[0]==held];gpc[ix]=c.prior_c([g[i] for i in ix],full);del full
full=c.chain.prepare_parent(c.chain.parent.parent_unjson(c.load(c.ROOT/'_glim_witness_conditions_b119_20261007'/'PROPOSE_PARENT.json')))
cpc=c.prior_c(conf,full);del full;c.full_prior_check(g,gb,gpc);c.full_prior_check(conf,cb,cpc)
c.np.savez_compressed(c.H/'C_PRIORS.npz',propose=gpc,confirm=cpc)
models={};births={};checks={};states={};cost={};fallback={};pool=None;selector_paths={}
gm=(1<<28)-1;ss=list(map(int,c.BANK['S']))
sa,sb=next((sa,sb) for sa in ss for sb in ss if not sa&sb)
for name,nodes in [('STATIC_NONE',[]),('STATIC_ALL',[[gm,c.ALLC]]),('STATIC_DISJOINT_S',[[gm,sa],[gm,sb]])]:
    blob=c.pack(nodes);assert c.unpack(blob,codec)==nodes
    selector_paths[name]={'nodes':nodes,'hex':blob.hex()}
for kind in ('TRUE','SHUFFLE','JAMO'):
    gd=c.old.data(g,c.old.source(g,kind,codec,perm),gb);cd=c.old.data(conf,c.old.source(conf,kind,codec,perm),cb)
    ad=c.old.data(a,c.old.source(a,kind,codec,perm));gt=c.tables(gd);at=c.tables(ad);pg=c.old.glyph_tables(gd,True)
    gp=c.prepare(gd,gt,c.old.pooled_parts(gd,pg,True),gpc[gd['idx']],True)
    cp=c.prepare(cd,gt,c.old.pooled_parts(cd,pg.sum(axis=0)),cpc[cd['idx']])
    c.save(kind+'_PROP_COUNT_STATE.json',{'doc_ids':sorted(c.PROP),'doc_source_C':c.legacy.sparse(gt.reshape(-1,19))})
    statefile=kind+'_COUNT_STATE.json'
    c.save(statefile,{'kind':kind,'source_C':c.legacy.sparse(at.sum(axis=0)),'fit_doc_ids':sorted(c.chain.A)})
    states[kind]=c.legacy.dense(c.load(c.H/statefile)['source_C']);assert c.np.array_equal(states[kind],at.sum(axis=0))
    fallback[kind]={'PROP_source_count0_events':int(c.np.sum(gp['source_n']==0)),'CONF_source_count0_events':int(c.np.sum(cp['source_n']==0))}
    for mode,k in c.PATHS:
        if k!=kind:continue
        name=mode+'_'+kind;birth=c.fit(gp,mode);nodes,check=c.confirm(gp,cp,birth)
        births[name]=birth;checks[name]=check
        for i,state in enumerate(birth['states']):
            blob=c.pack(state['nodes']);assert c.unpack(blob,codec)==state['nodes']
            selector_paths[name+'_'+str(i)]={'nodes':state['nodes'],'hex':blob.hex()}
        group=c.np.array([states[kind][c.members(gm,28)].sum(axis=0) for gm,sm in nodes],dtype=c.np.int64).reshape(-1,19)
        model={'kind':kind,'mode':mode,'nodes':nodes,'group_C':c.legacy.sparse(group),'source_state_file':statefile,
            'source_state_sha256':c.sha(c.H/statefile),'outside_policy':'SEPARATED_C','empty_source_policy':'POOLED_C'}
        c.save(name+'_MODEL.json',model);blob=c.pack(nodes);(c.H/(name+'_SELECTOR.bin')).write_bytes(blob)
        restored=c.load(c.H/(name+'_MODEL.json'));restored['nodes']=c.unpack((c.H/(name+'_SELECTOR.bin')).read_bytes(),codec)
        assert restored==model and c.np.array_equal(c.legacy.dense(restored['group_C']),group);models[name]=restored
        cost[name]={'source_C_payload_bytes':int(states[kind].nbytes),'group_C_payload_bytes':int(group.nbytes),'selector_binary_bytes':len(blob),
            'description_bits':c.description(nodes),'source_C_nonzero_slots':int(c.np.count_nonzero(states[kind])),
            'group_C_nonzero_slots':int(c.np.count_nonzero(group)),'model_json_bytes':(c.H/(name+'_MODEL.json')).stat().st_size,
            'shared_source_state_json_bytes':(c.H/statefile).stat().st_size}
    p=c.old.glyph_tables(ad)
    if pool is None:pool=p
    else:assert c.np.array_equal(pool,p)
assert models['PART_TRUE']['nodes']==models['PART_JAMO']['nodes']
c.save('MODEL.json',models);c.save('BIRTHS.json',births);c.save('CONFIRMATION.json',checks);c.save('ALGORITHM_COST.json',cost)
c.save('SELECTOR_PATHS.json',selector_paths)
c.save('POOLED_GLYPH_COUNTS.json',[[int(y),int(pool[y])] for y in c.np.flatnonzero(pool)])
c.save('MODEL_FREEZE.json',{'model_sha256':c.sha(c.H/'MODEL.json'),'pool_sha256':c.sha(c.H/'POOLED_GLYPH_COUNTS.json'),
    'B_rows_constructed':False,'B_scored':False,'count_state_hashes':{k:c.sha(c.H/(k+'_COUNT_STATE.json')) for k in states}})
del gd,cd,ad,gp,cp,gt,at,pg,g,conf,a,gb,cb,gpc,cpc
with c.np.load(c.ROOT/'_glim_natural_transport_b71_20261003'/'TRAIN_ROWS.npz') as z:
    docs={d:list(map(int,z['y'][z['doc']==d])) for d in sorted(c.chain.B)}
b=c.parent.rows(docs,c.chain.B)
full=c.chain.prepare_parent(c.chain.parent.parent_unjson(c.load(c.ROOT/'_glim_conditional_fields_b114_20261006'/'PARENT.json')))
base=c.parent.base_prob(b,full);bpc=c.prior_c(b,full);c.full_prior_check(b,base,bpc)
with c.np.load(c.ROOT/'_glim_factored_relation_write_b131_20261007'/'PREDICTIONS.npz') as z:previous=z['probability'];meta=z['rows']
assert c.np.array_equal(meta,c.np.array([[r[0],r[1],r[2],len(r[3])==2,r[5]] for r in b]))
q=[previous[:,i] for i in range(49)];prepared={}
for mode,kind in c.PATHS:
    if kind not in prepared:
        d=c.old.data(b,c.old.source(b,kind,codec,perm),base)
        prepared[kind]=c.prepare(d,states[kind][None],c.old.pooled_parts(d,pool),bpc[d['idx']])
    d=prepared[kind];out=base[:,0].copy();out[d['idx']]=c.program_q(d,models[mode+'_'+kind]['nodes']);q.append(out)
    fallback[kind]['DEV_source_count0_events']=int(c.np.sum(d['source_n']==0))
q=c.np.column_stack(q);assert q.shape==(24040,53) and c.np.all((q>0)&(q<=1)) and c.np.array_equal(q[:,49],q[:,52])
c.np.savez_compressed(c.H/'PREDICTIONS.npz',probability=q,rows=meta)
del prepared
dense=[];bases=[];snap=[]
for row in [r for r in b if len(r[3])==2 and c.chain.han(r[2])][:2]:
    grid=[(row[0],row[1],y,row[3],row[4],row[5]) for y in range(0xac00,0xd7a4)];bb=c.parent.base_prob(grid,full);pc=c.prior_c(grid,full);one=[]
    for mode,kind in c.PATHS:
        d=c.old.data(grid,c.old.source(grid,kind,codec,perm),bb);p=c.prepare(d,states[kind][None],c.old.pooled_parts(d,pool),pc[d['idx']])
        out=c.program_q(p,models[mode+'_'+kind]['nodes']);assert abs(float(out.sum())-bb[0,1])<1e-12;one.append(out)
    dense.append(one);bases.append(bb);snap.append([row[0],row[1],*row[3]])
c.np.savez_compressed(c.H/'DENSE_CHECKS.npz',probability=c.np.array(dense),base=c.np.array(bases),rows=c.np.array(snap))
r=c.summarize(q,b);r.update({'selected':{k:v['nodes'] for k,v in models.items()},'fallback_events':fallback,
    'proposals_total':sum(len(v['evaluations']) for v in births.values()),'new_learning_paths':4,'new_model_states':4,
    'condition_language_learned':False,'equal_PART_WHOLE_search_capacity':False,'whole_LM_cost_advantage_measured':False,
    'seconds_internal':time.perf_counter()-tick})
c.save('RESULT.json',r);c.verify();assert c.sha(c.H/'MODEL.json')==c.load(c.H/'MODEL_FREEZE.json')['model_sha256']
print(c.json.dumps({'status':r['status'],'new_bpc':dict(zip(c.NAMES[49:],r['bpc'][49:])),'selected':r['selected'],'ci':r['strongest_doc_ci']}))
