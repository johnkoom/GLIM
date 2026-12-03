import core as c
import struct,time,json
c.verify();start=time.perf_counter();codec=json.loads(json.dumps(c.chain.make_codec()));assert codec==c.load(c.OLD/'CODEC.json')
perm=c.load(c.OLD/'PERMUTATION.json');docs=c.chain.documents();c.save('FIXTURE.json',c.fixture())
g=c.parent.rows(docs,c.PROPOSE);confirm=c.parent.rows(docs,c.CONFIRM);a=c.parent.rows(docs,c.chain.A)
prop=c.chain.prepare_parent(c.chain.parent.parent_unjson(c.load(c.OLD/'PROPOSE_PARENT.json')))
gbase=c.parent.base_prob(g,prop);cbase=c.parent.base_prob(confirm,prop)
models={};births={};checks={};cost={}
for kind in c.KINDS:
    t=time.perf_counter();c.save(kind+'_PHASE_START.json',{'seconds_since_main_start':t-start,'B_rows_constructed':False})
    xg=c.parent.x_values(g,kind,codec,perm);xc=c.parent.x_values(confirm,kind,codec,perm)
    width=2*c.WIDTH[kind];roots,grown,trace=c.learner(g,xg,gbase,width);births[kind]=trace
    c.save(kind+'_BIRTH.json',trace)
    banks,confirm_cost=c.confirm_banks(g,confirm,xg,xc,cbase,roots,grown,width)
    c.save(kind+'_CONFIRMATION.json',{mode:pair[1] for mode,pair in banks.items()})
    xa=c.parent.x_values(a,kind,codec,perm);partial={}
    for mode in ('ROOT','GROW'):
        name=mode+'_'+kind;selected,records=banks[mode]
        counts=c.hist(a,xa,selected,width);m={'kind':kind,'mode':mode,'condition':selected,'hist':c.parent.encode_hist(counts)}
        models[name]=m;partial[name]=m;checks[name]=records;clauses=selected['clauses'] if selected else []
        blob=struct.pack('<4sHH',b'B124',width,len(clauses))+b''.join(
            row['mask'].to_bytes(16,'little')+row['value'].to_bytes(16,'little') for row in clauses)
        (c.H/(name+'_PREDICATE.bin')).write_bytes(blob)
        cost[name]={'candidates':len(records),'selected_literals':sum(row['mask'].bit_count() for row in clauses),
            'actual_predicate_binary_bytes':len(blob),'han_count_slots':int(c.np.count_nonzero(counts)),
            'dense_working_count_bytes':counts.nbytes,'model_compact_json_bytes':len(json.dumps(m,separators=(',',':')).encode('utf-8'))}
    c.save(kind+'_MODEL.json',partial)
    cost[kind]={'seconds':time.perf_counter()-t,'proposal_seconds':trace['seconds'],'proposal_attempts':trace['attempts'],
        'scored_conditions':trace['scored_conditions'],'confirmation':confirm_cost,'joint_score_calls_each_objective':trace['joint_score_calls_each_objective'],
        'joint_event_terms_both_objectives':trace['joint_event_terms_both_objectives'],'packed_source_bytes':trace['packed_source_bytes']}
    c.save(kind+'_PHASE_COST.json',cost[kind])
c.save('MODEL.json',models);c.save('BIRTHS.json',births);c.save('CONFIRMATION.json',checks);c.save('ALGORITHM_COST.json',cost)
c.save('MODEL_FREEZE.json',{'model_sha256':c.sha(c.H/'MODEL.json'),'B_scored':False,'B_rows_constructed':False,
    'propose_doc_ids':c.PROPOSE,'confirm_doc_ids':c.CONFIRM,'new_parent_fits':0})
del prop,gbase,cbase,g,confirm,a,xg,xc,xa
records=c.parent.rows(docs,c.chain.B)
full=c.chain.prepare_parent(c.chain.parent.parent_unjson(c.load(c.parent.P/'PARENT.json')));base=c.parent.base_prob(records,full)
with c.np.load(c.OLD/'PREDICTIONS.npz') as z:old=z['probability'];meta=z['rows']
assert c.np.array_equal(meta,c.np.array([[r[0],r[1],r[2],len(r[3])==2,r[5]] for r in records]))
assert c.np.max(c.np.abs(old[:,0]-base[:,0]))<1e-14
prob=[old[:,i] for i in [0,1,2,3,7]]
for name,kind,_ in c.ARMS:
    m=models[name];xs=c.parent.x_values(records,kind,codec,perm)
    prob.append(c.probability(records,xs,m['condition'],c.parent.decode_hist(m['hist']),base,2*c.WIDTH[kind]))
prob=c.np.column_stack(prob);c.np.savez_compressed(c.H/'PREDICTIONS.npz',probability=prob,rows=meta)
dense=[];densebase=[];snapmeta=[]
for row in [r for r in records if len(r[3])==2 and c.chain.han(r[2])][:2]:
    grid=[(row[0],row[1],y,row[3],row[4],row[5]) for y in range(0xac00,0xd7a4)]
    gb=c.parent.base_prob(grid,full);one=[]
    for name,kind,_ in c.ARMS:
        m=models[name];xs=c.parent.x_values(grid,kind,codec,perm)
        one.append(c.probability(grid,xs,m['condition'],c.parent.decode_hist(m['hist']),gb,2*c.WIDTH[kind]))
    dense.append(one);densebase.append(gb);snapmeta.append([row[0],row[1],*row[3]])
c.np.savez_compressed(c.H/'DENSE_CHECKS.npz',probability=c.np.array(dense),base=c.np.array(densebase),rows=c.np.array(snapmeta))
result=c.summarize(prob,records);result.update({'seconds_internal':time.perf_counter()-start,
    'condition_selected':{name:m['condition'] for name,m in models.items()},'new_parent_fits':0,
    'R_doc_excluded':False,'branch_count_doc_excluded_for_proposals':True,'full_OOF':False,
    'whole_LM_cost_advantage_measured':False,'new_relation_roles_discovered':False,
    'propose_symbols':10668,'confirm_symbols':10026,'fit_symbols':20694})
c.save('RESULT.json',result);c.verify();assert c.sha(c.H/'MODEL.json')==c.load(c.H/'MODEL_FREEZE.json')['model_sha256']
print(json.dumps({'status':result['status'],'bpc':dict(zip(c.NAMES,result['bpc'])),'ci':result['strongest_doc_ci'],
    'selected':result['condition_selected'],'seconds':result['seconds_internal']},ensure_ascii=False))
