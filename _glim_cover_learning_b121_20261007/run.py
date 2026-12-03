import core as c
import struct,time,json
c.verify();start=time.perf_counter();codec=json.loads(json.dumps(c.chain.make_codec()));assert codec==c.load(c.OLD/'CODEC.json');perm=c.load(c.OLD/'PERMUTATION.json')
c.save('FIXTURE.json',c.fixture());docs=c.chain.documents()
g=c.parent.rows(docs,c.PROPOSE);confirm=c.parent.rows(docs,c.CONFIRM);a=c.parent.rows(docs,c.chain.A)
proptables=c.chain.parent.parent_unjson(c.load(c.OLD/'PROPOSE_PARENT.json'))
prop=c.chain.prepare_parent(proptables);cbase=c.parent.base_prob(confirm,prop)
ids,labels=c.targets(g,codec);c.save('PROPOSAL_TARGETS.json',{'row_ids':ids,'labels':labels.tolist(),
    'target_names':['HAS_CODA','CHO_LENGTH_GE8','VOWEL_LENGTH_GE6','CODA_LENGTH_GE8']})
models={};births={};checks={};cost={}
for name,kind,shuffle in c.ARMS:
    t=time.perf_counter();xg=c.parent.x_values(g,kind,codec,perm);xc=c.parent.x_values(confirm,kind,codec,perm)
    ys=c.permute_labels(labels,ids,g) if shuffle else labels
    candidates,trace=c.learn([xg[i] for i in ids],ys,2*c.WIDTH[kind])
    selected,records=c.confirm(g,confirm,xg,xc,cbase,candidates,2*c.WIDTH[kind])
    xa=c.parent.x_values(a,kind,codec,perm);counts=c.hist(a,xa,selected)
    models[name]={'kind':kind,'condition':selected,'hist':c.parent.encode_hist(counts)}
    births[name]={**trace,'kind':kind,'label_shuffle':shuffle};checks[name]=records
    clauses=selected['clauses'] if selected else []
    # Common 128-bit mask/value format, actual byte count; not a minimal packing claim.
    blob=struct.pack('<4sHH',b'B121',2*c.WIDTH[kind],len(clauses))+b''.join(
        r['mask'].to_bytes(16,'little')+r['value'].to_bytes(16,'little') for r in clauses)
    (c.H/(name+'_PREDICATE.bin')).write_bytes(blob)
    cost[name]={'seconds':time.perf_counter()-t,'candidates':len(candidates),
        'single_literal_tests':trace['single_literal_tests'],'seed_attempts':trace['seed_attempts'],
        'selected_clauses':len(clauses),'selected_literals':sum(r['mask'].bit_count() for r in clauses),
        'actual_predicate_binary_bytes':len(blob),'han_count_slots':int(c.np.count_nonzero(counts)),
        'dense_working_count_bytes':counts.nbytes,'compact_model_json_bytes':len(json.dumps(models[name],separators=(',',':')).encode('utf-8'))}
c.save('MODEL.json',models);c.save('BIRTHS.json',births);c.save('CONFIRMATION.json',checks);c.save('ALGORITHM_COST.json',cost)
c.save('MODEL_FREEZE.json',{'model_sha256':c.sha(c.H/'MODEL.json'),'B_scored':False,'B_rows_constructed':False,
    'propose_doc_ids':c.PROPOSE,'confirm_doc_ids':c.CONFIRM,'new_parent_fits':0})
records=c.parent.rows(docs,c.chain.B);full=c.chain.prepare_parent(c.chain.parent.parent_unjson(c.load(c.parent.P/'PARENT.json')))
base=c.parent.base_prob(records,full)
with c.np.load(c.OLD/'PREDICTIONS.npz') as z:old=z['probability'];meta=z['rows']
assert c.np.array_equal(meta,c.np.array([[r[0],r[1],r[2],len(r[3])==2,r[5]] for r in records]))
assert c.np.max(c.np.abs(old[:,0]-base[:,0]))<1e-14
prob=[old[:,i] for i in [0,1,2,3,7]]
for name,kind,_ in c.ARMS:
    m=models[name];xs=c.parent.x_values(records,kind,codec,perm)
    prob.append(c.probability(records,xs,m['condition'],c.parent.decode_hist(m['hist']),base))
prob=c.np.column_stack(prob)
c.np.savez_compressed(c.H/'PREDICTIONS.npz',probability=prob,rows=meta)
# Full legal-output check at two pretarget snapshots; same R prior, new branch counts.
dense=[];densebase=[];snapmeta=[]
for row in [r for r in records if len(r[3])==2 and c.chain.han(r[2])][:2]:
    grid=[(row[0],row[1],y,row[3],row[4],row[5]) for y in range(0xac00,0xd7a4)]
    gb=c.parent.base_prob(grid,full);one=[]
    for name,kind,_ in c.ARMS:
        m=models[name];xs=c.parent.x_values(grid,kind,codec,perm)
        one.append(c.probability(grid,xs,m['condition'],c.parent.decode_hist(m['hist']),gb))
    dense.append(one);densebase.append(gb);snapmeta.append([row[0],row[1],*row[3]])
c.np.savez_compressed(c.H/'DENSE_CHECKS.npz',probability=c.np.array(dense),base=c.np.array(densebase),rows=c.np.array(snapmeta))
result=c.summarize(prob,records);result.update({'seconds_internal':time.perf_counter()-start,
    'condition_selected':{k:m['condition'] for k,m in models.items()},'new_parent_fits':0,
    'whole_LM_cost_advantage_measured':False,'new_relation_roles_discovered':False,
    'propose_symbols':len(g),'confirm_symbols':len(confirm),'fit_symbols':len(a)})
c.save('RESULT.json',result);c.verify();assert c.sha(c.H/'MODEL.json')==c.load(c.H/'MODEL_FREEZE.json')['model_sha256']
print(json.dumps({'status':result['status'],'bpc':dict(zip(c.NAMES,result['bpc'])),'ci':result['strongest_doc_ci'],
    'selected':result['condition_selected'],'seconds':result['seconds_internal']},ensure_ascii=False))
