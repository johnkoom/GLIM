import core as c
import time,json,math,gc
c.verify();tick=time.perf_counter();c.old.codec=json.loads(json.dumps(c.chain.make_codec()))
c.old.perm=c.load(c.ROOT/'_glim_witness_conditions_b119_20261007'/'PERMUTATION.json')
docs=c.chain.documents();g=c.parent.rows(docs,c.old.old.PROP);conf=c.parent.rows(docs,c.old.old.CONF)
meta=lambda rows:c.np.array([[r[0],r[1],r[2],len(r[3])==2,r[5]] for r in rows])
with c.np.load(c.ROOT/'_glim_parent_excluded_credit_b128_20261007'/'CREDIT_PRIORS.npz') as z:
    assert c.np.array_equal(meta(g),z['rows_g']) and c.np.array_equal(meta(conf),z['rows_conf'])
    gb=z['excluded'];cb=z['confirm']
gd=c.words_data(g,gb);gp=c.helper.glyph_tables(gd,True);gs=c.old.old.tables(gd);gw=c.word_counts(g,gd)
train=c.prepare(g,gd,gp,gs,gw,True);cd=c.words_data(conf,cb);valid=c.prepare(conf,cd,gp.sum(0),gs.sum(0),gw)
root=c.root_proposal(train);rootcheck,rootraw=c.root_confirm(root,train,valid)
c.save('ROOT_SELECT_PROPOSAL.json',root);c.save('ROOT_SELECT_CONFIRMATION.json',rootcheck)
checks={'ROOT_SELECT':rootcheck};proposals={}
for name in c.SEARCH:
    kind=name.rsplit('_',1)[1];mode='ABS' if name=='JOINT_ABS_TRUE' else 'REL'
    model,matrix=c.fit(train['words'],train,mode,kind,name=='C_ONLY_TRUE')
    proposals[name]=model;checks[name]=c.confirm(model,train,valid,rootraw)
    c.save(name+'_PROPOSAL.json',model);c.save(name+'_CONFIRMATION.json',checks[name]);del matrix
splits=sum(v['split_evaluations'] for v in proposals.values());fields=sum(v['field_loss_evaluations'] for v in proposals.values())
assert splits<=10400 and fields<=83220
assert proposals['JOINT_REL_TRUE']=={**proposals['JOINT_REL_JAMO'],'kind':'TRUE'}
assert checks['JOINT_REL_TRUE']==checks['JOINT_REL_JAMO']
c.save('CONFIRMATION.json',checks)
c.save('INPUT_ACCOUNT.json',{'PROP_symbols':len(g),'CONF_symbols':len(conf),'PROP_eligible':len(train['y']),'CONF_eligible':len(valid['y']),
    'PROP_docs':sorted(c.old.old.PROP),'CONF_docs':sorted(c.old.old.CONF),'B_rows_constructed':False,'new_natural_parent_fits':0,
    'condition_learning_paths':5,'proposal_split_evaluations':splits,'proposal_field_loss_evaluations':fields,'ROOT_SELECT_loss_evaluations':4})
a=c.parent.rows(docs,c.chain.A);ad=c.words_data(a);ae=c.old.eligible(a,ad)
afit={'words':c.old.context(a,ad,ae),'y':ad['y'][ae]}
pool=c.helper.glyph_tables(ad);source=c.old.old.tables(ad).sum(0);word=c.word_counts(a,ad)
models={'ROOT_SELECT':c.root_model(root['field'],afit) if rootcheck['accepted'] else {'type':'BASE'}}
for name in c.ARMS[1:4]:models[name]=c.full_model(name,afit)
for name,m in proposals.items():models[name]=c.refit(m,afit) if checks[name]['accepted'] else models['ROOT_SELECT']
c.save('MODEL.json',models);c.save('POOLED_COUNTS.json',[[int(i),int(n)] for i,n in enumerate(pool) if n])
c.save('SOURCE_C_COUNTS.json',source.tolist());c.save('WORD_C_COUNTS.json',word.sum(0).tolist())
c.save('MODEL_FREEZE.json',{'model_sha256':c.sha(c.H/'MODEL.json'),'pooled_sha256':c.sha(c.H/'POOLED_COUNTS.json'),
    'source_sha256':c.sha(c.H/'SOURCE_C_COUNTS.json'),'word_sha256':c.sha(c.H/'WORD_C_COUNTS.json'),'B_rows_constructed':False,'B_scored':False})
del g,conf,a,gd,cd,ad,gb,cb,gp,gs,gw,train,valid,afit;gc.collect()
models=c.load(c.H/'MODEL.json');pool=c.np.zeros(11172,dtype=c.np.int64)
for y,n in c.load(c.H/'POOLED_COUNTS.json'):pool[y]=n
source=c.np.array(c.load(c.H/'SOURCE_C_COUNTS.json'),dtype=c.np.int64)
word=c.np.array(c.load(c.H/'WORD_C_COUNTS.json'),dtype=c.np.int64)[None]
b=c.parent.rows(docs,c.chain.B)
raw=c.chain.parent.parent_unjson(c.load(c.parent.P/'PARENT.json'));full=c.chain.prepare_parent(raw);base=c.parent.base_prob(b,full);del raw
with c.np.load(c.ROOT/'_glim_role_output_b134_20261007'/'PREDICTIONS.npz') as z:
    previous=z['probability'];assert previous.shape==(len(b),62) and c.np.array_equal(meta(b),z['rows'])
baseline=c.evaluate(b,base,{'type':'BASE'},pool,source,word)
base_error=float(c.np.max(c.np.abs(c.np.log2(baseline/previous[:,53]))));assert base_error<1e-12
fresh=c.np.column_stack([c.evaluate(b,base,models[name],pool,source,word) for name in c.ARMS])
assert c.np.array_equal(fresh[:,5],fresh[:,8])
q=c.np.column_stack([previous,fresh]);del previous,fresh
c.np.savez_compressed(c.H/'PREDICTIONS.npz',probability=q,rows=meta(b))
bd=c.words_data(b,base);be=c.old.eligible(b,bd);assert len(be)>=2
dense=[];bases=[];snap=[];reads=[]
for j in be[:2]:
    row=b[bd['idx'][j]];grid=[(row[0],row[1],y,row[3],row[4],row[5]) for y in range(0xac00,0xd7a4)]
    bb=c.parent.base_prob(grid,full);dense.append([c.evaluate(grid,bb,models[name],pool,source,word) for name in c.ARMS]);bases.append(bb)
    snap.append([row[0],row[1],row[2]])
    for name in c.SEARCH:
        model=proposals[name];mm=c.old.matrix_for(model,[tuple(row[4][3])]*11172);rr=c.old.route(model['tree'],mm)
        assert c.np.all(mm==mm[0]) and c.np.all(rr==rr[0]);f=c.old.leaves(model['tree'])[rr[0]]['field']
        reads.append({'doc':row[0],'pos':row[1],'model':name,'outputs_changed':11172,'branch':int(rr[0]),'field':f});del mm,rr
c.np.savez_compressed(c.H/'DENSE_CHECKS.npz',probability=c.np.array(dense),base=c.np.array(bases),rows=c.np.array(snap))
c.save('TARGET_BLIND.json',{'dense_condition_reads':reads,'all_Han_outputs_changed':11172,'all_five_proposals_checked':True,'input_role_words_from_pre_target_state':True})
del full,bd,grid,dense,bases,bb;gc.collect()
synthetics=[];syndense=[]
for case in ('V','T'):
    syn,dd=c.synthetic(case);synthetics.append(syn);syndense.append(dd)
c.np.savez_compressed(c.H/'SYNTHETIC_DENSE.npz',probability=c.np.array(syndense))
c.save('SYNTHETIC.json',{'role_examples':192,'cases':synthetics,'natural_quality':False})
ssplits=sum(v['split_evaluations'] for s in synthetics for v in s['fits'].values())
sfields=sum(v['field_loss_evaluations'] for s in synthetics for v in s['fits'].values());assert ssplits<=8320 and sfields<=66576
loss=-c.np.log2(q);ids=sorted(c.chain.B);did=c.np.array([r[0] for r in b]);db=c.np.array([loss[did==d].sum(0) for d in ids])
draw=c.np.random.default_rng(13501).integers(0,13,(2000,13));samples=db[draw].sum(1)
ci=c.np.quantile((samples[:,c.REFS]-samples[:,c.PRIMARY,None]).min(1),[.025,.975]).tolist();bpc=loss.sum(0)/len(b)
scoregate=bool(all(bpc[i]-bpc[c.PRIMARY]>=.002 for i in c.REFS) and ci[0]>0)
gate=bool(checks['JOINT_REL_TRUE']['accepted'] and 'condition' in proposals['JOINT_REL_TRUE']['tree'] and scoregate)
out={'schema':'glim.b135.result.v1','status':'LIMITED_JOINT_ROLE_STAGE_GAIN' if gate else 'NO_GAIN_IN_JOINT_ROLE_STAGE_SCOPE',
    'models':c.NAMES,'bpc':bpc.tolist(),'bits':loss.sum(0).tolist(),'doc_bits':db.tolist(),'doc_ids':ids,'symbols':len(b),
    'primary':c.PRIMARY,'references':c.REFS,'quality_gate':gate,'numerical_score_gate':scoregate,'strongest_doc_ci':ci,
    'CONF_adopted':{k:v['accepted'] for k,v in checks.items()},'TRUE_JAMO_independent_fit_equal':True,'synthetic_Read_distinguished':True,
    'PROP_split_evaluations':splits,'PROP_field_loss_evaluations':fields,'ROOT_SELECT_loss_evaluations':4,
    'synthetic_split_evaluations':ssplits,'synthetic_field_loss_evaluations':sfields,'BASE_B134_ROOT_max_log2_roundoff':base_error,
    'B_eligible':len(be),'new_natural_parent_fits':0,'new_natural_condition_fits':5,'independent_final_test':False,'full_OOF':False,
    'native_exclusive_quality_proven':False,'whole_LM_cost_advantage_measured':False,'stage2_percent':83,'ultimate_goal_percent':0,
    'whole_goal_status':'active','seconds_internal':time.perf_counter()-tick}
c.save('RESULT.json',out);c.verify()
freeze=c.load(c.H/'MODEL_FREEZE.json')
for file,k in [('MODEL.json','model_sha256'),('POOLED_COUNTS.json','pooled_sha256'),('SOURCE_C_COUNTS.json','source_sha256'),('WORD_C_COUNTS.json','word_sha256')]:assert c.sha(c.H/file)==freeze[k]
print(json.dumps({'status':out['status'],'new_bpc':dict(zip(c.ARMS,bpc[62:])),'adopted':out['CONF_adopted'],
    'ci':ci,'search':splits,'fields':fields,'seconds':out['seconds_internal']}))
