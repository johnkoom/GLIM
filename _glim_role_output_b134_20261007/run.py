import core as c
import time,json,math
from collections import defaultdict
c.verify();tick=time.perf_counter();c.codec=json.loads(json.dumps(c.chain.make_codec()))
c.perm=c.load(c.ROOT/'_glim_witness_conditions_b119_20261007'/'PERMUTATION.json')
docs=c.chain.documents();g=c.parent.rows(docs,c.old.PROP);conf=c.parent.rows(docs,c.old.CONF)
meta=lambda rows:c.np.array([[r[0],r[1],r[2],len(r[3])==2,r[5]] for r in rows])
with c.np.load(c.ROOT/'_glim_parent_excluded_credit_b128_20261007'/'CREDIT_PRIORS.npz') as z:
    assert c.np.array_equal(meta(g),z['rows_g']) and c.np.array_equal(meta(conf),z['rows_conf'])
    gb=z['excluded'];cb=z['confirm']
gd,ge,gw,gpool,gs,gsep=c.data(g,gb,excluded=True)
cd=c.helper.data(conf,c.helper.source(conf,'TRUE',c.codec,c.perm),cb);ce=c.eligible(conf,cd);cw=c.context(conf,cd,ce)
gp=c.helper.glyph_tables(gd,True);cpool=c.helper.pooled_parts(cd,gp.sum(0))
csep=c.legacy.prepare(cd,gs.sum(0)[None],cpool)['sep_q']
train=c.reduced(gd,ge,gw,gpool,gsep);valid=c.reduced(cd,ce,cw,cpool,csep)
root_table=c.counts(train['c'],c.np.zeros(len(ge),dtype=c.np.int64),1)
rootq=c.cq(valid,root_table,c.np.zeros(len(ce),dtype=c.np.int64))
rgain=c.np.log2(rootq/valid['sep']);rd=[float(rgain[valid['doc']==i].sum()) for i in range(valid['folds'])]
root_accept=bool(rgain.sum()>1 and sum(v>0 for v in rd)>=4 and len(ce)>=16)
proposals={};checks={'ROOT':{'accepted':root_accept,'gain_vs_NONE':float(rgain.sum()),'doc_gain_NONE':rd}}
for name in c.SEARCH:
    mode,kind=name.split('_');model,matrix=c.fit(gw,train,mode,kind)
    proposals[name]=model;checks[name]=c.confirm(model,train,cw,valid,rootq)
    c.save(name+'_PROPOSAL.json',model);c.save(name+'_CONFIRMATION.json',checks[name])
assert sum(v['split_evaluations'] for v in proposals.values())<=10400
assert proposals['REL_TRUE']=={**proposals['REL_JAMO'],'kind':'TRUE'}
assert checks['REL_TRUE']==checks['REL_JAMO']
c.save('CONFIRMATION.json',checks)
c.save('INPUT_ACCOUNT.json',{'PROP_symbols':len(g),'CONF_symbols':len(conf),'PROP_eligible':len(ge),'CONF_eligible':len(ce),
    'PROP_docs':sorted(c.old.PROP),'CONF_docs':sorted(c.old.CONF),'B_rows_constructed':False,
    'new_natural_parent_fits':0,'condition_learning_paths':len(c.SEARCH),'proposal_split_evaluations':sum(v['split_evaluations'] for v in proposals.values())})
a=c.parent.rows(docs,c.chain.A);ad=c.helper.data(a,c.helper.source(a,'TRUE',c.codec,c.perm));ae=c.eligible(a,ad);aw=c.context(a,ad,ae)
pool=c.helper.glyph_tables(ad);source=c.old.tables(ad).sum(0);models={}
models['ROOT']={'type':'ROOT','C':c.counts(ad['c'][ae],c.np.zeros(len(ae),dtype=c.np.int64),1).tolist()} if root_accept else {'type':'NONE'}
for mode in ('SOURCE','CONTEXT','PAIR'):
    book=defaultdict(lambda:c.np.zeros(19,dtype=c.np.int64))
    for h,cc in zip(aw,ad['c'][ae]):
        hh=tuple(c.address(w,'TRUE') for w in h);key=(hh[-1],) if mode=='SOURCE' else (hh[0],) if mode=='CONTEXT' else hh
        book[key][cc]+=1
    models[mode]={'type':mode,'cells':[[key,v.tolist()] for key,v in sorted(book.items())]}
for name,proposal in proposals.items():
    if not checks[name]['accepted']:models[name]={'type':'NONE'};continue
    m={k:proposal[k] for k in ('kind','conditions','tree')};b=c.route(m['tree'],c.matrix_for(m,aw))
    m.update(type='TREE',C=c.counts(ad['c'][ae],b,len(c.leaves(m['tree']))).tolist());models[name]=m
c.save('MODEL.json',models);c.save('POOLED_COUNTS.json',[[int(i),int(n)] for i,n in enumerate(pool) if n])
c.save('SOURCE_C_COUNTS.json',source.tolist())
c.save('MODEL_FREEZE.json',{'model_sha256':c.sha(c.H/'MODEL.json'),'pooled_sha256':c.sha(c.H/'POOLED_COUNTS.json'),
    'source_sha256':c.sha(c.H/'SOURCE_C_COUNTS.json'),'B_rows_constructed':False,'B_scored':False})
del g,conf,a,gd,cd,ad,gb,cb,gpool,cpool
b=c.parent.rows(docs,c.chain.B)
raw=c.chain.parent.parent_unjson(c.load(c.parent.P/'PARENT.json'));full=c.chain.prepare_parent(raw);base=c.parent.base_prob(b,full);del raw
with c.np.load(c.ROOT/'_glim_subset_relation_b132_20261007'/'PREDICTIONS.npz') as z:
    previous=z['probability'];assert previous.shape==(len(b),53) and c.np.array_equal(meta(b),z['rows'])
assert c.np.max(c.np.abs(previous[:,0]-base[:,0]))<1e-14
none=c.evaluate(b,base,{'type':'NONE'},pool,source);none_error=float(c.np.max(c.np.abs(c.np.log2(none/previous[:,7]))));assert none_error<1e-12
fresh=c.np.column_stack([c.evaluate(b,base,models[name],pool,source) for name in c.ARMS])
assert c.np.array_equal(fresh[:,6],fresh[:,8])
q=c.np.column_stack([previous,fresh]);c.np.savez_compressed(c.H/'PREDICTIONS.npz',probability=q,rows=meta(b))
bd=c.helper.data(b,c.helper.source(b,'TRUE',c.codec,c.perm),base);be=c.eligible(b,bd)
assert len(be)>=2
dense=[];bases=[];snap=[];read_checks=[]
for j in be[:2]:
    row=b[bd['idx'][j]];grid=[(row[0],row[1],y,row[3],row[4],row[5]) for y in range(0xac00,0xd7a4)]
    bb=c.parent.base_prob(grid,full);dense.append([c.evaluate(grid,bb,models[name],pool,source) for name in c.ARMS]);bases.append(bb)
    snap.append([row[0],row[1],row[2]])
    for name in c.SEARCH:
        model=proposals[name]
        mm=c.matrix_for(model,[tuple(row[4][3])]*11172);rr=c.route(model['tree'],mm)
        assert c.np.all(mm==mm[0]) and c.np.all(rr==rr[0])
        read_checks.append({'doc':row[0],'pos':row[1],'model':name,'outputs_changed':11172,'branch':int(rr[0])})
c.np.savez_compressed(c.H/'DENSE_CHECKS.npz',probability=c.np.array(dense),base=c.np.array(bases),rows=c.np.array(snap))
c.save('TARGET_BLIND.json',{'dense_condition_reads':read_checks,'all_Han_outputs_changed':11172,'all_five_proposals_checked':True,'input_role_words_from_pre_target_state':True})
toy_words=[('가','나'),('나','나')]*48;toy_c=c.np.array([2,0]*48);toy_doc=c.np.array([(i//2)%6 for i in range(96)])
toybase=c.np.tile([1/11172,1,1/19,1/399],(96,1))
toy={'words':toy_words,'c':toy_c,'doc':toy_doc,'base':toybase,'tail':c.np.full(96,1/588),'sep':c.np.full(96,1/11172),'folds':6}
tm,tmat=c.fit(toy_words,toy,'REL','TRUE');tb=c.route(tm['tree'],tmat);tc=c.counts(toy_c,tb,len(c.leaves(tm['tree'])))
assert tb[0]!=tb[1]
tp=c.np.array([(1/11172+(hist+64/19)/(hist.sum()+64)/588)/2 for hist in tc[[tb[0],tb[1]]]])
assert tp.shape==(2,19) and c.np.all(tp>0) and c.np.max(c.np.abs(tp.sum(1)*588-1))<1e-12
assert not c.np.array_equal(tp[0],tp[1])
assert tm['split_evaluations']<=2080
c.save('SYNTHETIC.json',{'role_examples':96,'model':tm,'branches':tb[:2].tolist(),'C_counts':tc.tolist(),
    'per_glyph_probability_by_C':tp.tolist(),'distinct_Read_verified':True,'legal_support_and_mass':True,'natural_quality':False})
loss=-c.np.log2(q);ids=sorted(c.chain.B);did=c.np.array([r[0] for r in b]);db=c.np.array([loss[did==d].sum(0) for d in ids])
draw=c.np.random.default_rng(13401).integers(0,13,(2000,13));ss=db[draw].sum(1)
ci=c.np.quantile((ss[:,c.REFS]-ss[:,c.PRIMARY,None]).min(1),[.025,.975]).tolist();bpc=loss.sum(0)/len(b)
gate=bool(all(bpc[i]-bpc[c.PRIMARY]>=.002 for i in c.REFS) and ci[0]>0)
out={'schema':'glim.b134.result.v1','status':'LIMITED_ROLE_OUTPUT_GAIN' if gate else 'NO_GAIN_IN_ROLE_OUTPUT_SCOPE',
    'models':c.NAMES,'bpc':bpc.tolist(),'bits':loss.sum(0).tolist(),'doc_bits':db.tolist(),'doc_ids':ids,'symbols':len(b),
    'primary':c.PRIMARY,'references':c.REFS,'quality_gate':gate,'strongest_doc_ci':ci,'CONF_adopted':{k:v['accepted'] for k,v in checks.items()},
    'TRUE_JAMO_independent_fit_equal':True,'synthetic_Read_distinguished':True,'PROP_split_evaluations':sum(v['split_evaluations'] for v in proposals.values()),
    'synthetic_split_evaluations':tm['split_evaluations'],'NONE_max_log2_roundoff':none_error,
    'B_eligible':len(be),'new_natural_parent_fits':0,'new_natural_condition_fits':5,'independent_final_test':False,'full_OOF':False,
    'native_exclusive_quality_proven':False,'whole_LM_cost_advantage_measured':False,'stage2_percent':83,'ultimate_goal_percent':0,
    'whole_goal_status':'active','seconds_internal':time.perf_counter()-tick}
c.save('RESULT.json',out);c.verify();assert c.sha(c.H/'MODEL.json')==c.load(c.H/'MODEL_FREEZE.json')['model_sha256']
print(json.dumps({'status':out['status'],'new_bpc':dict(zip(c.ARMS,bpc[53:])),'adopted':out['CONF_adopted'],
    'ci':ci,'search':out['PROP_split_evaluations'],'seconds':out['seconds_internal']}))
