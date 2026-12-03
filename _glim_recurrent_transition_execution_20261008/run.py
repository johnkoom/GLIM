"""Prepared single natural-development run; explicit authorization required."""
import io_contract as io
io.verify()  # Before loading parent code, corpus, or invoking a learner.
import time,math,json,gc
import learner as learn
from features import GlyphBits
import adapter as a
start=time.perf_counter();c,book,perm=a.inherited();np=c.np
PROP=[0,9,13,24,28,32];CONF=[38,49,53,69,80,84,88]
KINDS=['TRUE','JAMO','SHUFFLE'];ARMS=[k+'_'+m for k in KINDS for m in ('RECURRENT','ONE_STEP')]
docs=a.documents(c,PROP);g=a.raw(c,docs,PROP)
with np.load(io.ROOT/'_glim_parent_excluded_credit_b128_20261007'/'CREDIT_PRIORS.npz') as z:
    assert np.array_equal(a.metadata(c,g),z['rows_g']);gb=z['excluded'].copy()
gd,gp,gs,gw=a.fit_inherited_counts(c,g,gb)
prop=a.build(c,g,gb,gd,gp,gs,gw,True);assert sum(map(len,prop))==10668
io.save('PROP_ROWS.json',prop);proposals={};proposal_count=0
for kind in KINDS:
    encoder=GlyphBits(book,kind,perm);encoded=a.encode(prop,encoder)
    for one in (False,True):
        name=kind+('_ONE_STEP' if one else '_RECURRENT')
        model=learn.fit(encoded,encoder.width,one);proposals[name]=model
        io.save('PROPOSAL_'+name+'.json',model)  # Retain completed arms on a later cap.
        proposal_count+=model['proposal_evaluations'];assert proposal_count<=6*learn.MAX_PROPOSALS
io.save('PROPOSALS.json',proposals);io.freeze('PROPOSAL_FREEZE.json',['PROPOSALS.json','PROP_ROWS.json'])
del gd,gb;gc.collect()
docs=a.documents(c,CONF);rows=a.raw(c,docs,CONF)
with np.load(io.ROOT/'_glim_parent_excluded_credit_b128_20261007'/'CREDIT_PRIORS.npz') as z:
    assert np.array_equal(a.metadata(c,rows),z['rows_conf']);cb=z['confirm'].copy()
cd=c.words_data(rows,cb);conf=a.build(c,rows,cb,cd,gp.sum(0),gs.sum(0),gw)
assert sum(map(len,conf))==10026
io.save('CONF_ROWS.json',conf)
const={'program':learn.initial(),'counts':[list(map(int,gw.sum(0)))], 'one_step':False}
confirm={};conf_scored={};conf_n=sum(map(len,conf))
root_doc=[sum(-math.log2(row['fixed_probability']) for row in ys) for ys in conf]
for name,model in proposals.items():
    kind=name.split('_',1)[0];encoded=a.encode(conf,GlyphBits(book,kind,perm))
    result=learn.frozen_loss(model,encoded);conf_scored[name]=result
    check=learn.frozen_loss(const,encoded)
    assert max(abs(x-y) for x,y in zip(check['doc_bits'],root_doc))<1e-8,'CONST_ROOT_IDENTITY'
    gains=[x-y for x,y in zip(root_doc,result['doc_bits'])]
    extra=max(0,learn.description(model['program'],model['width'])-learn.description(learn.initial(),model['width']))
    penalty=extra+math.log2(model['proposal_evaluations']+1)
    accepted=bool(model['program']['accepted_edits'] and sum(gains)/conf_n>=.002 and sum(gains)>penalty and sum(x>0 for x in gains)>=4)
    confirm[name]={'accepted':accepted,'doc_gain_ROOT':gains,'gain_bits':sum(gains),'gain_bpc':sum(gains)/conf_n,'penalty':penalty}
io.save('CONFIRMATION.json',confirm);io.save('CONF_PREDICTIONS.json',conf_scored)
capacities={name:{'proposed_states':len(p['program']['trees']),
 'proposed_guards':sum(learn.guards(t) for t in p['program']['trees']),
 'accepted_edits':len(p['program']['accepted_edits']),
 'proposal_evaluations':p['proposal_evaluations'],'eligible_PROP':p['eligible_symbols'],
 'proposal_state_eligible_support':[sum(hist) for hist in p['counts']]} for name,p in proposals.items()}
io.verify_freeze('PROPOSAL_FREEZE.json')
# Full-A emission refit: selected transition programs never change on A/CONF/B.
docs=a.documents(c,PROP+CONF);rows=a.raw(c,docs,PROP+CONF)
base=a.deployment_base(c,rows);ad,ap,asource,aw=a.fit_inherited_counts(c,rows,base)
all_a=a.build(c,rows,base,ad,ap.sum(0),asource.sum(0),aw)
assert sum(map(len,all_a))==20694
io.save('A_ROWS.json',all_a)
models={};all_a_counts={}
for name,model in proposals.items():
    kind=name.split('_',1)[0];encoder=GlyphBits(book,kind,perm);encoded=a.encode(all_a,encoder)
    program=model['program'] if confirm[name]['accepted'] else learn.initial()
    one=model['one_step'];visits=learn.rollout(program,encoded,one);hist,doc_hist=learn.emission_counts(program,encoded,visits)
    models[name]={'program':program,'counts':hist,'one_step':one,'width':encoder.width,'kind':kind,'accepted':confirm[name]['accepted']}
    all_a_counts[name]=doc_hist
io.save('MODELS.json',models);io.save('A_STATE_COUNTS.json',all_a_counts)
io.save('INHERITED_COUNTS.json',{'pool':ap.sum(0).tolist(),'source':asource.sum(0).tolist(),'word':aw.sum(0).tolist()})
io.freeze('MODEL_FREEZE.json',['MODELS.json','A_STATE_COUNTS.json','A_ROWS.json','INHERITED_COUNTS.json','CONFIRMATION.json'])
models=io.load(io.H/'MODELS.json')
del prop,conf,all_a,encoded,proposals,g,cd,ad,gp,gs,gw,cb,base,docs;gc.collect()
# Old NPZ container was read for A rows; B document text/features are formed only now.
docs=a.documents(c,sorted(c.chain.B));b=a.raw(c,docs,c.chain.B);bb=a.deployment_base(c,b)
bd=c.words_data(b,bb);brows=a.build(c,b,bb,bd,ap.sum(0),asource.sum(0),aw)
assert sum(map(len,brows))==24040
io.save('B_ROWS.json',brows)
with np.load(io.ROOT/'_glim_joint_role_stage_b135_20261007'/'PREDICTIONS.npz') as z:
    assert np.array_equal(a.metadata(c,b),z['rows']);previous=z['probability'].copy()
root=np.array([r['fixed_probability'] for ys in brows for r in ys])
assert np.max(np.abs(np.log2(root/previous[:,53])))<1e-12,'INHERITED_ROOT_IDENTITY'
matrix=[];states={};doc_scores={}
for name in ARMS:
    model=models[name];encoder=GlyphBits(book,model['kind'],perm);encoded=a.encode(brows,encoder)
    outcome=learn.frozen_loss(model,encoded);doc_scores[name]=outcome['doc_bits'];states[name]=outcome['states_before_observation']
    probabilities=[]
    for ys,qs in zip(encoded,outcome['states_before_observation']):
        probabilities.extend(learn.probability(row,model['counts'][q]) for row,q in zip(ys,qs))
    matrix.append(probabilities)
matrix=np.asarray(matrix).T;assert matrix.shape==(24040,6)
np.savez_compressed(io.H/'PREDICTIONS.npz',probability=matrix,rows=a.metadata(c,b))
io.save('B_STATES.json',states)
dense=[]
flat=[row for ys in brows for row in ys]
positions=[i for i,row in enumerate(flat) if row['c']>=0][:2];assert len(positions)==2
for index in positions:
    original=b[index];grid=[(original[0],original[1],y,original[3],original[4],original[5]) for y in range(0xac00,0xd7a4)]
    db=a.deployment_base(c,grid);dd=c.words_data(grid,db)
    dense_rows=a.build(c,grid,db,dd,ap.sum(0),asource.sum(0),aw,allow_query_grid=True)[0]
    doc_index=sorted(c.chain.B).index(original[0]);values=[]
    for name in ARMS:
        q=states[name][doc_index][original[1]]
        pp=[learn.probability(row,models[name]['counts'][q]) for row in dense_rows]
        assert abs(sum(pp)-float(db[0,1]))<1e-9,'LEGAL_HAN_MASS'
        values.append(pp)
    dense.append({'raw_index':index,'doc':original[0],'position':original[1],
       'Han_mass':float(db[0,1]),'rows':dense_rows,'probability':values})
io.save('DENSE_CHECKS.json',dense)
loss=-np.log2(matrix);oldloss=-np.log2(previous);docids=sorted(c.chain.B)
old_doc=np.array([oldloss[np.array([r[0] for r in b])==d].sum(0) for d in docids])
new_doc=np.array([doc_scores[n] for n in ARMS]).T
draw=np.random.default_rng(202610084).integers(0,13,(2000,13));primary=0
references=np.column_stack([old_doc,new_doc[:,1]])
samples=references[draw].sum(1).min(1)-new_doc[draw,primary].sum(1)
ci=np.quantile(samples,[.025,.975]).tolist();bits=loss.sum(0);oldbits=oldloss.sum(0)
gain=(min(float(oldbits.min()),float(bits[1]))-float(bits[0]))/24040
quality=bool(models[ARMS[0]]['accepted'] and gain>=.002 and ci[0]>0)
structure_gain=[float((bits[i]-bits[0])/24040) for i in (2,4)]
ss=np.column_stack([new_doc[:,2],new_doc[:,4]])[draw].sum(1).min(1)-new_doc[draw,0].sum(1)
structure_ci=np.quantile(ss,[.025,.975]).tolist()
structure=bool(quality and min(structure_gain)>=.002 and structure_ci[0]>0)
io.save('RESULT.json',{'verdict':'LIMITED_RECURRENT_TRANSITION_DEVELOPMENT_GAIN' if quality else 'NO_GAIN_IN_RECURRENT_TRANSITION_DEVELOPMENT_SCOPE',
 'arms':ARMS,'symbols':24040,'bits':bits.tolist(),'bpc':(bits/24040).tolist(),'doc_bits':new_doc.tolist(),
 'doc_ids':docids,'old_reference_bits':oldbits.tolist(),'old_reference_doc_bits':old_doc.tolist(),
 'strongest_gain_bpc':gain,'strongest_doc_ci':ci,'quality_gate':quality,
 'structure_gain_bpc':structure_gain,'structure_doc_ci':structure_ci,'structure_gate':structure,
 'accepted':{k:v['accepted'] for k,v in models.items()},'proposal_evaluations':proposal_count,
 'capacities':capacities,'representation_search_budget_matched':True,
 'predicate_language_identical':False,'representation_description_penalty_identical':False,
 'independent_final_evidence':False,'new_word_group_final_evidence':False,'speed_advantage':False,
 'whole_goal_achieved':False,'stage2':'83% (5/6)','seconds_internal':time.perf_counter()-start})
io.verify();io.verify_freeze('MODEL_FREEZE.json');assert io.folder_bytes()<=64*1024**2
print(json.dumps({'quality_gate':quality,'structure_gate':structure,'bpc':(bits/24040).tolist(),'strongest_gain_bpc':gain,'ci':ci,'seconds':time.perf_counter()-start}))
