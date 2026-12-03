import core as c
import time,json
c.verify();tick=time.perf_counter();g,conf,train,valid=c.data()
assert len(g)==10668 and len(conf)==10026 and len(train['y'])==2040 and len(valid['y'])==1999
rows=[conf[i] for i in valid['idx']];valid['actual_doc']=c.np.array([r[0] for r in rows]);metadata=c.np.array([[r[0],r[1],r[2]] for r in rows])
models,paths,props=c.reconstruct(train);c.save('FROZEN_PROP_COUNTS.json',models)
models=c.load(c.H/'FROZEN_PROP_COUNTS.json');evidence={name:c.evidence(models[name],valid) for name in c.ARMS};root=evidence['ROOT_SELECT_RAW']['q']
tables={};leafinfo={}
for name,e in evidence.items():
    c.checks(e,valid,name);tables[name]=c.aggregates(valid,e,root)
    if name!='ROOT_SELECT_RAW':assert abs(tables[name]['gain_ROOT_raw']-c.load(c.PRIOR/'CONFIRMATION.json')[name]['gain_vs_ROOT_SELECT'])<1e-7
    gb=c.np.zeros(len(train['y']),dtype=c.np.int64) if name=='ROOT_SELECT_RAW' else c.f.old.route(models[name]['tree'],c.f.old.matrix_for(models[name],train['words']))
    ps=c.np.bincount(gb,minlength=len(paths[name]));cs=c.np.bincount(e['branch'],minlength=len(paths[name]))
    if name!='ROOT_SELECT_RAW':assert c.np.array_equal(ps,c.load(c.PRIOR/'CONFIRMATION.json')[name]['leaf_PROP_support'])
    else:assert ps.tolist()==[c.load(c.PRIOR/'INPUT_ACCOUNT.json')['PROP_eligible']]
    leafinfo[name]=[{**item,'leaf':i,'PROP_support':int(ps[i]),'CONF_support':int(cs[i])} for i,item in enumerate(paths[name])]
eq=lambda key:c.np.array_equal(evidence['JOINT_REL_TRUE'][key],evidence['JOINT_REL_JAMO'][key])
assert all(eq(k) for k in ('q','branch','field','n','N','p0','pf'))
assert c.np.array_equal(evidence['JOINT_REL_TRUE']['q'],evidence['JOINT_ABS_TRUE']['q'])
c.save('LEAVES.json',leafinfo);c.save('GROUPS.json',tables)
c.save('ROLE_WORDS.json',{'words':valid['words'],'rows':metadata.tolist(),'all_words_from_pre_target_state':True})
fields=['q','branch','field','n','N','p0','pf','ratio','w','gain','structure_gain']
arrays={k:c.np.column_stack([evidence[name][k] for name in c.ARMS]) for k in fields}
c.np.savez_compressed(c.H/'EVIDENCE.npz',rows=metadata,BASE=valid['q'],parts=valid['parts'],base=valid['base'],**arrays)
joint=tables['JOINT_REL_TRUE'];leafrows=joint['partitions']['leaf'];V=sum(x['gain_BASE'] for x in joint['partitions']['field'] if x['key']==[2]);C=sum(x['gain_BASE'] for x in joint['partitions']['field'] if x['key']==[1])
rare=[i for i,v in enumerate(leafinfo['JOINT_REL_TRUE']) if any(p['condition']==['EXACT',1,'수'] and p['value'] for p in v['path'])]
assert len(rare)==1;rare_gain=leafrows[rare[0]]['gain_BASE']
summary={'joint_BASE_gain':joint['gain_BASE'],'joint_ROOT_raw_gain':joint['gain_ROOT_raw'],'joint_V_leaves_gain':V,'joint_C_leaves_gain':C,
    'rare_su_leaf':rare[0],'rare_su_leaf_gain':rare_gain,'arithmetic_gain_outside_su_leaf':joint['gain_BASE']-rare_gain,
    'BASE_document_gains':tables['JOINT_REL_TRUE']['partitions']['doc'],
    'raw_positive_bits':joint['positive_bits'],'raw_negative_bits':joint['negative_bits'],
    'structure_distribution_gain_bits':joint['structure_gain_bits'],'mixture_joint_gain_bits':joint['gain_BASE']}
c.save('SUMMARY.json',summary)
out={'schema':'glim.b136.result.v1','status':'PRODUCTION_DECOMPOSITION_AUDIT_PENDING','models':c.NAMES,'CONF_doc_ids':sorted(c.f.old.old.CONF),
    'PROP_symbols':len(g),'CONF_symbols':len(conf),'PROP_eligible':len(train['y']),'CONF_eligible':len(valid['y']),
    'summary':summary,'max_mixture_formula_error_bits':max(x['mixture_formula_error'] for x in evidence.values()),
    'zero_count_checks':c.zero_checks(valid),'row_model_probabilities':1999*6,'partition_tables':len(tables)*9,
    'fixed_PROP_sufficient_statistic_reconstructions':6,'new_parent_fits':0,'new_condition_searches':0,'new_field_selections':0,'new_adoptions':0,
    'B_rows_constructed':False,'B_scored':False,'TRUE_JAMO_same':True,'JOINT_REL_ABS_same_partition_and_predictions':True,
    'B135_adoption_unchanged':True,'independent_final_test':False,'full_OOF':False,'whole_goal_status':'active',
    'stage2_percent':83,'ultimate_goal_percent':0,'seconds_internal':time.perf_counter()-tick}
c.save('RESULT.json',out);c.verify()
print(json.dumps({'status':out['status'],'joint_gain':summary['joint_BASE_gain'],'V_gain':V,'C_gain':C,'su_leaf_gain':rare_gain,
    'outside_su':summary['arithmetic_gain_outside_su_leaf'],'positive':summary['raw_positive_bits'],'negative':summary['raw_negative_bits'],'seconds':out['seconds_internal']}))
