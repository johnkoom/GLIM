import time,math,json,copy
import core as c
import numpy as np
import synthetic

c.verify();start=time.perf_counter();docs=c.raw_documents()
synthetic_result=synthetic.run()
c.save('SYNTHETIC_RESULT.json',synthetic_result)
assert all(synthetic_result['gates'].values()),'Synthetic interaction preservation failed; no natural run'
fit=c.parse_docs(docs,c.A)
original=c.load(c.B77/'TRAIN_RECORDS.json')
truth={(x['doc'],x['pos']):(x['w'],x['d']) for x in original}
assert all(truth[(x['doc'],x['pos'])]==(x['w'],x['d']) for x in fit)
parent=c.parent_fit(docs);fit_lp=np.array([c.parent_lp(parent,x) for x in fit])
assert np.all(np.isfinite(fit_lp)) and c.parent_lower_bound(parent)>0
base,yi,rootprob=c.base_fit(fit)
models={name:c.exact_fit(fit,yi,name) for name in ['SOURCE','CONTEXT','PAIR']}
inner_fit=c.parse_docs(docs,c.INNER_FIT);inner_parent=c.parent_fit(docs,c.INNER_FIT)
inner_lp=np.array([c.parent_lp(inner_parent,x) for x in inner_fit])
inner_base,inner_yi,inner_rootprob=c.base_fit(inner_fit)
initial={}
c.save('INNER_COMMON.json',{'base':inner_base,'parent':c.parent_json(inner_parent),'training_docs':sorted(c.INNER_FIT)},64*1024**2)
for kind in ['LEXICAL','ABSOLUTE','RELATIVE']:
    initial[kind]=c.train_tree(inner_fit,inner_lp,inner_base,inner_yi,inner_rootprob,kind)
    c.save('INNER_ARM_'+kind+'.json',initial[kind],64*1024**2)
c.save('INNER_FIT_STATE.json',{'base':inner_base,'models':initial,'parent':c.parent_json(inner_parent),'training_docs':sorted(c.INNER_FIT)},64*1024**2)
c.save('INNER_FREEZE.json',{'sha256':c.sha(c.H/'INNER_FIT_STATE.json'),'inner_valid_scored':False})
inner_valid=c.parse_docs(docs,c.INNER_VALID);valid_lp=np.array([c.parent_lp(inner_parent,x) for x in inner_valid])
for kind in initial:
    selected=c.prune_validation(inner_base,copy.deepcopy(initial[kind]),inner_valid,valid_lp)
    models[kind]=c.recount(base,selected,fit,yi)
parent_artifact={'training_docs':sorted(c.A),'tables':c.parent_json(parent),'minimum_scalar_lower_bound':c.parent_lower_bound(parent)}
model_artifact={'base':base,'models':models,'training_docs':sorted(c.A)}
assert c.compact(parent_artifact)<=64*1024**2 and c.compact(model_artifact)<=64*1024**2
c.save('PARENT.json',parent_artifact,64*1024**2)
c.save('MODEL.json',model_artifact,64*1024**2)
c.save('MODEL_FREEZE.json',{'MODEL':c.sha(c.H/'MODEL.json'),'PARENT':c.sha(c.H/'PARENT.json'),'B_scored':False,'B_used_in_fit':False})
score_start=time.perf_counter();probe=c.parse_docs(docs,c.B);probe_lp=np.array([c.parent_lp(parent,x) for x in probe])
assert all(truth[(x['doc'],x['pos'])]==(x['w'],x['d']) for x in probe)
assert np.all(np.isfinite(probe_lp))
out={};arrays={};counts={}
known={x['y'] for x in fit};known_source={x['native_h'][1] for x in fit};known_pair={x['native_h'] for x in fit}
for split,rows,r_lp in [('FIT',fit,fit_lp),('DEV',probe,probe_lp)]:
    lp,paths=c.score_models(base,models,rows,r_lp)
    symbols=sum(len(x['w'])+1 for x in rows)
    groups={'new_joint_atom':np.array([x['y'] not in known for x in rows]),
            'new_source':np.array([x['native_h'][1] not in known_source for x in rows]),
            'new_pair':np.array([x['native_h'] not in known_pair for x in rows]),
            'mixed_or_nonHan_history':np.array([any(w is not None and not c.han(w) for w in x['native_h']) for x in rows])}
    out[split]={}
    doc=np.array([x['doc'] for x in rows]);docs_used=sorted(set(map(int,doc)))
    for name,p in lp.items():
        gains=(p-lp['ROOT'])/c.LN2
        out[split][name]={'loss_bits':float(-p.sum()/c.LN2),'BPC':float(-p.sum()/c.LN2/symbols),
                          'gain_vs_ROOT_bits':float(gains.sum()),
                          'per_doc_gain_vs_ROOT_bits':[[d,float(gains[doc==d].sum())] for d in docs_used],
                          'groups_vs_ROOT_bits':{n:float(gains[m].sum()) for n,m in groups.items()}}
        arrays[split+'_'+name]=p
    arrays[split+'_R']=r_lp
    counts[split]={'rows':len(rows),'symbols':symbols,'docs':docs_used,'groups':{n:int(m.sum()) for n,m in groups.items()}}
np.savez_compressed(c.H/'PREDICTIONS.npz',**arrays)
freeze=c.load(c.H/'MODEL_FREEZE.json')
assert c.sha(c.H/'MODEL.json')==freeze['MODEL'] and c.sha(c.H/'PARENT.json')==freeze['PARENT']
controls=['R','ROOT','SOURCE','CONTEXT','ADDITIVE','PAIR','LEXICAL','ABSOLUTE']
candidate=out['DEV']['RELATIVE'];gates={'overall_best':candidate['loss_bits']<min(out['DEV'][n]['loss_bits'] for n in controls)-1e-8,
                                     'new_pair_vs_absolute':candidate['groups_vs_ROOT_bits']['new_pair']>out['DEV']['ABSOLUTE']['groups_vs_ROOT_bits']['new_pair']+1e-8,
                                     'new_source_vs_absolute':candidate['groups_vs_ROOT_bits']['new_source']>out['DEV']['ABSOLUTE']['groups_vs_ROOT_bits']['new_source']+1e-8}
docg=np.array([[v for d,v in out['DEV'][n]['per_doc_gain_vs_ROOT_bits']] for n in ['RELATIVE',*controls]])
rng=np.random.default_rng(11003);draw=rng.integers(0,docg.shape[1],(2000,docg.shape[1]));boot=docg[:,draw].sum(axis=2)
ci=np.quantile(boot[0]-boot[1:].max(axis=0),[.025,.975]).tolist();gates['best_control_doc_CI']=ci[0]>0
c.save('RESULT.json',{'status':'LIMITED_DEVELOPMENT_SIGNAL' if all(gates.values()) else 'NO_GAIN_IN_NATURAL_PARTITION_SCOPE',
                      'gates':gates,'DEV_strongest_control_document_CI_bits':ci,'scores':out,'data':counts,
                      'parent_lower_bound':c.parent_lower_bound(parent),'fit_seconds_before_dev':score_start-start,
                      'seconds_internal':time.perf_counter()-start,
                      'native_atoms':len(base['atoms']),'model_compact_bytes':{name:c.compact({**base,'model':m}) for name,m in models.items()},
                      'split_evaluations':{name:m['split_evaluations'] for name,m in models.items() if 'tree' in m},
                      'inner_fit_docs':sorted(c.INNER_FIT),'inner_valid_docs':sorted(c.INNER_VALID),
                      'synthetic_gates':synthetic_result['gates'],
                      'split_bound_per_model':c.BOUNDED_SPLIT_LIMIT,'node_candidate_cap':c.NODE_CANDIDATES,
                      'validation_pruning':{name:m['validation_pruning'] for name,m in models.items() if 'tree' in m},
                      'natural_development_only':True,'fresh_parent_fit_A_only':True,'stage2_percent':83,'goal_percent':0,
                      'scope':'Already exposed TRAIN document split; full chunk/boundary likelihood; no independent new documents, native ownership, whole-LM efficiency or Transformer claim'})
print(json.dumps({'status':c.load(c.H/'RESULT.json')['status'],'DEV_BPC':{n:v['BPC'] for n,v in out['DEV'].items()},'gates':gates,'CI':ci}))
