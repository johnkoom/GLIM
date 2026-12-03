import core as c
import json,time

c.verify();start=time.perf_counter();rows=c.rows()
parts=[set(sorted(c.A)[::2]),set(sorted(c.A)[1::2])]
models=[];ledgers=[]
for k,fit_ids in enumerate(parts):
    fit=[r for r in rows if r['doc'] in fit_ids]
    ledger,chosen,counts=c.discover(fit)
    ledgers.append({'direction':k,'training_docs':sorted(fit_ids),'counts':counts,'ledger':ledger})
    models.append({'direction':k,'training_docs':sorted(fit_ids),'probe_docs':sorted(c.A-fit_ids),
                   'rules':[{key:val for key,val in rule.items() if key!='witnesses'} for rule in chosen],
                   'rule_training_stems':[sorted({w['stem'] for w in rule['witnesses']}) for rule in chosen],
                   'training_words':sorted({r['w'] for r in fit}),
                   'training_joint_atoms':sorted({(r['w'],r['d']) for r in fit}),
                   'selected_support_unique_events':len({(w['doc'],w['pos']) for rule in chosen for w in rule['witnesses']})})
c.save('RAW_LEDGERS.json',ledgers)
c.save('MODEL.json',{'parts':models,'representation':'canonical58 prefix variable + literal tail','context_calling_learner':False})
c.save('MODEL_FREEZE.json',{'MODEL':c.sha(c.H/'MODEL.json'),'RAW_LEDGERS':c.sha(c.H/'RAW_LEDGERS.json'),
                           'freeze_before_probe':True,'grammar_previously_exposed_on_A':True})
candidate_rows=[]
for m in models:
    fit_words=set(m['training_words']);fit_atoms=set(map(tuple,m['training_joint_atoms']))
    fit_stems=[set(s) for s in m['rule_training_stems']]
    probe=[r for r in rows if r['doc'] in m['probe_docs']]
    for r in probe:
        calls=[]
        # This API does not receive the target or its boundary.
        for ri,dist,pos,source,out,stem in c.candidates(m['rules'],r['history']):
            calls.append([ri,dist,pos,source,out,stem not in fit_stems[ri],source not in fit_words])
        assert len(calls)<=512
        candidate_rows.append({'direction':m['direction'],'doc':r['doc'],'pos':r['pos'],'calls':calls})
c.save('CANDIDATE_ROWS.json',candidate_rows)
c.save('CANDIDATE_FREEZE.json',{'CANDIDATE_ROWS':c.sha(c.H/'CANDIDATE_ROWS.json'),'saved_before_target_matching':True})
probes=[];summaries=[];by_key={(x['direction'],x['doc'],x['pos']):x for x in candidate_rows}
for m in models:
    fit_words=set(m['training_words']);fit_atoms=set(map(tuple,m['training_joint_atoms']))
    for r in (r for r in rows if r['doc'] in m['probe_docs']):
        calls=by_key[m['direction'],r['doc'],r['pos']]['calls']
        match=[i for i,call in enumerate(calls) if call[4]==r['w']]
        probes.append({'direction':m['direction'],'doc':r['doc'],'pos':r['pos'],'word':r['w'],'boundary':r['d'],
                       'copy_hit':r['w'] in {w for pos,w in r['history']},'calls':calls,
                       'distinct_outputs':len({call[4] for call in calls}),'matched_action_indices':match,
                       'new_target_word':r['w'] not in fit_words,'new_target_joint':(r['w'],r['d']) not in fit_atoms})
    selected=[r for r in probes if r['direction']==m['direction']]
    summaries.append(c.summary(selected,m))
c.save('PROBE_ROWS.json',probes)
totals=c.aggregate(summaries)
status='LIMITED_SIGNAL_CROSSDOC_WORD_OPPORTUNITY' if totals['program_no_copy_hit_rows'] else 'NO_NONCOPY_WORD_OPPORTUNITY_IN_SCOPE'
c.save('RESULT.json',{'status':status,'directions':summaries,'totals':totals,
                      'calling_pilot_readiness':totals['program_no_copy_hit_rows']>=20 and len(totals['program_no_copy_hit_doc_ids'])>=5
                        and totals['program_no_copy_hit_unseen_stem_rows']>=5 and len(totals['program_no_copy_hit_unseen_stem_doc_ids'])>=3,
                      'calling_readiness_minima':{'noncopy_rows':20,'noncopy_docs':5,'unseen_stem_rows':5,'unseen_stem_docs':3},
                      'noncopy_cases':[c.case(r) for r in probes if r['matched_action_indices'] and not r['copy_hit']],
                      'seconds_internal':time.perf_counter()-start,'context_calling_learner_implemented':False,
                      'natural_quality_scored':False,'boundary_probability_scored':False,'independent_final_test':False,
                      'stage2_percent':83,'goal_percent':0})
c.verify();f=c.load(c.H/'MODEL_FREEZE.json')
assert c.sha(c.H/'MODEL.json')==f['MODEL'] and c.sha(c.H/'RAW_LEDGERS.json')==f['RAW_LEDGERS']
assert c.sha(c.H/'CANDIDATE_ROWS.json')==c.load(c.H/'CANDIDATE_FREEZE.json')['CANDIDATE_ROWS']
print(json.dumps({'status':status,'totals':totals},ensure_ascii=False))
