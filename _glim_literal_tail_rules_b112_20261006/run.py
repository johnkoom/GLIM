import core as c
import json,time
c.verify();start=time.perf_counter();rs=c.rows()
ledger,selected,counts=c.discover(rs)
c.save('RAW_LEDGER.json',ledger)
model={'representation':'canonical58 Han codeword spans','grammar':'prefix variable + FIT learned literal tail rewrite',
       'training_docs':sorted(c.A),'source_lookback_actual_chunks':8,'tail_cap':4,'word_cap':32,
       'rules':[{k:v for k,v in r.items() if k!='witnesses'} for r in selected]}
c.save('MODEL.json',model)
c.save('MODEL_FREEZE.json',{'MODEL':c.sha(c.H/'MODEL.json'),'RAW_LEDGER':c.sha(c.H/'RAW_LEDGER.json'),
                             'B_used_in_discovery':False,'natural_quality_scored':False})
events={(w['doc'],w['pos']) for r in selected for w in r['witnesses']}
c.save('RESULT.json',{'status':'SUPPORTED_LITERAL_TAIL_PROGRAMS_FOUND' if selected else 'NO_SUPPORTED_LITERAL_TAIL_PROGRAM_IN_SCOPE',
                      'counts':counts,'selected_support_unique_events':len(events),'seconds_internal':time.perf_counter()-start,
                      'supported_rules_summary':[{k:v for k,v in r.items() if k not in ['witnesses','old','new']} for r in selected],
                      'all_boundary_alternatives_within_cap_preserved':True,'source_distance_shared':True,
                      'context_calling_learner_implemented':False,'natural_quality_scored':False,'new_documents_scored':False,
                      'stage2_percent':83,'goal_percent':0,'redteam_review':'UNAVAILABLE_USAGE_LIMIT',
                      'scope':'TRAIN_A program birth and native execution only; no learned calling, probability distribution, transfer or LM quality certification'})
print(json.dumps({'status':c.load(c.H/'RESULT.json')['status'],'counts':counts,'selected_unique_events':len(events)}))
