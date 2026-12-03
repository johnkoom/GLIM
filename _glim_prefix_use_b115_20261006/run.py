import core as c
import json,time,gc

c.verify();started=time.perf_counter();codec=c.initialize();docs=c.chain.documents()
c.save('CODEC.json',codec);outer=c.folds(c.A);models=[];outer_rows=[];outer_prob=[];inner_arrays={}
for oi,test in enumerate(outer):
    train=sorted(c.A-set(test));inner=c.folds(train);training=[]
    for ii,itest in enumerate(inner):
        fit=sorted(set(train)-set(itest));assert not(set(fit)&(set(itest)|set(test)))
        base=c.fit_base(docs,fit,f'outer{oi}_inner{ii}')
        training.append(c.rows_for(docs,itest,base));del base;gc.collect()
    inner_rows=c.np.concatenate(training);gate=c.fit_gate(inner_rows);inner_arrays[f'outer{oi}']=inner_rows
    assert set(map(int,inner_rows[:,0]))==set(train)
    base=c.fit_base(docs,train,f'outer{oi}_base');rows=c.rows_for(docs,test,base);prob=c.mix(rows,gate)
    models.append({'outer_test_doc_ids':test,'outer_fit_doc_ids':train,'inner_folds':inner,'gate':gate})
    outer_rows.append(rows);outer_prob.append(prob);del base;gc.collect()
rows=c.np.concatenate(outer_rows);prob=c.np.concatenate(outer_prob)
c.np.savez_compressed(c.H/'INNER_ROWS.npz',**inner_arrays)
c.np.savez_compressed(c.H/'NESTED_PREDICTIONS.npz',rows=rows,probability=prob)
nested=c.score(rows,prob);final_gate=c.fit_gate(rows)
full=c.fit_base(docs,sorted(c.A),'final_base');tables,shared,support,projection=full
c.save('MODEL.json',{'outer_folds':models,'final_gate':final_gate,'scope':'Final gate OOF training is not independent gate evaluation.'})
c.save('BASE_PARENT.json',c.parent.parent_json(tables))
c.save('BASE_SHARED.json',[[k,sorted(v['glyph'].items())] for k,v in sorted(shared.items())])
c.save('BASE_SUPPORT.json',[[k,n] for k,n in sorted(support.items())])
freeze={n:c.sha(c.H/(n+'.json')) for n in ['MODEL','BASE_PARENT','BASE_SHARED','BASE_SUPPORT','CODEC']}
c.save('MODEL_FREEZE.json',freeze)
development_rows=c.rows_for(docs,sorted(c.B),full);development_prob=c.mix(development_rows,final_gate)
c.np.savez_compressed(c.H/'DEVELOPMENT_PREDICTIONS.npz',rows=development_rows,probability=development_prob)
development=c.score(development_rows,development_prob)
assert len(c.FIT_RECORDS)==13
c.save('FIT_RECORDS.json',c.FIT_RECORDS)
passed=nested['quality_gate'] and development['quality_gate']
c.save('RESULT.json',{'status':'LIMITED_SELECTION_GAIN' if passed else 'NO_GAIN_IN_PREFIX_SELECTION_SCOPE',
                      'selection_gate':passed,'nested':nested,'development':development,
                      'fit_models':13,'independent_final_test':False,'new_input_signal_proven':bool(passed),
                      'stage2_percent':83,'goal_percent':0,'seconds_internal':time.perf_counter()-started})
c.verify()
for name,value in freeze.items():assert c.sha(c.H/(name+'.json'))==value
print(json.dumps({'status':'PASS' if passed else 'NO_GAIN','nested_bpc':nested['bpc'],
                  'development_bpc':development['bpc'],'final_gate':final_gate}))
