import base_v2 as b
import compiler as c
import time,statistics,gc
from threadpoolctl import threadpool_info

b.verify_repair();b.verify(second=True)
assert all(e['num_threads']==1 for e in threadpool_info()),threadpool_info()
records=b.records();jobs=b.jobs();indices=b.load(b.H/'TRACE.json')['indices'];trace=[records[i] for i in indices]
expected=b.load(b.H/'TRACE_OUTPUTS.json');frozenquery=b.load(b.H/'TRACE_PARENT_Q.json')
engines={k:c.Engine(k,jobs) for k in ('NATIVE','JAMO')}
b.save('BUILD.json',{k:{'seconds':e.build_seconds,'memory':e.memory()} for k,e in engines.items()})
start=time.perf_counter();reader=b.QueryReader();parent,fold,context=b.parents();setup=time.perf_counter()-start
timings={k:[] for k in ('OLD','NATIVE','JAMO')};maxmass=maxq=0.
for repeat in range(5):
    order=list(timings);order=order[repeat%3:]+order[:repeat%3]
    for kind in order:
        gc.collect()
        if kind=='OLD':b.old.b.native.cache_clear()
        else:engines[kind].clear()
        start=time.perf_counter()
        if kind=='OLD':outputs=[b.original(r['sources'],jobs) for r in trace];prepared=None
        else:
            prepared=[engines[kind].prepare(r['sources']) for r in trace]
            outputs=[engines[kind].execute_prepared(p) for p in prepared]
        cold=time.perf_counter()-start
        assert outputs==expected,(kind,'output identity')
        start=time.perf_counter()
        queried=[reader.read(parent,context[(r['doc'],r['pos'])],1-fold[r['doc']],out,r) for r,out in zip(trace,outputs)]
        querytime=time.perf_counter()-start
        for actual,want in zip(queried,frozenquery):
            assert actual['R_word_logmass'].keys()==want['R_word_logmass'].keys()
            maxq=max(maxq,abs(actual['target_logprob']-want['target_logprob']))
            maxmass=max(maxmass,max((abs(actual['R_word_logmass'][w]-want['R_word_logmass'][w]) for w in want['R_word_logmass']),default=0.))
        start=time.perf_counter()
        warmoutputs=[b.original(r['sources'],jobs) for r in trace] if kind=='OLD' else [engines[kind].execute_prepared(p) for p in prepared]
        warm=time.perf_counter()-start;assert warmoutputs==expected
        build=0. if kind=='OLD' else engines[kind].build_seconds
        timings[kind].append({'repeat':repeat,'order':order,'cold_prepare_generation_seconds':cold,'warm_prepared_generation_seconds':warm,'parent_Q_seconds':querytime,'one_off_build_seconds':build,'cold_total_seconds':build+cold+querytime})
    b.save('TIMING_CHECKPOINT.json',{'finished_repeats':repeat+1,'timings':timings})

# All frozen feature incidences, including copies and repeated outputs, remain.
start=time.perf_counter()
with b.np.load(b.B91/'TRAIN_CACHE.npz') as saved:
    row=saved['row'];entry=saved['entry'];feature=saved['feature'];word=saved['word'];mass=saved['logmass'];K=int(saved['K']);rest=saved['rest']
matrix=b.np.full((len(records),K),-1,dtype=b.np.int32)
matrix[row[entry],feature]=entry
assert int((matrix>=0).sum())==len(entry)
active={k:0 for k in engines};rowmatches={k:0 for k in engines}
for kind,engine in engines.items():
    engine.clear()
    for i,r in enumerate(records):
        outputs=engine.execute(r['sources']);assert len(outputs)==K
        for f,out in enumerate(outputs):
            idx=int(matrix[i,f]);assert (out is None)==(idx<0),(kind,i,f,'activation')
            if out is not None:
                assert out==word[idx],(kind,i,f,'word');active[kind]+=1
        rowmatches[kind]+=1
# Independent frozen saved Q and R mass checks on same fixed trace.
with b.np.load(b.B91/'TRAIN_PREDICTIONS.npz') as saved:pred=saved['TRUE']
for i,result in zip(indices,frozenquery):
    maxq=max(maxq,abs(result['target_logprob']-float(pred[i])))
    ids=b.np.flatnonzero(row==i)
    want={str(word[j]):float(mass[j]) for j in ids}
    assert want.keys()==result['R_word_logmass'].keys()
    maxmass=max(maxmass,max((abs(want[w]-result['R_word_logmass'][w]) for w in want),default=0.))
    assert abs(float(rest[i])-result['rest'])<1e-10
assert maxq<=1e-10 and maxmass<=1e-10,(maxq,maxmass)
identity={'status':'PASS_ALL_FROZEN_TRAIN_FEATURES_AND_SAMPLED_PARENT_Q','rows':len(records),'features':K,'incidences':len(entry),'active_checked_each_engine':active,'rows_checked_each_engine':rowmatches,'Q_sampled_rows':len(indices),'Q_max_logprob_error':maxq,'R_word_mass_max_logprob_error':maxmass,'seconds':time.perf_counter()-start,'scope':'No full TRAIN parent recomputation, no EVAL, no refit.'}
b.save('IDENTITY.json',identity)
summary={k:{name:{'median':statistics.median([t[name] for t in rows]),'min':min(t[name] for t in rows),'max':max(t[name] for t in rows)} for name in ('cold_prepare_generation_seconds','warm_prepared_generation_seconds','parent_Q_seconds','cold_total_seconds')} for k,rows in timings.items()}
signal=all(summary['NATIVE'][key]['median']<summary['OLD'][key]['median'] for key in ('cold_prepare_generation_seconds','warm_prepared_generation_seconds','cold_total_seconds'))
# Include build in the standalone cold generation gate too.
signal=signal and summary['NATIVE']['cold_prepare_generation_seconds']['median']+engines['NATIVE'].build_seconds<summary['OLD']['cold_prepare_generation_seconds']['median']
status='LIMITED_COMPILER_COST_SIGNAL' if signal else 'PASS_EXACT_PROGRAM_COMPILER_IN_SCOPE'
account={k:e.memory() for k,e in engines.items()}
commonfiles={str(path):path.stat().st_size for path in (b.B91/'TRAIN_CACHE.npz',b.B77/'TRAIN_RECORDS.json',b.B89/'PARENTS.pkl',b.B91/'MODEL.json',b.B91/'PROGRAMS.json')}
b.save('RESULTS.json',{'status':status,'signal_gates_pass':signal,'timings':timings,'summary':summary,'build':{k:e.build_seconds for k,e in engines.items()},'common_setup_seconds':setup,'common_artifact_file_bytes':commonfiles,'engine_memory_after_all_TRAIN':account,'identity':identity,'library_threads':threadpool_info(),'stage2_percent':83,'goal_percent':0,'scope':'Same frozen TRAIN trace exact execution compiler, not natural transfer/full-LM cost/native ownership.'})
print(status,summary,'IDENTITY',identity,flush=True)
