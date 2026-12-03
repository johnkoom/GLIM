import base_v2 as b
import cProfile,pstats,time

b.verify_repair();records=b.records();program_jobs=b.jobs()
index=b.load(b.H/'TRACE.json')['indices']
assert index==np.linspace(0,len(records)-1,256,dtype=int).tolist()
def summarize(stats,elapsed):
    rows=[{'file':f,'line':line,'function':n,'primitive_calls':v[0],'total_calls':v[1],'self_seconds':v[2],'cumulative_seconds':v[3]} for (f,line,n),v in stats.stats.items()]
    return {'wall_instrumented_seconds':elapsed,'functions':sorted(rows,key=lambda e:-e['cumulative_seconds'])}
gen=pstats.Stats(str(b.H/'PROFILE_GENERATION.prof'))
generation=summarize(gen,gen.total_tt)
b.old.b.native.cache_clear();outputs=[b.original(records[i]['sources'],program_jobs) for i in index]
start=time.perf_counter();reader=b.QueryReader();parent,fold,ctx=b.parents();setup=time.perf_counter()-start
profile=cProfile.Profile();start=time.perf_counter();profile.enable()
queried=[reader.read(parent,ctx[(records[i]['doc'],records[i]['pos'])],1-fold[records[i]['doc']],out,records[i]) for i,out in zip(index,outputs)]
profile.disable();elapsed=time.perf_counter()-start;profile.dump_stats(str(b.H/'PROFILE_PARENT_Q_V2.prof'))
query=summarize(pstats.Stats(profile),elapsed)
b.save('TRACE_OUTPUTS.json',outputs);b.save('TRACE_PARENT_Q.json',queried)
b.save('PROFILE.json',{'scope':'fixed TRAIN trace; cumulative times overlap; original generation profiler survived first attempt','generation':generation,'generation_time_label':'cProfile total_tt, not measured wall benchmark','parent_and_frozen_Q':query,'common_reader_parent_context_setup_seconds':setup,'trace_word_entries':sum(len(set(w for w in out if w is not None)) for out in outputs),'parent_scalar_queries':parent.scalar_queries,'parent_terminal_queries':parent.terminal_queries,'repair':'Only frozen setup moved from per-record to constructor, matching original B91 cache.'})
print('PROFILE generation',generation['wall_instrumented_seconds'],'parentQ',elapsed,'setup',setup,flush=True)
print('GEN TOP',[(e['function'],e['cumulative_seconds']) for e in generation['functions'][:12]],flush=True)
print('QUERY TOP',[(e['function'],e['cumulative_seconds']) for e in query['functions'][:10]],flush=True)
