import base as b
import cProfile,pstats,time
import numpy as np

b.verify();records=b.records();program_jobs=b.jobs();index=np.linspace(0,len(records)-1,256,dtype=int).tolist();b.save('TRACE.json',{'indices':index,'choice':'fixed uniform index, no target/hit selection','records':len(records),'jobs':len(program_jobs)})
def profiled(function,name):
    profile=cProfile.Profile();start=time.perf_counter();profile.enable();result=function();profile.disable();elapsed=time.perf_counter()-start;profile.dump_stats(str(b.H/(name+'.prof')));stats=pstats.Stats(profile)
    rows=[{'file':f,'line':line,'function':n,'primitive_calls':v[0],'total_calls':v[1],'self_seconds':v[2],'cumulative_seconds':v[3]} for (f,line,n),v in stats.stats.items()]
    return result,{'wall_instrumented_seconds':elapsed,'functions':sorted(rows,key=lambda e:-e['cumulative_seconds'])}
b.old.b.native.cache_clear()
outputs,generation=profiled(lambda:[b.original(records[i]['sources'],program_jobs) for i in index],'PROFILE_GENERATION')
parent,fold,ctx=b.parents()
queried,query=profiled(lambda:[b.cost_parent(parent,ctx[(records[i]['doc'],records[i]['pos'])],1-fold[records[i]['doc']],out,records[i]) for i,out in zip(index,outputs)],'PROFILE_PARENT_Q')
b.save('PROFILE.json',{'scope':'instrumented fixed TRAIN trace only; cumulative groups overlap','generation':generation,'parent_and_frozen_Q':query,'trace_word_entries':sum(len(set(w for w in out if w is not None)) for out in outputs),'parent_scalar_queries':parent.scalar_queries,'parent_terminal_queries':parent.terminal_queries})
b.save('TRACE_OUTPUTS.json',outputs);b.save('TRACE_PARENT_Q.json',queried)
print('PROFILE',generation['wall_instrumented_seconds'],query['wall_instrumented_seconds'],'TOP GENERATION',[(e['function'],e['cumulative_seconds']) for e in generation['functions'][:8]],flush=True)
