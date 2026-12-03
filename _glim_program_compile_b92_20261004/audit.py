"""Independent Unicode and scalar saved-law checks, no TRAIN fit or EVAL."""
import base_v2 as b
import compiler as c
import math,time
from threadpoolctl import threadpool_info

start=time.perf_counter();b.verify_repair();b.verify(second=True)
for e in b.load(b.H/'AUDIT_LOCK.json')['files']:assert b.sha(e['path'])==e['sha256'],e['path']
assert all(x['num_threads']==1 for x in threadpool_info()),threadpool_info()
jobs=b.jobs();native=c.Engine('NATIVE',jobs);jamo=c.Engine('JAMO',jobs)
codes=[]
for k in range(11172):
    ch=chr(0xac00+k);bits=b.p.tilt.enc.encode_syllable(ch);code=int(bits,2)
    assert len(bits)==58 and b.p.tilt.enc.decode_syllable(bits)==ch
    assert native.inverse[code]==ch and native.forward[ch]==code
    codes.append(code)
assert len(set(codes))==11172
fields=((37,21),(23,14),(0,23));masks=[sum(((1<<width)-1)<<shift for bit,(shift,width) in enumerate(fields) if m&(1<<bit)) for m in range(1,8)]
assert all((((1<<w)-1)<<s)&(((1<<ww)-1)<<ss)==0 for i,(s,w) in enumerate(fields) for ss,ww in fields[i+1:])
mix=0
for k,code in enumerate(codes):
    donor=(k+389)%11172;u=codes[donor]
    for m,mask in enumerate(masks,1):
        components=[donor//588 if m&1 else k//588,donor//28%21 if m&2 else k//28%21,donor%28 if m&4 else k%28]
        expected=chr(0xac00+588*components[0]+28*components[1]+components[2])
        actual=(code&~mask)|(u&mask)
        assert native.inverse[actual]==expected;mix+=1
records=b.records();indices=b.load(b.H/'TRACE.json')['indices'];original=b.load(b.H/'TRACE_OUTPUTS.json');queries=b.load(b.H/'TRACE_PARENT_Q.json')
checked=0;duplicates=0
for i,want in zip(indices,original):
    source=records[i]['sources']
    independent=[source[f] if f<len(source) else None for f in range(8)]
    independent.extend(b.old.reference_execute(source,p,swap) for p,swap in jobs)
    assert independent==want==native.execute(source)==jamo.execute(source)
    checked+=sum(w is not None for w in want)
    duplicates+=sum(w is not None for w in want)-len(set(w for w in want if w is not None))

# Grammar cases not selected naturally: both FIELD positions and SPLICE roles.
fixtures=[['다람쥐','강가','누나'],['가','나다','라마'],['가나다','가','마바사'],['가'*17,'나다','라마'],['가나','ab','라마'],['가나','나다','x']]
syntheticjobs=[]
for a,donor in ((0,1),(1,0)):
    for remove in range(3):
        for take in range(1,4):
            for swap in (False,True):syntheticjobs.append((['SPLICE',a,donor,remove,take],swap))
    for ap in ('FIRST','LAST'):
        for bp in ('FIRST','LAST'):
            for mask in range(1,8):
                for swap in (False,True):syntheticjobs.append((['FIELD',a,donor,ap,bp,mask],swap))
sn=c.Engine('NATIVE',syntheticjobs);sj=c.Engine('JAMO',syntheticjobs);fixturecount=0
for source in fixtures:
    expected=[source[f] if f<len(source) else None for f in range(8)]+[b.old.reference_execute(source,p,swap) for p,swap in syntheticjobs]
    assert sn.execute(source)==sj.execute(source)==expected
    for (prog,swap),out in zip(syntheticjobs,expected[8:]):
        if prog[0]=='SPLICE' and out is not None:
            donor=b.old.swap_donor(source,prog) if swap else prog[2]
            left=b.old.b.native(source[prog[1]]);right=b.old.b.native(source[donor]);remove,take=prog[3:]
            assembled=(left[:-remove] if remove else left)+right[-take:]
            assert b.p.tilt.literal(assembled)==out
        fixturecount+=1

# Independent scalar law using saved word masses and feature incidences.
with b.np.load(b.B91/'TRAIN_CACHE.npz') as f:
    row=f['row'];word=f['word'];mass=f['logmass'];entry=f['entry'];feature=f['feature'];base=f['base'];rest=f['rest']
with b.np.load(b.B91/'TRAIN_PREDICTIONS.npz') as f:pred=f['TRUE']
theta=b.load(b.B91/'MODEL.json')['TRUE'];coeff=dict(zip(theta['columns'],theta['theta']))
zerror=qerror=0.;outside=0
for i,outputs,query in zip(indices,original,queries):
    ids=b.np.flatnonzero(row==i);wanted={str(word[j]):float(mass[j]) for j in ids}
    byword={w:[] for w in wanted}
    for f,w in enumerate(outputs):
        if w is not None and f in coeff:byword[w].append(coeff[f])
    score={w:math.fsum(values) for w,values in byword.items()}
    # Positive direct sum is independent of QueryReader's logsumexp routine.
    z=math.log(math.fsum([float(rest[i]),*[math.exp(wanted[w]+score[w]) for w in wanted]]))
    actual=float(base[i])+score.get(records[i]['w'],0.)-z
    zerror=max(zerror,abs(z-query['logZ']));qerror=max(qerror,abs(actual-query['target_logprob']),abs(actual-float(pred[i])))
    outside+=int(records[i]['w'] not in wanted)
assert zerror<=1e-10 and qerror<=1e-10
full=b.load(b.H/'IDENTITY.json');assert full['incidences']==len(entry)==814882
assert all(v==len(entry) for v in full['active_checked_each_engine'].values())
results=b.load(b.H/'RESULTS.json');recomputed={}
for kind,trials in results['timings'].items():
    for t in trials:assert abs(t['cold_total_seconds']-(t['one_off_build_seconds']+t['cold_prepare_generation_seconds']+t['parent_Q_seconds']))<1e-12
    recomputed[kind]=sorted(t['cold_total_seconds'] for t in trials)[2]
    assert recomputed[kind]==results['summary'][kind]['cold_total_seconds']['median']
b.verify_repair();b.verify(second=True)
b.save('AUDIT.json',{'status':'PASS_EXACT_PROGRAM_COMPILER_IN_SCOPE','legal_alphabet':11172,'cyclic_donor_masks':mix,'trace_rows':len(indices),'independent_active_incidence_checks':checked,'duplicate_output_feature_incidences':duplicates,'synthetic_grammar_fixture_checks':fixturecount,'independent_saved_scalar_Q_rows':len(indices),'sample_target_outside_generated_support':outside,'max_logZ_error':zerror,'max_target_Q_error':qerror,'whole_TRAIN_cache_identity_inherited_from_main':full,'full_TRAIN_parent_not_recomputed':True,'all_pair_test_claim':False,'thread_info':threadpool_info(),'internal_seconds':time.perf_counter()-start,'scope':'Compiler exactness only; B91 EVAL remains unmeasured, no new quality/ownership/whole-LM cost.'})
print('AUDIT PASS',mix,'Q error',qerror,'seconds',time.perf_counter()-start,flush=True)
