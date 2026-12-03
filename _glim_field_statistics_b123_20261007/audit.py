"""Independent encoder predicates and Counter checks; no core import."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,json,hashlib,time,math
from pathlib import Path
from collections import Counter
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent;M=11172;N=4096
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
for row in load(H/'LOCK.json')['files']:assert sha(row['path'])==row['sha256'],row['path']
start=time.perf_counter();spec=importlib.util.spec_from_file_location('b123_encoder_reference',ROOT/'glim_encoder.py')
enc=importlib.util.module_from_spec(spec);spec.loader.exec_module(enc)
code=[int(enc.encode_syllable(chr(0xac00+i)),2) for i in range(M)]
assert code==load(ROOT/'_glim_witness_conditions_b119_20261007'/'CODEC.json')['native58']
qs=load(H/'QUERIES.json');frag=load(H/'FRAGMENTS.json');result=load(H/'RESULT.json');hashes=load(H/'COUNT_HASHES.json')
assert len(qs)==576 and [len(f) for f in frag]==[19,21,28]
assert [(q['mask'],q['value']) for q in qs[:116]]==[(1<<b,1<<b) for b in range(116)]
expected=[(1<<b,1<<b) for b in range(116)]
for root in (53,111):
    assert {(word>>(root%58))&1 for word in code}=={0,1}
    for bit in range(116):
        if bit!=root:
            for val in (0,1):expected.append(((1<<root)|(1<<bit),(1<<root)|(val<<bit)))
assert [(q['mask'],q['value']) for q in qs]==expected
with np.load(H/'FIXTURE.npz') as z:fixture={k:z[k] for k in z.files}
with np.load(H/'LEGAL_PROBABILITIES.npz') as z:dense_stored={k:z[k] for k in z.files}
rng=np.random.default_rng(12301);raw0=rng.integers(0,M,(N,2),dtype=np.uint16)
checked_counts=checked_csr=checked_files=0;probability_checks=0;max_mass_error=0.;max_shard_error=0
for density in (256,4096):
    case='D'+str(density);raw=fixture[case+'_source'];y=fixture[case+'_y']
    choices=rng.choice(M,density,replace=False).astype(np.uint16);expected_y=choices[rng.integers(0,density,N)]
    assert np.array_equal(raw,raw0) and np.array_equal(y,expected_y) and np.array_equal(choices,fixture[case+'_choices'])
    words=[code[int(a)]+(code[int(b)]<<58) for a,b in raw];total=Counter(map(int,y));root_take={root:[i for i,x in enumerate(words) if x>>root&1] for root in (53,111)}
    support=[];parts=set();dense_count={}
    for qi,q in enumerate(qs):
        # Separate literal-by-literal read; not packed mask predicate or CSR plans.
        literals=[(bit,(q['value']>>bit)&1) for bit in range(116) if q['mask']>>bit&1]
        branch=[all((x>>bit)&1==value for bit,value in literals) for x in words]
        pos=Counter(int(yy) for yy,b in zip(y,branch) if b);neg=total-pos
        counts=np.zeros((2,M),dtype='<u4')
        for k,tab in enumerate((neg,pos)):
            for yy,n in tab.items():counts[k,yy]=n
        digest=hashlib.sha256(counts.tobytes()).hexdigest()
        for kind in ('TRUE','JAMO'):
            for method in ('SCAN','PACKED','BITCACHE','FIELD_CSR'):assert hashes[case][kind][method][qi]==digest
        checked_counts+=2*M;support.append(sum(pos.values()));bp=np.array(branch,dtype=np.bool_);parts.add(min(bp.tobytes(),(~bp).tobytes()))
        if qi in (53,575):dense_count[qi]=counts
    geo=result['outputs'][case]['geometry']
    assert geo['positive_support']==support and geo['root_support']==[support[53],support[111]]
    assert geo['nonempty_queries']==sum(n>0 for n in support) and geo['nonconstant_queries']==sum(0<n<N for n in support)
    assert geo['distinct_partitions_up_to_complement']==len(parts) and geo['actual_observed_targets']==len(total)
    fields=[]
    for frame in (0,1):
        fields.extend([[int(v)//588 for v in raw[:,frame]],[int(v)//28%21 for v in raw[:,frame]],[int(v)%28 for v in raw[:,frame]]])
    raw_tabs=[]
    for group,take in enumerate((list(range(N)),root_take[53],root_take[111])):
        raw_tabs.append([])
        for f,ids in enumerate(fields):
            full=Counter((ids[i],int(y[i])) for i in take)
            left=Counter((ids[i],int(y[i])) for i in take if i<N//2);right=Counter((ids[i],int(y[i])) for i in take if i>=N//2)
            assert left+right==full;raw_tabs[-1].append(full)
    for shard in (0,1):
        with np.load(H/f'{case}_SHARD{shard}.npz') as z:sa={k:z[k] for k in z.files}
        take0=[i for i in range(N) if (i<N//2)==(shard==0)]
        assert dict((yy,int(n)) for yy,n in enumerate(sa['total']) if n)==dict(Counter(int(y[i]) for i in take0))
        for g,take in enumerate((list(range(N)),root_take[53],root_take[111])):
            for f,ids in enumerate(fields):
                expected_tab=Counter((ids[i],int(y[i])) for i in take if (i<N//2)==(shard==0))
                off=sa[f'{g}_{f}_offset'];target=sa[f'{g}_{f}_target'];cnt=sa[f'{g}_{f}_count'];got={}
                for fi in range(len(off)-1):
                    for i in range(int(off[fi]),int(off[fi+1])):got[(fi,int(target[i]))]=int(cnt[i])
                assert got==dict(expected_tab)
        assert result['compose_checks'][case]['source_unchanged'] and result['compose_checks'][case]['all_query_counts_equal']
    for kind in ('TRUE','JAMO'):
        for method in ('SCAN','PACKED','BITCACHE','FIELD_CSR'):
            baseline=None
            for rep in range(3):
                measurement=result['measurements'][case][kind][method][rep];p=H/measurement['file']
                assert p.stat().st_size==measurement['disk_bytes']
                with np.load(p) as z:arrays={k:z[k] for k in z.files}
                if baseline is not None:assert baseline.keys()==arrays.keys() and all(np.array_equal(baseline[k],arrays[k]) for k in baseline)
                else:baseline=arrays
                assert [list(map(int,arrays[f'frag_{i}'])) for i in range(3)]==frag
                assert dict((i,int(n)) for i,n in enumerate(arrays['total']) if n)==dict(total)
                if method=='FIELD_CSR':
                    assert arrays['plans'].shape==(576,4)
                    for g in range(3):
                        for f in range(6):
                            off=arrays[f'{g}_{f}_offset'];target=arrays[f'{g}_{f}_target'];count=arrays[f'{g}_{f}_count']
                            assert off.dtype==np.uint32 and target.dtype==np.uint16 and count.dtype==np.uint16
                            assert int(off[0])==0 and int(off[-1])==len(count)==len(target) and np.all(off[1:]>=off[:-1])
                            got={}
                            for fi in range(len(off)-1):
                                lo,hi=map(int,off[fi:fi+2]);yy=list(map(int,target[lo:hi]));nn=list(map(int,count[lo:hi]))
                                assert yy==sorted(set(yy)) and all(n>0 for n in nn)
                                got.update({(fi,v):n for v,n in zip(yy,nn)})
                            assert got==dict(raw_tabs[g][f]);checked_csr+=len(got)
                    # Read every stored plan through independently reconstructed Counter cells.
                    for qi,(g,f,mask,value) in enumerate(arrays['plans']):
                        selected=[fi for fi,v in enumerate(frag[int(f)%3]) if (v&int(mask))==int(value)]
                        pos=Counter()
                        for (fi,yy),n in raw_tabs[int(g)][int(f)].items():
                            if fi in selected:pos[yy]+=n
                        counts=np.zeros((2,M),dtype='<u4')
                        for yy,n in total.items():counts[0,yy]=n-pos[yy];counts[1,yy]=pos[yy]
                        assert hashlib.sha256(counts.tobytes()).hexdigest()==hashes[case][kind][method][qi]
                elif method in ('SCAN','PACKED'):
                    assert np.array_equal(arrays['words'],np.array([[code[int(a)],code[int(b)]] for a,b in raw],dtype=np.uint64))
                    assert np.array_equal(arrays['y'],y)
                    assert np.array_equal(arrays['queries'],np.array([[m&((1<<58)-1),m>>58,v&((1<<58)-1),v>>58] for m,v in expected],dtype=np.uint64))
                else:
                    assert np.array_equal(arrays['bits'],np.array([[bool(x>>b&1) for x in words] for b in range(116)]))
                    assert np.array_equal(arrays['y'],y)
                    for qi,q in enumerate(qs):
                        lits=[(b,(q['value']>>b)&1) for b in range(116) if q['mask']>>b&1]
                        assert list(map(tuple,arrays['literals'][qi,:len(lits)]))==lits
                        assert np.all(arrays['literals'][qi,len(lits):]==-1)
                checked_files+=1
    # Scalar positive conditional chain, full legal alphabet; uniform R has Han mass .9.
    for qi,counts in dense_count.items():
        for branch in (0,1):
            cnt=counts[branch].reshape(19,21,28);c_count=cnt.sum(axis=(1,2));cv_count=cnt.sum(axis=2);n=int(cnt.sum())
            probabilities=[]
            for yy in range(M):
                cc,vv,tt=yy//588,yy//28%21,yy%28
                pc=(int(c_count[cc])+64/19)/(n+64)
                pv=(int(cv_count[cc,vv])+64/21)/(int(c_count[cc])+64)
                pt=(int(cnt[cc,vv,tt])+64/28)/(int(cv_count[cc,vv])+64)
                probabilities.append((.9/M+.9*pc*pv*pt)/2)
            assert all(v>0 for v in probabilities);err=abs(math.fsum(probabilities)-.9);max_mass_error=max(max_mass_error,err)
            assert np.max(np.abs(np.array(probabilities)-dense_stored[case+'_'+str(qi)][branch]))<1e-12
            assert err<1e-10;probability_checks+=M
# Recompute the registered gates from fixed technical measurement records.
gates={};native_unique=[]
for case in ('D256','D4096'):
    gates[case]={}
    for kind in ('TRUE','JAMO'):
        for method in ('SCAN','PACKED','BITCACHE','FIELD_CSR'):
            rows=result['measurements'][case][kind][method];s=result['summary'][case][kind][method]
            for row in rows:
                value=sum(row[k] for k in ('common_codec_seconds','encoding_seconds','prepare_seconds','query_bank_seconds','serialize_seconds','reload_seconds'))
                assert abs(value-row['total_seconds'])<1e-12
            for name in s:
                if name!='total_range_seconds':assert float(np.median([row[name] for row in rows]))==s[name]
        f=result['summary'][case][kind]['FIELD_CSR'];refs=[result['summary'][case][kind][m] for m in ('SCAN','PACKED','BITCACHE')]
        gates[case][kind]=all((f['total_seconds']<=.8*r['total_seconds'] and f['resident_object_bytes']<=1.1*r['resident_object_bytes']) or
            (f['resident_object_bytes']<=.8*r['resident_object_bytes'] and f['total_seconds']<=1.1*r['total_seconds']) for r in refs)
    f=result['summary'][case]['TRUE']['FIELD_CSR'];refs=[result['summary'][case]['JAMO'][m] for m in ('SCAN','PACKED','BITCACHE','FIELD_CSR')]
    native_unique.append(all((f['total_seconds']<=.8*r['total_seconds'] and f['resident_object_bytes']<=1.1*r['resident_object_bytes']) or
        (f['resident_object_bytes']<=.8*r['resident_object_bytes'] and f['total_seconds']<=1.1*r['total_seconds']) for r in refs))
passed=all(gates[c]['TRUE'] for c in gates)
assert result['within_representation_gates']==gates and result['native_field_gate']==passed and result['native_over_matched_JAMO_gate']==all(native_unique)
assert result['status']==('LIMITED_SYNTHETIC_EXACT_COST_SIGNAL' if passed else 'NO_GAIN_IN_SYNTHETIC_COST_SCOPE')
for row in load(H/'LOCK.json')['files']:assert sha(row['path'])==row['sha256'],row['path']
out={'status':'PASS_FIXED_SYNTHETIC_COUNTS','full_legal_codes_checked':M,'joint_count_values_checked':checked_counts,
    'csr_cells_checked_including_fixed_repetitions':checked_csr,'saved_state_files_checked':checked_files,
    'conditional_chain_positive_values_checked':probability_checks,'max_Han_mass_error':max_mass_error,
    'two_shard_addition_checked':True,'learner_core_imported':False,'natural_quality_checked':False,
    'seconds_internal':time.perf_counter()-start}
(H/'AUDIT.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps(out))
