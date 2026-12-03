"""Independent string endpoint/internal-frame and analytic full-joint audit."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import importlib.util,json,hashlib,math
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
s=importlib.util.spec_from_file_location('b29_strings',ROOT/'_glim_ordered_endpoints_b29_20261001/audit.py'); prior=importlib.util.module_from_spec(s); s.loader.exec_module(prior); ref=prior.ref
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    lock=json.loads((HERE/'LOCK.json').read_text(encoding='utf8')); assert all(sha(Path(v['path']))==v['sha256'] for v in lock['files'])
    result=json.loads((HERE/'RESULT.json').read_text(encoding='utf8')); assert result['status']=='PASS_SOURCE_READER_LIMIT'
    for name,h in result['hashes'].items(): assert sha(HERE/name)==h
    words=['','가나다','가라다','가']; assert result['words']==words; cb=ref.books(); stored=json.loads((HERE/'CODEBOOKS.json').read_text(encoding='utf8'))
    assert stored=={n:[int(s,2) for s in values] for n,values in cb.items()}
    states=json.loads((HERE/'STATES.json').read_text(encoding='utf8'))
    for n,values in cb.items():
        strings=[''.join(values[ord(c)-0xac00] for c in w) for w in words[1:3]]; assert strings[0]!=strings[1]
        for state,string in zip(states[n],strings): assert state['length']==3 and state['width']==len(values[0]) and int(state['packed_hex'],16)==int(string,2)
    data={'a':np.asarray([1,2]),'b':np.asarray([3,3]),'u':np.asarray([0,0]),'q':np.asarray([0,0])}; features=np.load(HERE/'FEATURES.npz',allow_pickle=False); model=json.loads((HERE/'MODEL.json').read_text(encoding='utf8')); total=0
    for name,(variant,joint) in prior.CONFIG.items():
        X,defs=prior.independent_features(data,np.arange(2),words,variant,cb); assert np.array_equal(X,features[name]) and np.array_equal(X[0],X[1]) and defs==model['definitions'][name]
        candidates=prior.registered(defs,variant,joint)
        for fs in candidates:
            code=X[:,fs[0]] if len(fs)==1 else X[:,fs[0]]+2*X[:,fs[1]]; assert code[0]==code[1]; total+=1
        assert len(candidates)==result['equivalence'][name]['candidate_count'] and X.shape[1]==result['equivalence'][name]['feature_count']
    assert total==result['all_old_candidate_codes_checked']
    middle=[cb['TRUE'][ord(w[1])-0xac00] for w in words[1:3]]; diff=[b for b in range(58) if middle[0][-1-b]!=middle[1][-1-b]]; bit=diff[0]; flags=[int(s[-1-bit]) for s in middle]
    assert bit==result['lowest_differing_canonical_bit'] and flags==result['middle_flags'] and [hex(int(s,2)) for s in middle]==result['middle_frame_hex']
    assert model['original'] is None and model['root']['query'] is None and model['middle']['features']==[features['TRUE_JOINT'].shape[1]]
    assert result['old_candidate_count']==680 and result['new_candidate_count']==681
    codec=np.load(ROOT/'_glim_legal_fork_b34_20261001/CODEC.npz',allow_pickle=False); nodes=codec['nodes']; order=codec['order']; reads=np.load(HERE/'READS.npz',allow_pickle=False); parent=reads['parent']; outside=float(reads['outside']); ni=2638; lo,hi,mid=map(int,nodes[ni,:3]); left=order[lo:mid]; right=order[mid:hi]
    sga=int(cb['TRUE'][0][-1-int(nodes[ni,6])]); sgeo=int(cb['TRUE'][112][-1-int(nodes[ni,6])]); assert sga!=sgeo
    branch1=float(parent[right].sum()/parent[order[lo:hi]].sum()); assert abs(branch1-.5)<1e-14
    fitG=np.zeros(4); fitH=np.zeros(4); fitN=np.zeros(4,dtype=np.int64)
    for source in (0,1):
        group=flags[source]; n=1000; rightobs=(990 if source==0 else 10)*sga+(10 if source==0 else 990)*sgeo
        fitN[group]+=n; fitG[group]+=rightobs-n*branch1; fitH[group]+=n*branch1*(1-branch1)
    coefficients=np.clip(fitG/(fitH+1),-1,1); saved=model['middle']; assert np.array_equal(fitN,saved['moment_N']) and np.allclose(fitG,saved['moment_G'],atol=1e-10,rtol=0) and np.allclose(fitH,saved['moment_H'],atol=1e-10,rtol=0) and np.allclose(coefficients,saved['theta'],atol=1e-12,rtol=0)
    expectedcost=max(math.log2(681*6)+2*math.log2(3)+math.log2(2000)+1,math.log2(681*6)+math.log2(2000)+1); assert abs(expectedcost-result['selected_cost_bits'])<1e-12
    losses=[]; gain=0.
    for source in (0,1):
        theta=float(coefficients[flags[source]]); q=parent.copy(); m0=float(parent[left].sum()); m1=float(parent[right].sum()); incoming=m0+m1; norm=m0+m1*math.exp(theta); q[left]*=incoming/norm; q[right]*=incoming*math.exp(theta)/norm
        assert np.all(q>0) and abs(q.sum()+outside-1)<1e-12 and np.max(np.abs(q/reads['source'+str(source)]-1))<1e-10
        ga,geo=(495,5) if source==0 else(5,495); losses.append((-ga*math.log2(q[0])-geo*math.log2(q[112]))/500)
        gain+=ga*math.log2(q[0]/parent[0])+geo*math.log2(q[112]/parent[112])
    baseline=-math.log2(.49); corrected=sum(losses)/2
    assert abs(baseline-result['baseline_SELECT_bits_per_glyph'])<1e-12 and abs(corrected-result['middle_SELECT_bits_per_glyph'])<1e-12 and abs(gain-result['exact_SELECT_gain_bits'])<1e-8 and abs((baseline-corrected)-result['gain_bits_per_glyph'])<1e-12 and baseline-corrected>=.25
    assert np.array_equal(reads['zero'],parent) or np.max(np.abs(reads['zero']/parent-1))<1e-12
    # Exactly balanced observed branch in each source has G=500-1000*.5=0.
    assert result['NULL_no_source'] and result['parent_recovery']; assert np.allclose(np.asarray([500-1000*branch1]*2),0,atol=1e-10,rtol=0)
    report=dict(status='PASS',all_old_candidates_identical=total,full_state_vs_source_information_loss=True,direct_internal_string_bit_verified=True,analytic_moments_cost_and_SELECT_gain=True,independent_leaf_rescaling_full_joint=True,NULL_and_parent_recovery=True,result_sha256=sha(HERE/'RESULT.json'))
    (HERE/'AUDIT.json').write_text(json.dumps(report,indent=2),encoding='utf8'); print(json.dumps(report))
if __name__=='__main__': main()
