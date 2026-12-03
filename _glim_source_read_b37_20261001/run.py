"""Actual old source-feature equivalence and direct packed internal-bit learning."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import importlib.util,hashlib,json,math
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
s=importlib.util.spec_from_file_location('b36_fork',ROOT/'_glim_conditional_fork_b36_20261001/core.py'); core=importlib.util.module_from_spec(s); s.loader.exec_module(core)
WORDS=['','가나다','가라다','가']; GA=0; GEO=112
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def fixture(codec,pair,counts):
    labels=[]; source=[]
    for i,(ga,geo) in enumerate(counts): labels.extend([GA]*ga+[GEO]*geo); source.extend([i]*(ga+geo))
    ni=2638; node=codec.nodes[ni]; mass=codec.masses(pair); b=float(mass[node[4]]/mass[ni]); assert abs(b-.5)<1e-14
    t=np.asarray([dict(codec.path(g))[ni] for g in labels],dtype=float); b=np.full(len(t),b)
    R=dict(n=len(t),info=[dict(rows=np.arange(len(t)),b=b,t=t,residual=t-b,variance=b*(1-b))])
    return np.asarray(source),np.asarray(labels),R
def main():
    lock=json.loads((HERE/'LOCK.json').read_text(encoding='utf8')); assert all(sha(Path(v['path']))==v['sha256'] for v in lock['files'])
    books=core.old.codebooks(); (HERE/'CODEBOOKS.json').write_text(json.dumps(books),encoding='utf8'); features=core.program.Features(WORDS,books)
    data={'a':np.asarray([1,2]),'b':np.asarray([3,3]),'u':np.asarray([0,0]),'q':np.asarray([0,0])}; rows=np.arange(2)
    states={}; equivalence={}; arrays={}; defs_all={}; trueX=trueC=None
    for variant,book in books.items():
        width=68 if variant=='JAMO' else 58
        pair=[core.program.pack(w,book,width) for w in WORDS[1:3]]; assert pair[0]!=pair[1]
        inverse={v:chr(0xac00+i) for i,v in enumerate(book)}; assert [core.program.unpack(v,inverse,width) for v in pair]==WORDS[1:3]
        states[variant]=[{'length':n,'packed_hex':hex(v),'width':width} for n,v in pair]
    for name,(variant,joint) in core.program.MODELS.items():
        X,defs=features.get(data,rows,variant); candidates=core.program.family(defs,variant,joint)
        assert np.array_equal(X[0],X[1]); allcodes=[]
        for fs in candidates:
            c=core.encoded(X,fs); assert c[0]==c[1]; allcodes.append(c.tolist())
        arrays[name]=X; defs_all[name]=defs; equivalence[name]=dict(feature_count=X.shape[1],candidate_count=len(candidates),same_all_features=True,same_all_candidate_codes=True)
        if name=='TRUE_JOINT': trueX,trueC=X,candidates
    (HERE/'STATES.json').write_text(json.dumps(states,indent=2),encoding='utf8'); np.savez(HERE/'FEATURES.npz',**arrays)
    canonical=books['TRUE']; packed=[core.program.pack(w,canonical)[1] for w in WORDS[1:3]]; middle=[(w>>58)&((1<<58)-1) for w in packed]
    assert middle==[canonical[ord(w[1])-0xac00] for w in WORDS[1:3]]
    differing=[b for b in range(58) if ((middle[0]>>b)&1)!=((middle[1]>>b)&1)]; bit=differing[0]; flags=np.asarray([(m>>bit)&1 for m in middle],dtype=np.uint8); assert flags[0]!=flags[1]
    codec=core.codec_load(); assert codec.fork_between(GA,GEO)==2638
    pair=np.full(11172,.02/(core.bridge.fork.LEGAL-2)); pair[[GA,GEO]]=.49; outside=(core.bridge.fork.LEGAL-11172)*.02/(core.bridge.fork.LEGAL-2); assert abs(pair.sum()+outside-1)<1e-12
    sf,yf,R=fixture(codec,pair,[(990,10),(10,990)]); sv,yv,V=fixture(codec,pair,[(495,5),(5,495)])
    root=core.root_choice(R,V); assert root['query'] is None
    original,_=core.select(trueX[sf],trueX[sv],trueC,R,V,root); assert original is None
    updated=np.column_stack((trueX,flags)); candidates=trueC+[(trueX.shape[1],)]
    selected,scan=core.select(updated[sf],updated[sv],candidates,R,V,root); assert selected['features']==[trueX.shape[1]]
    fitted=core.refit(selected,updated[sf],R,root); theta=fitted['theta']; reads=[]
    for i in range(2):
        q,_,_=codec.read(pair,{2638:theta[int(flags[i])]}); assert np.all(q>0) and abs(q.sum()+outside-1)<1e-12; reads.append(q)
    baseline=float((-np.log2(pair[yv])).mean()); corrected=float(np.mean([-math.log2(reads[i][g]) for i,g in zip(sv,yv)])); gain=baseline-corrected
    assert gain>=.25 and reads[0][GA]>reads[0][GEO] and reads[1][GEO]>reads[1][GA]
    sn,yn,NR=fixture(codec,pair,[(500,500),(500,500)]); nr=core.root_choice(NR,NR); ns,_=core.select(updated[sn],updated[sn],candidates,NR,NR,nr); assert ns is None and nr['query'] is None
    _,G,H=core.moments(NR,core.encoded(updated[sn],(trueX.shape[1],))); assert np.max(np.abs(core.learned(G,H)))<1e-12
    q0,_,_=codec.read(pair,{2638:0}); assert np.max(np.abs(q0/pair-1))<1e-12
    np.savez(HERE/'READS.npz',parent=pair,outside=np.asarray(outside),source0=reads[0],source1=reads[1],zero=q0)
    model=dict(root=root,original=None,middle=fitted,scan=scan,definitions=defs_all)
    (HERE/'MODEL.json').write_text(json.dumps(model,indent=2),encoding='utf8')
    result=dict(status='PASS_SOURCE_READER_LIMIT',words=WORDS,equivalence=equivalence,all_old_candidate_codes_checked=sum(v['candidate_count'] for v in equivalence.values()),
        full_ordered_states_distinct_all_books=True,middle_frame_hex=[hex(v) for v in middle],lowest_differing_canonical_bit=bit,middle_flags=flags.tolist(),old_candidate_count=len(trueC),new_candidate_count=len(candidates),
        output_fork=2638,baseline_SELECT_bits_per_glyph=baseline,middle_SELECT_bits_per_glyph=corrected,gain_bits_per_glyph=gain,theta=theta,selected_cost_bits=selected['penalty_bits'],exact_SELECT_gain_bits=selected['select_gain_bits'],NULL_no_source=True,parent_recovery=True,
        source_probabilities=[[float(q[GA]),float(q[GEO])] for q in reads],logical_feature_array_bytes=sum(v.nbytes for v in arrays.values()),raw_canonical_word_bits=174,
        hashes={n:sha(HERE/n) for n in ('CODEBOOKS.json','STATES.json','FEATURES.npz','READS.npz','MODEL.json')},claim='Fixed artificial relation; endpoint-source expressivity only. No natural failure cause, natural performance, GLIM ownership or efficiency claim.')
    (HERE/'RESULT.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8'); print(json.dumps({k:v for k,v in result.items() if k not in ('equivalence','hashes','middle_frame_hex')},ensure_ascii=False))
if __name__=='__main__': main()
