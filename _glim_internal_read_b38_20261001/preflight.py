"""Declared source checks before any natural corpus read."""
import importlib.util
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
EXPECTED=(178,508,356,1190,1190,1190,1418,1190)
def check(core):
    s=importlib.util.spec_from_file_location('independent_source_preflight',HERE/'input_reference.py'); ir=importlib.util.module_from_spec(s); s.loader.exec_module(ir)
    books=core.old.codebooks(); strings=ir.ref.books(); words=['','가나다','가라다','가','가나','가나가다']
    data=dict(a=np.asarray([1,2,0,3,4,5]),b=np.asarray([3,3,3,4,5,0]),q=np.zeros(6,dtype=int),u=np.zeros(6,dtype=int)); rows=np.arange(6)
    fx=core.program.Features(words,books); older=core.oldprogram.Features(words,books); registry={}; Xtrue=defsTrue=None
    for (name,(variant,joint)),expected in zip(core.program.MODELS.items(),EXPECTED):
        X,desc=fx.get(data,rows,variant); ref,rdesc=ir.independent_features(data,rows,words,variant,strings)
        assert desc==rdesc and np.array_equal(X,ref)
        candidates=core.program.family(desc,variant,joint); rc=ir.registered(rdesc,variant,joint); assert candidates==rc and len(candidates)==expected
        oldX,oldD=older.get(data,rows,variant); oldC=core.oldprogram.family(oldD,variant,joint)
        assert desc[:len(oldD)]==oldD and np.array_equal(X[:,:len(oldD)],oldX) and candidates[:len(oldC)]==oldC
        if variant=='UNDIR':
            swapped,_=fx.get(data,rows,variant,True); assert np.array_equal(X,swapped)
        registry[name]=dict(features=len(desc),candidates=len(candidates),old_candidate_prefix=len(oldC))
        if name=='TRUE_JOINT': Xtrue,defsTrue=X[:2],desc
    for key,states in fx.states.items():
        width=68 if key=='JAMO' else 58; inverse={x:chr(0xac00+i) for i,x in enumerate(books[key])}
        assert [core.oldprogram.unpack(v,inverse,width) for v in states]==words
        for i,(n,w) in enumerate(states):
            if n<3: assert not fx.internal[key][i].any()
            else: assert np.array_equal(fx.internal[key][i],[(books[key][ord(words[i][-2])-0xac00]>>b)&1 for b in range(width)])
    bit=defsTrue.index(['A.INNER2',44]); assert Xtrue[0,bit]!=Xtrue[1,bit] and np.array_equal(Xtrue[0,:240],Xtrue[1,:240])
    source=np.repeat([0,1],1000); X=Xtrue[source]; t=np.concatenate((np.r_[np.ones(990),np.zeros(10)],np.r_[np.ones(10),np.zeros(990)])); b=np.full(2000,.5)
    R=dict(n=2000,info=[dict(rows=np.arange(2000),b=b,t=t,residual=t-b,variance=b*(1-b))]); root=core.root_choice(R,R); cs=core.program.family(defsTrue,'TRUE',True); selected,_=core.select(X,X,cs,R,R,root)
    assert root['query'] is None and selected is not None and any(defsTrue[f][0].endswith('.INNER2') for f in selected['features'])
    fitted=core.refit(selected,X,R,root); assert selected['score_bits']>0 and max(abs(v) for v in fitted['theta'])<=1
    nt=(np.arange(2000)%2).astype(float); NR=dict(n=2000,info=[dict(rows=np.arange(2000),b=b,t=nt,residual=nt-b,variance=b*(1-b))]); nr=core.root_choice(NR,NR); ns,_=core.select(X,X,cs,NR,NR,nr); assert ns is None and nr['query'] is None
    return dict(status='PASS',registry=registry,independent_string_views=True,old_feature_and_candidate_prefix_exact=True,missing_n0_n1_n2_zero=True,full_state_roundtrip=True,long_internal_position=True,B37_internal_separation=True,actual_new_family_synthetic_source_selected=True,NULL_no_source=True,UNDIR_swap_exact=True)
