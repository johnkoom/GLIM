"""Preserve B32 orchestration/gates, replace only the documented Read/Credit."""
from pathlib import Path
P=Path(__file__).resolve().parent; ROOT=P.parent
text=(ROOT/'_glim_moment_credit_b32_20261001/run.py').read_text(encoding='utf8')
def change(a,b):
    global text
    assert text.count(a)==1,(a[:80],text.count(a)); text=text.replace(a,b)
start=text.index('def prerequisites():'); end=text.index('\ndef main():',start)
text=text[:start]+'''def prerequisites():
    ix=np.arange(11000); z=(ix>=5000).astype(np.uint8); z[10000:]=ix[10000:]%2
    X=np.column_stack((ix%2,z)).astype(np.uint8); rows=np.arange(10000)
    b=np.full(10000,.5); t=(rows%100<np.where(z[:10000]==0,55,45)).astype(float)
    R=dict(n=11000,info=[dict(rows=rows,b=b,t=t,residual=t-b,variance=b*(1-b))])
    root=core.root_choice(R,R); selected,scan=core.select(X,X,[(0,),(1,)],R,R,root)
    assert root['query'] is None and selected['features']==[1] and selected['score_bits']>0
    model=core.refit(selected,X,R,root); assert abs(model['theta'][0]-250/1251)<1e-12 and abs(model['theta'][1]+250/1251)<1e-12
    ratio=core.log_ratio(model,X,R); assert np.array_equal(ratio[10000:],np.zeros(1000))
    gain=float(ratio[:10000].mean()/math.log(2)); assert gain>0
    NX=np.column_stack(((ix//2)%2,(ix//4)%2)).astype(np.uint8); nt=(rows%2).astype(float)
    NR=dict(n=11000,info=[dict(rows=rows,b=b,t=nt,residual=nt-b,variance=b*(1-b))])
    nr=core.root_choice(NR,NR); ns,_=core.select(NX,NX,[(0,),(1,)],NR,NR,nr); assert ns is None and nr['query'] is None
    code=core.encoded(X,[1]); full=core.moments(R,code)
    chunks=[]
    for lo,hi in ((0,2750),(2750,5500),(5500,8250),(8250,11000)):
        keep=(rows>=lo)&(rows<hi); r=dict(n=hi-lo,info=[dict(rows=rows[keep]-lo,b=b[keep],t=t[keep],residual=(t-b)[keep],variance=(b*(1-b))[keep])]); chunks.append(core.moments(r,code[lo:hi]))
    assert all(np.allclose(a,sum(s[k] for s in chunks),atol=1e-8,rtol=0) for k,a in enumerate(full))
    codec=core.codec_load(); parent=np.full(11172,.02/11170); parent[0]=parent[112]=.49; witness=codec.fork_between(0,112); assert witness==2638
    for theta in (-1.,0.,model['theta'][0],1.):
        q,_,_=codec.read(parent,{witness:theta}); assert np.all(q>0) and abs(q.sum()-1)<1e-12
        if theta==0: assert np.max(np.abs(q/parent-1))<1e-10
    return dict(status='PASS',weak_theta=model['theta'][:2],weak_gain_bits=gain,selected_feature=1,NULL_no_source=True,nonprefix_ratio_zero=True,Compose4=True,legal_joint_positive_normalized=True)

''' +text[end:]
change('proof=prerequisites()','proof=prerequisites(); codec=core.codec_load()')
change("data,words,meta=old.dataset(); books=old.codebooks(); book=books['TRUE']; bits=core.output_queries(book)","data,words,meta=old.dataset(); books=old.codebooks()")
start=text.index('    it=old.base_model(data,train)'); end=text.index('    bpc=old.base_predictions',start)
text=text[:start]+'''    pool,pool_support=core.pool_for(data,ta,codec)
    if not pool:
        (HERE/'RESULT.json').write_text(json.dumps(dict(status='INPUT_SUPPORT_INSUFFICIENT',pool_support=pool_support,prerequisites=proof)),encoding='utf8'); return
    it=old.base_model(data,train); tables=old.base_model(data,g)
    def save_tables(ts,name):
        arrays={}
        for k,t in ts.items(): t.save(arrays,k)
        np.savez(HERE/name,**arrays)
    save_tables(it,'TABLES_INNER.npz'); save_tables(tables,'TABLES_GROW.npz')
    ip=core.PrefixParent(it,codec); gp=core.PrefixParent(tables,codec)
    costs=dict(inner_index_bytes={n:x.logical_bytes() for n,x in ip.index.items()},grow_index_bytes={n:x.logical_bytes() for n,x in gp.index.items()},
        parent_inner_arrays=sum(getattr(t,k).nbytes for t in it.values() for k in ('address','total','key','count')),parent_grow_arrays=sum(getattr(t,k).nbytes for t in tables.values() for k in ('address','total','key','count')),
        codec_archive_bytes=(ROOT/'_glim_legal_fork_b34_20261001/CODEC.npz').stat().st_size)
    rt=core.relations(data,ta,ip,pool); rv=core.relations(data,va,ip,pool); del ip,it
    rg=core.relations(data,ga,gp,pool); rc=core.relations(data,ca,gp,pool); rd=core.relations(data,da,gp,pool)
    costs['relation_arrays_bytes']=sum(sum(v.nbytes for s in R['info'] for v in s.values()) for R in (rt,rv,rg,rc,rd))
    del gp
''' +text[end:]
change('root=core.root_choice(bt,tt,bv,tv)','root=core.root_choice(rt,rv)')
change('root_model=core.refit(None,None,bg,tg,root)','root_model=core.refit(None,None,rg,root)')
change('core.log_ratio(model,Xc,bc,tc); dr=core.log_ratio(model,Xd,bd,td)','core.log_ratio(model,Xc,rc); dr=core.log_ratio(model,Xd,rd)')
change('core.select(Xf,Xv,candidates,bt,tt,bv,tv,root)','core.select(Xf,Xv,candidates,rt,rv,root)')
change('core.refit(selected,Xg,bg,tg,root)','core.refit(selected,Xg,rg,root)')
start=text.index('            # Output relation reference changes'); end=text.index('    for p in predictions.values()',start)
text=text[:start]+'''            sr=core.log_ratio(model,Xs,rd)
            swapped=bpd['RECENT'].copy(); swapped[pd]*=(1-gamma[data['q'][da]])+gamma[data['q'][da]]*np.exp(sr)
            if name=='TRUE_JOINT': predictions['SWAP']=swapped
            else:
                Xoriginal,_=features.get(data,da,variant)
                assert np.array_equal(Xs,Xoriginal) and np.array_equal(swapped,full)
            del Xs
''' +text[end:]
text=text.replace('output_bits=bits','output_pool=pool,pool_support=pool_support')
change("original_baselines_reproduced=True,selected=", "original_baselines_reproduced=True,costs=costs,parent_archives_sha256={n:old.sha(HERE/n) for n in ('TABLES_INNER.npz','TABLES_GROW.npz')},selected=")
text=text.replace('Common canonical output relation in all models; input structure comparison only; exposed exploratory DEV.','Common canonical legal Fork pool; input structure comparison only; exposed exploratory DEV.')
text=text.replace('"""B32 continuous moment credit with a fixed-parent normalized read."""','"""B36 true legal-Fork conditional residual learning on a fixed RECENT parent."""')
compile(text,str(P/'run.py'),'exec'); (P/'run.py').write_text(text,encoding='utf8')
print('B36 run generated; unchanged split/evaluate/metric/gate orchestration retained')
