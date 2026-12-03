import core as c

def prepare(d,kind):
    start=c.time.perf_counter();V=d['V'];rows=d['rows'];active=c.np.bincount(rows,weights=(d['hitfrac']>0).astype(float),minlength=d['n'])>0;ids=c.np.flatnonzero(active);keep=active[rows];av=V[ids].tocsr();ar=c.np.repeat(c.np.arange(len(ids),dtype=c.np.int32),c.np.diff(av.indptr));q0=d['q0'];M=V.copy();M.data=q0.copy();P=c.MAPS[kind];moments=(M@P).tocsr();counts=c.np.asarray(M.sum(axis=0)).ravel();weighted=P.multiply(counts[:,None]);A=(P.T@weighted).tocsr();del M,weighted
    mode='dense_model_covariance' if c.SIZES[kind]<=1024 else 'sparse_moment_factors'
    if mode=='dense_model_covariance':
        dense=moments.toarray();K=A.toarray()-dense.T@dense;K=(K+K.T)*.5;del dense,moments,A
        prior=dict(K=K)
    else:prior=dict(A=A,moments=moments)
    baseline_fraction=c.np.bincount(rows,weights=q0*d['hitfrac'],minlength=d['n']);match=d['copyhit']+d['GG']*d['pv']*baseline_fraction
    with c.np.errstate(divide='ignore'):fixed=c.np.logaddexp(d['base']+c.np.log(d['fallback']),d['bd']+c.np.log(match))
    result=dict(V=av,rows=ar,logV=c.np.log(av.data),hitfrac=d['hitfrac'][keep],nonempty=c.np.flatnonzero(c.np.diff(av.indptr)>0),n=len(ids),full_n=d['n'],ids=ids,fixed_lp=fixed,base=d['base'],bd=d['bd'][ids],fallback=d['fallback'][ids],copyhit=d['copyhit'][ids],pv=d['pv'][ids],GG=d['GG'],prior=prior,prior_mode=mode)
    result['mean_fixed_valid_GEN_mass']=float((d['GG']*d['pv']).mean());result['prepare_seconds']=c.time.perf_counter()-start;result['bytes']=av.data.nbytes+av.indices.nbytes+av.indptr.nbytes+sum(x.nbytes for x in result.values() if isinstance(x,c.np.ndarray))+sum(x.data.nbytes+x.indices.nbytes+x.indptr.nbytes if hasattr(x,'indptr') else x.nbytes for x in prior.values())
    c.gc.collect();return result

def objective(x,kind,d,details=False):
    tau=c.np.asarray(c.MAPS[kind]@x).ravel();V=d['V'];rows=d['rows'];logits=d['logV']+tau[V.indices];top=c.np.zeros(d['n']);top[d['nonempty']]=c.np.maximum.reduceat(logits,V.indptr[d['nonempty']]);w=c.np.exp(logits-top[rows]);normal=c.np.bincount(rows,weights=w,minlength=d['n']);q=w/normal[rows];fraction=c.np.bincount(rows,weights=q*d['hitfrac'],minlength=d['n']);match=d['copyhit']+d['GG']*d['pv']*fraction
    with c.np.errstate(divide='ignore'):lp=c.np.logaddexp(d['base'][d['ids']]+c.np.log(d['fallback']),d['bd']+c.np.log(match))
    dd=c.np.zeros(d['n']);has=fraction>0;dd[has]=c.np.exp(d['bd'][has]-lp[has]);post=d['GG']*d['pv'][rows]*dd[rows]*q*d['hitfrac'];pg=c.np.bincount(rows,weights=post,minlength=d['n']);scoreg=c.np.bincount(V.indices,weights=q*pg[rows]-post,minlength=c.DIM);g=c.np.asarray(c.MAPS[kind].T@scoreg).ravel();pr=d['prior']
    if d['prior_mode']=='dense_model_covariance':kpx=pr['K']@x
    else:kpx=c.np.asarray(pr['A']@x-pr['moments'].T@(pr['moments']@x)).ravel()
    penalty=.5*float(x@kpx)/d['full_n'];g+=kpx/d['full_n'];full=d['fixed_lp'].copy();full[d['ids']]=lp;loss=float(-(full-d['base']).sum()+penalty);stats=dict(penalty=penalty,GEN_valid_target_posterior_sum=float(pg.sum()),mean_fixed_valid_GEN_mass=d['mean_fixed_valid_GEN_mass'])
    return (loss,g,full,stats) if details else (loss,g)
