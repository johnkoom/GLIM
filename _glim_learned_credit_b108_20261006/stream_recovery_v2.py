import core as c
c.verify();start=c.time.perf_counter()
for e in c.load(c.H/'STREAM_LOCK.json')['files']:assert c.sha(e['path'])==e['sha256']
raw=c.p.dataset(True);d=c.p.compile_data(raw);n=d['n'];xf,xg=c.models();tf=c.np.asarray(c.p.MAPS['FIELD_RELATION']@xf).ravel();tg=c.np.asarray(c.p.MAPS['GLOBAL_OPERATOR']@xg).ravel();assert c.np.max(abs(tf-c.nodes(xf,True)))<1e-10 and c.np.max(abs(tg-c.nodes(xg,False)))<1e-10
a=c.tables();del a['candidate_incidence'];docs=c.np.array([c.F.index(int(v)) for v in raw['doc']]);lf=c.np.zeros(n);lg=c.np.zeros(n);rowerr=0.;sample=c.np.unique(c.np.r_[c.np.flatnonzero(raw['noncopy'])[c.np.linspace(0,int(raw['noncopy'].sum())-1,16,dtype=int)],c.np.linspace(0,n-1,16,dtype=int)]);sample_error=0.;sample_count_error=0

def cnt(keys,rr,mask,width,doc,length):
 mat=c.csr_matrix((c.np.ones(int(mask.sum())),(rr[mask],keys[mask])),shape=(length,width));mat.sum_duplicates();mat.data[:]=1
 project=c.csr_matrix((c.np.ones(length),(doc,c.np.arange(length))),shape=(13,length));return c.np.asarray((project@mat).toarray(),dtype=c.np.int64)

for b in range(0,n,193):
 e=min(n,b+193);v=d['V'][b:e].tocsr();at0=d['V'].indptr[b];at1=d['V'].indptr[e];keys=v.indices;rr=c.np.repeat(c.np.arange(e-b),c.np.diff(v.indptr));doc=docs[b:e];did=doc[rr];hit=d['hitfrac'][at0:at1];validmass=raw['pv'][b:e];noncopy=raw['noncopy'][b:e][rr];q=[];nonempty=c.np.flatnonzero(c.np.diff(v.indptr)>0)
 for j,tau in enumerate((tf,tg)):
  logits=c.np.log(v.data)+tau[keys];top=c.np.zeros(e-b);top[nonempty]=c.np.maximum.reduceat(logits,v.indptr[nonempty]);w=c.np.exp(logits-top[rr]);den=c.np.bincount(rr,weights=w,minlength=e-b);qq=w/den[rr];q.append(qq);match=raw['copyhit'][b:e]+raw['GG']*validmass*c.np.bincount(rr,weights=qq*hit,minlength=e-b)
  with c.np.errstate(divide='ignore'):lp=c.np.logaddexp(raw['base'][b:e]+c.np.log(raw['fallback'][b:e]),raw['bd'][b:e]+c.np.log(match))
  (lf if j==0 else lg)[b:e]=lp
 delta=q[0]-q[1];rowerr=max(rowerr,float(c.np.max(abs(c.np.bincount(rr,weights=delta,minlength=e-b)))));pos=c.np.maximum(delta,0);neg=c.np.maximum(-delta,0);parts=dict(inc_hit=pos*hit,dec_hit=neg*hit,inc_miss=pos*(1-hit),dec_miss=neg*(1-hit));ix=did*c.DIM+keys
 for scope,mask in [('all',c.np.ones(len(rr),bool)),('noncopy',noncopy)]:
  for scale_name,scale in [('conditional',c.np.ones(len(rr))),('call',raw['GG']*validmass[rr])]:
   for part,value in parts.items():a[f'{scope}_{scale_name}_{part}']+=c.np.bincount(ix,weights=value*mask*scale,minlength=13*c.DIM).reshape(13,c.DIM)
 for name,mask in [('valid_rows',c.np.ones(len(rr),bool)),('hit_rows',hit>0),('noncopy_hit_rows',(hit>0)&noncopy)]:a[name]+=cnt(keys,rr,mask,c.DIM,doc,e-b)
 a['q0_node_weight']+=c.np.bincount(keys,weights=d['q0'][at0:at1],minlength=c.DIM);active=keys%126!=125
 for f,div in enumerate((1,5,25)):
  fk=keys//126*5+(keys%126//div)%5
  for name,mask in [('valid_rows',active),('hit_rows',active&(hit>0)),('noncopy_hit_rows',active&(hit>0)&noncopy)]:a['field_'+name][f]+=cnt(fk,rr,mask,185,doc,e-b)
  for part,value in parts.items():a['field_noncopy_conditional_'+part][f]+=c.np.bincount((did*185+fk)[active],weights=(value*noncopy)[active],minlength=13*185).reshape(13,185)
 # Fixed sample raw-candidate probability and support replay within this block.
 for row in sample[(sample>=b)&(sample<e)]:
  i=int(row);local=i-b;sig=raw['features']['joint'][i].astype(c.np.int64);rkey=c.OPS*126+c.np.where(sig==255,125,sig);valid=raw['valid'][i];realhit=raw['hit'][i];qraw=[]
  for tau in (c.nodes(xf,True),c.nodes(xg,False)):
   logits=c.np.log(raw['RF'])+tau[rkey];top=float(c.np.max(logits[valid])) if valid.any() else 0.;w=c.np.exp(c.np.where(valid,logits-top,-c.np.inf));den=w.sum();qraw.append(c.np.divide(w,den,out=c.np.zeros_like(w),where=den>0))
  rd=qraw[0]-qraw[1];rparts=dict(inc_hit=c.np.maximum(rd,0)*realhit,dec_hit=c.np.maximum(-rd,0)*realhit,inc_miss=c.np.maximum(rd,0)*(~realhit),dec_miss=c.np.maximum(-rd,0)*(~realhit));lo=v.indptr[local];hi=v.indptr[local+1]
  for part in parts:
   direct=c.np.bincount(rkey[valid],weights=rparts[part][valid],minlength=c.DIM);group=c.np.bincount(keys[lo:hi],weights=parts[part][lo:hi],minlength=c.DIM);sample_error=max(sample_error,float(c.np.max(abs(direct-group))))
  for mask,gm in [(valid,c.np.ones(hi-lo,bool)),(realhit,hit[lo:hi]>0),(realhit&raw['noncopy'][i],(hit[lo:hi]>0)&raw['noncopy'][i])]:
   direct=c.np.zeros(c.DIM,dtype=bool);direct[rkey[mask]]=True;group=c.np.zeros(c.DIM,dtype=bool);group[keys[lo:hi][gm]]=True;sample_count_error=max(sample_count_error,int(c.np.count_nonzero(direct!=group)))
 assert sample_error<1e-10 and sample_count_error==0
c.save('STREAM_PROGRESS.json',dict(stage='ALL_FIT_GROUPED_TABLES_COMPLETE',seconds=c.time.perf_counter()-start));assert rowerr<1e-12
with c.np.load(c.PARENT/'FIT_PREDICTIONS.npz') as z:assert c.np.max(abs(lf-z['FIELD_RELATION']))<1e-10 and c.np.max(abs(lg-z['GLOBAL_OPERATOR']))<1e-10
zero=c.np.zeros(592);zero[:37]=xg;assert c.np.array_equal(c.np.asarray(c.p.MAPS['FIELD_RELATION']@zero).ravel(),tg)
weight=a['q0_node_weight'].reshape(37,126);diff=(tf-tg).reshape(37,126);means=c.np.divide((weight*diff).sum(axis=1),weight.sum(axis=1),out=c.np.zeros(37),where=weight.sum(axis=1)>0);center=diff-means[:,None];assert c.np.max(abs(means[:,None]+center-diff))<1e-12 and c.np.max(abs((weight*center).sum(axis=1)))<1e-8
a.update(score_delta=tf-tg,operator_mean_delta=means,within_operator_centered_delta=center.ravel())
for scope in ('all','noncopy'):
 for scale in ('conditional','call'):
  error=c.math.fsum(a[f'{scope}_{scale}_inc_hit'].ravel())+c.math.fsum(a[f'{scope}_{scale}_inc_miss'].ravel())-c.math.fsum(a[f'{scope}_{scale}_dec_hit'].ravel())-c.math.fsum(a[f'{scope}_{scale}_dec_miss'].ravel());assert abs(error)<1e-8
c.np.savez(c.H/'RECOVERY_TABLES.npz',**a);c.np.savez(c.H/'RECOVERY_FIT_REPLAY.npz',FIELD_RELATION=lf,GLOBAL_OPERATOR=lg,doc=raw['doc'],noncopy=raw['noncopy']);gain=(lf-lg)/c.math.log(2);totals={k:c.math.fsum(v.ravel()) for k,v in a.items() if k.endswith(('inc_hit','dec_hit','inc_miss','dec_miss')) and not k.startswith('field_')}
r=dict(status='LIMITED_STREAMED_GROUPED_FIT_DIAGNOSTIC',rows=n,symbols=int(raw['symbols'].sum()),documents=c.F,noncopy_rows=int(raw['noncopy'].sum()),FIT_FIELD_minus_GLOBAL_bits=c.math.fsum(gain),noncopy_gain_bits=c.math.fsum(gain[raw['noncopy']]),outside_gain_bits=c.math.fsum(gain[~raw['noncopy']]),candidate_incidence=int(raw['valid'].sum()),unique_row_joint_cells=int(a['valid_rows'].sum()),probability_mass_totals=totals,support=c.summarize(a),max_delta_row_sum=rowerr,raw_independent_sample_rows=len(sample),sample_probability_mass_cell_error=sample_error,sample_row_cell_count_error=sample_count_error,full_raw_candidate_replay_complete=False,fit_updates=0,DIAG_scored=False,main_restarted=False,internal_seconds=c.time.perf_counter()-start,scope='Existing verified parent grouped allFIT statistics+full FIT LP replay/zero/mass conservation, fixed32 raw rows probability/count sample. Original raw full-run time failure and unstreamed audit memory failure preserved. Not full raw-table audit, causal or generalization claim; raw candidate incidence total only')
c.save('RECOVERY_RESULT.json',r);c.save('RECOVERY_AUDIT.json',dict(status='PASS_STREAMED_GROUPED_FIT_AND_FIXED_RAW_SAMPLE_SCOPE',full_raw_table_replayed=False,raw_sample_rows=len(sample),max_sample_mass_error=sample_error,sample_support_error=sample_count_error,full_FIT_LP_storage_replayed=True,row_mass_conservation=True,zero_control=True,fit_updates=0,DIAG_scored=False));c.save('STREAM_PROGRESS.json',dict(stage='TERMINAL_RECOVERY_PASS',seconds=c.time.perf_counter()-start));print(c.json.dumps({k:r[k] for k in ['status','FIT_FIELD_minus_GLOBAL_bits','noncopy_gain_bits','internal_seconds']}))
