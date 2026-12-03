import core as c
c.verify();start=c.time.perf_counter()
for e in c.load(c.H/'RECOVERY_LOCK.json')['files']:assert c.sha(e['path'])==e['sha256']
raw=c.p.dataset(True);c.save('RECOVERY_PROGRESS.json',dict(stage='FIT_LOADED',seconds=c.time.perf_counter()-start));d=c.p.compile_data(raw);c.save('RECOVERY_PROGRESS.json',dict(stage='GROUPED_COMPILED',seconds=c.time.perf_counter()-start));assert c.np.all(raw['RF']>0)
xf,xg=c.models();a=c.tables();rows=d['rows'];keys=d['V'].indices;n=d['n'];docs=c.np.array([c.F.index(int(v)) for v in raw['doc']]);entrydoc=docs[rows];di=c.csr_matrix((c.np.ones(n),(docs,c.np.arange(n))),shape=(13,n));V=d['V'];nc=raw['noncopy'][rows]
tf=c.np.asarray(c.p.MAPS['FIELD_RELATION']@xf).ravel();tg=c.np.asarray(c.p.MAPS['GLOBAL_OPERATOR']@xg).ravel()

def grouped_q(tau):
 logits=d['logV']+tau[keys];top=c.np.zeros(n);top[d['nonempty']]=c.np.maximum.reduceat(logits,V.indptr[d['nonempty']]);w=c.np.exp(logits-top[rows]);z=c.np.bincount(rows,weights=w,minlength=n);return w/z[rows]
qf=grouped_q(tf);qg=grouped_q(tg);delta=qf-qg;rowerr=float(c.np.max(abs(c.np.bincount(rows,weights=delta,minlength=n))));del qf
hit=d['hitfrac'];pos=c.np.maximum(delta,0);neg=c.np.maximum(-delta,0);del delta
parts=dict(inc_hit=pos*hit,dec_hit=neg*hit,inc_miss=pos*(1-hit),dec_miss=neg*(1-hit));PART_NAMES=tuple(parts);del pos,neg
keydoc=entrydoc*c.DIM+keys
for scope,mask in [('all',c.np.ones(len(rows),dtype=bool)),('noncopy',nc)]:
 for prefix,scale in [('conditional',c.np.ones(len(rows))),('call',raw['GG']*raw['pv'][rows])]:
  for name,val in parts.items():a[f'{scope}_{prefix}_{name}']=c.np.bincount(keydoc,weights=val*mask*scale,minlength=13*c.DIM).reshape(13,c.DIM)

def present_count(rr,kk,mask,width):
 mat=c.csr_matrix((c.np.ones(int(mask.sum())),(rr[mask],kk[mask])),shape=(n,width));mat.sum_duplicates();mat.data[:]=1
 return c.np.asarray((di@mat).toarray(),dtype=c.np.int64)
a['valid_rows']=present_count(rows,keys,c.np.ones(len(rows),dtype=bool),c.DIM)
a['hit_rows']=present_count(rows,keys,hit>0,c.DIM);a['noncopy_hit_rows']=present_count(rows,keys,(hit>0)&nc,c.DIM)
a['q0_node_weight']=c.np.bincount(keys,weights=d['q0'],minlength=c.DIM)
# Raw action incidence is a count matrix, not row-presence or distinct output count.
for b in range(0,n,193):
 e=min(n,b+193);rr,cc=c.np.nonzero(raw['valid'][b:e]);state=raw['features']['joint'][b:e][rr,cc].astype(c.np.int64);state=c.np.where(state==255,125,state);kk=(cc//56)*126+state
 m=c.csr_matrix((c.np.ones(len(rr),dtype=c.np.int64),(rr,kk)),shape=(e-b,c.DIM));a['candidate_incidence']+=c.np.asarray((di[:,b:e]@m).toarray(),dtype=c.np.int64)
c.save('RECOVERY_PROGRESS.json',dict(stage='JOINT_TABLES_DONE',seconds=c.time.perf_counter()-start));active=keys%126!=125
for f,div in enumerate((1,5,25)):
 fk=(keys//126)*5+(keys%126//div)%5
 for name,mask in [('valid_rows',active),('hit_rows',active&(hit>0)),('noncopy_hit_rows',active&(hit>0)&nc)]:a['field_'+name][f]=present_count(rows,fk,mask,185)
 for name,val in parts.items():a['field_noncopy_conditional_'+name][f]=c.np.bincount((entrydoc*185+fk)[active],weights=(val*nc)[active],minlength=13*185).reshape(13,185)
c.save('RECOVERY_PROGRESS.json',dict(stage='FIELD_TABLES_DONE',seconds=c.time.perf_counter()-start));del parts
weight=a['q0_node_weight'].reshape(37,126);diff=(tf-tg).reshape(37,126);means=c.np.divide((weight*diff).sum(axis=1),weight.sum(axis=1),out=c.np.zeros(37),where=weight.sum(axis=1)>0);center=diff-means[:,None];a.update(score_delta=tf-tg,operator_mean_delta=means,within_operator_centered_delta=center.ravel())

lf=c.p.grouped_objective(xf,'FIELD_RELATION',d,True)[2];lg=c.p.grouped_objective(xg,'GLOBAL_OPERATOR',d,True)[2]
with c.np.load(c.PARENT/'FIT_PREDICTIONS.npz') as z:assert c.np.max(abs(lf-z['FIELD_RELATION']))<1e-10 and c.np.max(abs(lg-z['GLOBAL_OPERATOR']))<1e-10
assert c.np.max(abs(c.nodes(xf,True)-tf))<1e-10 and c.np.max(abs(c.nodes(xg,False)-tg))<1e-10
zero=c.np.zeros(592);zero[:37]=xg;assert c.np.max(abs(grouped_q(c.np.asarray(c.p.MAPS['FIELD_RELATION']@zero).ravel())-qg))<1e-12
assert rowerr<1e-12
assert c.np.all(a['candidate_incidence']>=a['valid_rows']) and int(a['candidate_incidence'].sum())==int(raw['valid'].sum())
assert c.np.max(abs(means[:,None]+center-diff))<1e-12 and c.np.max(abs((weight*center).sum(axis=1)))<1e-8
# Predetermined sample:16 evenly spread noncopy FIT +16 evenly spread all FIT.
noncopy=c.np.flatnonzero(raw['noncopy']);sel=c.np.unique(c.np.r_[noncopy[c.np.linspace(0,len(noncopy)-1,16,dtype=int)],c.np.linspace(0,n-1,16,dtype=int)])
small={k:v[sel] if isinstance(v,c.np.ndarray) and len(v)==n else v for k,v in raw.items() if k!='features'};small['features']={k:v[sel] for k,v in raw['features'].items()};sd=c.p.compile_data(small);signal=small['features']['joint'].astype(c.np.int64);state=c.np.where(signal==255,125,signal);rk=c.OPS[None,:]*126+state;valid=small['valid'];hitraw=small['hit'];qs=[]
for tau in (c.nodes(xf,True),c.nodes(xg,False)):
 logits=c.np.log(raw['RF'])[None,:]+tau[rk];top=c.np.max(c.np.where(valid,logits,-c.np.inf),axis=1,keepdims=True);top=c.np.where(valid.any(axis=1,keepdims=True),top,0);w=c.np.exp(c.np.where(valid,logits-top,-c.np.inf));den=w.sum(axis=1,keepdims=True);qs.append(c.np.divide(w,den,out=c.np.zeros_like(w),where=den>0))
sg=[]
for tau in (tf,tg):
 logits=sd['logV']+tau[sd['V'].indices];top=c.np.zeros(sd['n']);top[sd['nonempty']]=c.np.maximum.reduceat(logits,sd['V'].indptr[sd['nonempty']]);w=c.np.exp(logits-top[sd['rows']]);den=c.np.bincount(sd['rows'],weights=w,minlength=sd['n']);sg.append(w/den[sd['rows']])
rawparts={'inc_hit':c.np.maximum(qs[0]-qs[1],0)*hitraw,'dec_hit':c.np.maximum(qs[1]-qs[0],0)*hitraw,'inc_miss':c.np.maximum(qs[0]-qs[1],0)*(~hitraw),'dec_miss':c.np.maximum(qs[1]-qs[0],0)*(~hitraw)};gd=sg[0]-sg[1];gparts={'inc_hit':c.np.maximum(gd,0)*sd['hitfrac'],'dec_hit':c.np.maximum(-gd,0)*sd['hitfrac'],'inc_miss':c.np.maximum(gd,0)*(1-sd['hitfrac']),'dec_miss':c.np.maximum(-gd,0)*(1-sd['hitfrac'])};sample_errors={}
for name in rawparts:
 rr,cc=c.np.nonzero(valid);rm=c.csr_matrix((rawparts[name][rr,cc],(rr,rk[rr,cc])),shape=(len(sel),c.DIM));gm=c.csr_matrix((gparts[name],sd['V'].indices,sd['V'].indptr),shape=(len(sel),c.DIM));diffm=rm-gm;err=float(c.np.max(abs(diffm.data),initial=0));assert err<1e-10;sample_errors[name]=err
for tag,arr in [('valid_rows',valid),('hit_rows',hitraw),('noncopy_hit_rows',hitraw&small['noncopy'][:,None])]:
 rr,cc=c.np.nonzero(arr);mat=c.csr_matrix((c.np.ones(len(rr)),(rr,rk[rr,cc])),shape=(len(sel),c.DIM));mat.data[:]=1;selectdoc=c.np.array([c.F.index(int(v)) for v in small['doc']]);ss=c.csr_matrix((c.np.ones(len(sel)),(selectdoc,c.np.arange(len(sel)))),shape=(13,len(sel)));direct=(ss@mat).toarray()
 mask=c.np.ones(sd['V'].nnz,dtype=bool) if tag=='valid_rows' else sd['hitfrac']>0
 if tag=='noncopy_hit_rows':mask&=small['noncopy'][sd['rows']]
 grouped=c.csr_matrix((c.np.ones(int(mask.sum())),(sd['rows'][mask],sd['V'].indices[mask])),shape=(len(sel),c.DIM));grouped.data[:]=1;assert c.np.array_equal(direct,(ss@grouped).toarray())
# Full FIT mass identities are verified; full independent raw TABLES replay was not completed.
for scope in ('all','noncopy'):
 for scale in ('conditional','call'):
  error=c.math.fsum(a[f'{scope}_{scale}_inc_hit'].ravel())+c.math.fsum(a[f'{scope}_{scale}_inc_miss'].ravel())-c.math.fsum(a[f'{scope}_{scale}_dec_hit'].ravel())-c.math.fsum(a[f'{scope}_{scale}_dec_miss'].ravel());assert abs(error)<1e-8
c.np.savez(c.H/'RECOVERY_TABLES.npz',**a);c.np.savez(c.H/'RECOVERY_FIT_REPLAY.npz',FIELD_RELATION=lf,GLOBAL_OPERATOR=lg,doc=raw['doc'],noncopy=raw['noncopy'])
gain=(lf-lg)/c.math.log(2);totals={k:c.math.fsum(v.ravel()) for k,v in a.items() if k.endswith(('inc_hit','dec_hit','inc_miss','dec_miss')) and not k.startswith('field_')}
r=dict(status='LIMITED_FROZEN_FIT_RECOVERY_DIAGNOSTIC',rows=n,symbols=int(raw['symbols'].sum()),documents=c.F,noncopy_rows=int(raw['noncopy'].sum()),FIT_FIELD_minus_GLOBAL_bits=c.math.fsum(gain),noncopy_gain_bits=c.math.fsum(gain[raw['noncopy']]),outside_gain_bits=c.math.fsum(gain[~raw['noncopy']]),candidate_incidence=int(a['candidate_incidence'].sum()),unique_row_joint_cells=int(a['valid_rows'].sum()),per_document=[dict(doc=v,gain_bits=c.math.fsum(gain[raw['doc']==v])) for v in c.F],probability_mass_totals=totals,support=c.summarize(a),max_delta_row_sum=rowerr,raw_independent_sample_rows=int(len(sel)),sample_delta_cell_errors=sample_errors,full_raw_candidate_replay_complete=False,fit_updates=0,DIAG_scored=False,main_restarted=False,internal_seconds=c.time.perf_counter()-start,scope='Existing audited parent grouped allFIT read/statistics, full LP storage reproduction/zero/mass identities; fixed32-row raw independent mass/count check only. Original B108 full raw independent run failed time and had no output; no full diagnostic table audit, causal/quality/generalization claim')
c.save('RECOVERY_RESULT.json',r);c.save('RECOVERY_AUDIT.json',dict(status='PASS_GROUPED_ALL_FIT_AND_FIXED_SAMPLE_SCOPE',full_raw_candidate_table_replayed=False,parent_full_LP_storage_replayed=True,zero_control=True,raw_sample_rows=len(sel),sample_errors=sample_errors,row_and_mass_conservation=True,fit_updates=0,DIAG_scored=False));c.save('RECOVERY_PROGRESS.json',dict(stage='TERMINAL_RECOVERY_PASS',seconds=c.time.perf_counter()-start));print(c.json.dumps({k:r[k] for k in ['status','FIT_FIELD_minus_GLOBAL_bits','noncopy_gain_bits','internal_seconds']}))
