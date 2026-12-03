import core as c
c.verify();start=c.time.perf_counter()
for e in c.load(c.H/'AUDIT_LOCK.json')['files']:assert c.sha(e['path'])==e['sha256']
raw=c.p.dataset(True);d=c.p.compile_data(raw);assert c.np.all(raw['RF']>0)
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
active=keys%126!=125
for f,div in enumerate((1,5,25)):
 fk=(keys//126)*5+(keys%126//div)%5
 for name,mask in [('valid_rows',active),('hit_rows',active&(hit>0)),('noncopy_hit_rows',active&(hit>0)&nc)]:a['field_'+name][f]=present_count(rows,fk,mask,185)
 for name,val in parts.items():a['field_noncopy_conditional_'+name][f]=c.np.bincount((entrydoc*185+fk)[active],weights=(val*nc)[active],minlength=13*185).reshape(13,185)
del parts
weight=a['q0_node_weight'].reshape(37,126);diff=(tf-tg).reshape(37,126);means=c.np.divide((weight*diff).sum(axis=1),weight.sum(axis=1),out=c.np.zeros(37),where=weight.sum(axis=1)>0);center=diff-means[:,None];a.update(score_delta=tf-tg,operator_mean_delta=means,within_operator_centered_delta=center.ravel())
errs={}
with c.np.load(c.H/'TABLES.npz') as z:
 assert set(z.files)==set(a)
 for k,v in a.items():
  err=float(c.np.max(abs(v-z[k]),initial=0));assert err<1e-8,k;errs[k]=err
 # The three views overlap; never sum them as three independent experiments.
 assert c.np.all(a['candidate_incidence']>=a['valid_rows'])
# Parent original grouped likelihood independently agrees with stored raw-candidate replay.
lf=c.p.grouped_objective(xf,'FIELD_RELATION',d,True)[2];lg=c.p.grouped_objective(xg,'GLOBAL_OPERATOR',d,True)[2]
with c.np.load(c.H/'FIT_REPLAY.npz') as z:
 assert c.np.max(abs(lf-z['FIELD_RELATION']))<1e-10 and c.np.max(abs(lg-z['GLOBAL_OPERATOR']))<1e-10
 assert c.np.array_equal(z['doc'],raw['doc']) and c.np.array_equal(z['noncopy'],raw['noncopy'])
zero=c.np.zeros(592);zero[:37]=xg;tz=c.np.asarray(c.p.MAPS['FIELD_RELATION']@zero).ravel();assert c.np.max(abs(grouped_q(tz)-qg))<1e-12
assert c.np.max(abs(c.p.grouped_objective(zero,'FIELD_RELATION',d,True)[2]-lg))<1e-10
r=c.load(c.H/'RESULT.json');gain=(lf-lg)/c.math.log(2)
assert abs(r['FIT_FIELD_minus_GLOBAL_bits']-c.math.fsum(gain))<1e-8
assert abs(r['noncopy_gain_bits']-c.math.fsum(gain[raw['noncopy']]))<1e-8
assert abs(r['outside_gain_bits']-c.math.fsum(gain[~raw['noncopy']]))<1e-8
for item,doc in zip(r['per_document'],c.F):assert item['doc']==doc and abs(item['gain_bits']-c.math.fsum(gain[raw['doc']==doc]))<1e-8
for k,v in r['probability_mass_totals'].items():assert abs(v-c.math.fsum(a[k].ravel()))<1e-8
assert r['rows']==n and r['symbols']==int(raw['symbols'].sum()) and r['documents']==c.F and r['noncopy_rows']==int(raw['noncopy'].sum())
assert r['candidate_incidence']==int(raw['valid'].sum()) and r['unique_row_joint_cells']==int(a['valid_rows'].sum()) and r['fit_updates']==0 and not r['DIAG_scored']
# Replay cohort records from masks and compensated sums independently of main summary helper.
support=(a['noncopy_hit_rows']>0).sum(axis=0);positive=(a['noncopy_conditional_inc_hit']-a['noncopy_conditional_dec_hit']>1e-12).sum(axis=0)
def classes(s):return [('0doc',s==0),('1doc',s==1),('2doc',s==2),('3plus',s>=3)]
for label,mask in classes(support):
 rec=r['support']['joint'][label];assert rec['cells']==int(mask.sum())
 for part in PART_NAMES:assert abs(rec[part]-c.math.fsum(a['noncopy_conditional_'+part][:,mask].ravel()))<1e-8
for label,mask in classes(positive):
 rec=r['support']['positive_target_delta_doc_support'][label];assert rec['cells']==int(mask.sum()) and abs(rec['increased_noncopy_hit']-c.math.fsum(a['noncopy_conditional_inc_hit'][:,mask].ravel()))<1e-8
for f,field in enumerate(('cho','jung','jong')):
 s=(a['field_noncopy_hit_rows'][f]>0).sum(axis=0)
 for label,mask in classes(s):
  rec=r['support']['fields'][field][label];assert rec['cells']==int(mask.sum())
  for part in PART_NAMES:assert abs(rec[part]-c.math.fsum(a['field_noncopy_conditional_'+part][f][:,mask].ravel()))<1e-8
assert rowerr<1e-12
call_balance=c.math.fsum(a['all_call_inc_hit'].ravel())+c.math.fsum(a['all_call_inc_miss'].ravel())-c.math.fsum(a['all_call_dec_hit'].ravel())-c.math.fsum(a['all_call_dec_miss'].ravel());assert abs(call_balance)<1e-8
assert c.np.max(abs(means[:,None]+center-diff))<1e-12 and c.np.max(abs((weight*center).sum(axis=1)))<1e-8
c.save('AUDIT.json',dict(status='PASS_FULL_FIT_PROBABILITY_SUPPORT_PROPAGATION_SCOPE',rows=n,table_max_errors=errs,max_delta_row_sum=rowerr,GEN_call_mass_balance_error=abs(call_balance),zero_delta_control=True,stored_FIELD_GLOBAL_FIT_replayed=True,independent_grouped_vs_raw_candidate_path=True,row_cell_deduplicated=True,field_views_separate=True,operator_mean_and_deviation_both_preserved=True,fit_updates=0,DIAG_scored=False,internal_seconds=c.time.perf_counter()-start,scope='Independent parent compiled mass/read compared to raw dense candidate features; deduplicated sparse support/count and compensated totals; frozen FIT diagnosis, no independent generalization/causal/quality success'))
print('PASS actual learned FIT probability, support counts, field views and gauge-safe score decomposition')
