import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,json,math,time
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;BASE=H.parent/'_glim_joint_forks_b42_20261001'
s=importlib.util.spec_from_file_location('counter_string_reference',BASE/'audit.py');a=importlib.util.module_from_spec(s);s.loader.exec_module(a);ref=a.ref

def independent_oracle(b,t):
 if len(b)==0:return 0.,0.
 z=np.log(b)-np.log1p(-b)
 def d(v):return float(np.sum(t)-np.sum(1/(1+np.exp(-(z+v)))))
 if d(-1)<=0:v=-1.
 elif d(1)>=0:v=1.
 else:
  lo,hi=-1.,1.
  for _ in range(60):
   mid=(lo+hi)/2
   if d(mid)>0:lo=mid
   else:hi=mid
  v=(hi+lo)/2
 return v,float(np.sum(t*v-np.log((1-b)+b*np.exp(v)))/math.log(2))

def main():
 start=time.perf_counter();lock=json.loads((H/'LOCK.json').read_text());assert all(ref.ref.sha(Path(v['path']))==v['sha256'] for v in lock['files']);saved=json.loads((H/'RESULT.json').read_text());assert saved['original_result_sha256']==ref.ref.sha(BASE/'RESULT.json') and saved['original_model_sha256']==ref.ref.sha(BASE/'MODEL.json') and saved['bounds_sha256']==ref.ref.sha(H/'BOUNDS.npz')
 old=json.loads((BASE/'RESULT.json').read_text());model=json.loads((BASE/'MODEL.json').read_text());arc=np.load(H/'BOUNDS.npz',allow_pickle=False);data,words,meta=ref.ref.reconstruct();assert meta==old['metadata'];tr=np.flatnonzero(np.isin(data['doc'],old['inner_fit_doc_indices']));vr=np.flatnonzero(np.isin(data['doc'],old['inner_select_doc_indices']));ta=tr[data['q'][tr]>=0];va=vr[data['q'][vr]>=0];books=ref.ref.books();codec=np.load(H.parent/'_glim_legal_fork_b34_20261001/CODEC.npz',allow_pickle=False);nodes,rank=codec['nodes'],codec['rank'];pool=old['output_pool'];project=ref.projections(ref.reference.build(data,tr),nodes,pool,rank);R=ref.relations(data,ta,project,nodes,pool,rank);V=ref.relations(data,va,project,nodes,pool,rank)
 X,defs=ref.prior.independent_features(data,ta,words,'TRUE',books);XV,_=ref.prior.independent_features(data,va,words,'TRUE',books);candidates=ref.prior.registered(defs,'TRUE',True);M=len(candidates);Q=len(pool);subsets=a.subset_table(Q);ranks=np.load(BASE/model['scans']['TRUE_JOINT']['rank_archive'],allow_pickle=False);root=model['root_inner']['select_gain_bits'];all_upper=np.full_like(ranks,np.nan);all_cost=np.full_like(ranks,np.nan);minK=[]
 for v in V['info']:
  b=v['b'];assert np.all((b>0)&(b<1));Hess=b*(1-b);K=Hess*np.minimum(math.exp(-1)/((1-b)+b*math.exp(-1))**2,math.e/((1-b)+b*math.e)**2);assert np.all(K>=Hess/math.e-1e-14);minK.append(K)
 for ci,fs in enumerate(candidates):
  N,_,_=ref.moment(R,ref.reference.code(X,fs));group=ref.reference.code(XV,fs);_,G,_=ref.moment(V,group);K=np.column_stack([np.bincount(group[v['rows']],weights=k,minlength=4) for v,k in zip(V['info'],minK)]);U=np.zeros_like(G);small=(K>0)&(np.abs(G)<=K);large=(K>0)&(~small);U[small]=.5*G[small]**2/K[small];U[large]=np.abs(G[large])-.5*K[large];assert np.all((K>0)|(G==0));U/=math.log(2);U[N==0]=0.;assert np.allclose(U,arc['group_upper_bits'][ci],atol=1e-6,rtol=0)
  mask=N>0;supported=(mask.sum(axis=0)>=2)&np.all((N==0)|(N>=512),axis=0);sums=U.sum(axis=0)
  for c in (2,3,4):
   js=np.flatnonzero(supported&(mask.sum(axis=0)==c));cost=a.cost(c,1,M,len(X),Q);all_cost[ci,js]=cost;all_upper[ci,js]=sums[js]-root-cost
  pairs=np.asarray(subsets[Q:]);aa,bb=pairs.T;counts=(mask[:,aa]|mask[:,bb]).sum(axis=0);valid=supported[aa]&supported[bb]
  for c in (2,3,4):
   ix=np.flatnonzero(valid&(counts==c));cost=a.cost(c,2,M,len(X),Q);all_cost[ci,Q+ix]=cost;all_upper[ci,Q+ix]=sums[aa[ix]]+sums[bb[ix]]-root-cost
  assert np.array_equal(np.isfinite(all_upper[ci]),np.isfinite(ranks[ci])) and np.allclose(all_upper[ci],arc['rule_upper_net_bits'][ci],atol=1e-6,rtol=0,equal_nan=True) and np.allclose(all_cost[ci],arc['penalty_bits'][ci],atol=1e-10,rtol=0,equal_nan=True)
 assert np.isfinite(all_upper[:,:Q]).sum()==saved['eligible_single_rules'] and np.isfinite(all_upper[:,Q:]).sum()==saved['eligible_joint_rules'];assert int((all_upper[:,:Q]>0).sum())==saved['upper_positive_single_rules'] and int((all_upper[:,Q:]>0).sum())==saved['upper_positive_joint_rules']
 indices=np.flatnonzero(np.isfinite(arc['rule_upper_net_bits'][:,Q:]));ci=indices//(len(subsets)-Q);si=indices%(len(subsets)-Q)+Q;values=arc['rule_upper_net_bits'][ci,si];order=np.lexsort((si,ci,-values))[:8]
 original=np.load(BASE/'COVERAGE_ARRAYS.npz',allow_pickle=False)
 for ix,e in zip(order,saved['oracle_top_joint_rules']):
  source=int(ci[ix]);subset=int(si[ix]);js=subsets[subset];assert e['candidate_index']==source and e['subset_index']==subset and e['queries']==list(js) and e['features']==[defs[v] for v in candidates[source]];group=ref.reference.code(XV,candidates[source]);theta=np.zeros((4,len(js)));gain=0.;fitN,_,_=ref.moment(R,ref.reference.code(X,candidates[source]))
  for k,j in enumerate(js):
   v=V['info'][j];labels=group[v['rows']]
   for g in range(4):
    keep=(labels==g)&(fitN[g,j]>0);theta[g,k],delta=independent_oracle(v['b'][keep],v['t'][keep]);gain+=delta
  assert np.allclose(theta,e['oracle_theta'],atol=1e-6,rtol=0) and abs(gain-e['oracle_gain_bits'])<1e-6 and gain<=e['upper_gain_bits']+1e-6 and abs(gain-root-e['penalty_bits']-e['oracle_net_bits'])<1e-6 and abs(original['query_select_gain_bits'][source,list(js)].sum()-e['original_fit_gain_bits'])<1e-6
 out=dict(status='PASS',source_candidates=M,single_rules_verified=saved['eligible_single_rules'],joint_rules_verified=saved['eligible_joint_rules'],oracle_joint_rules_verified=len(saved['oracle_top_joint_rules']),independent_Counter_string_reconstruction=True,independent_curvature_algebra_and_closed_form=True,model_result_unchanged=True,result_sha256=ref.ref.sha(H/'RESULT.json'),elapsed_seconds=time.perf_counter()-start)
 (H/'AUDIT.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
if __name__=='__main__':main()
