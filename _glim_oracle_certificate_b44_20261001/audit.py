import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,json,math,time
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;BASE=H.parent/'_glim_joint_forks_b42_20261001';PREVIOUS=H.parent/'_glim_oracle_ceiling_b43_20261001'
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
 start=time.perf_counter();lock=json.loads((H/'LOCK.json').read_text());assert all(ref.ref.sha(Path(v['path']))==v['sha256'] for v in lock['files']);saved=json.loads((H/'RESULT.json').read_text());assert saved['original_result_sha256']==ref.ref.sha(BASE/'RESULT.json') and saved['original_model_sha256']==ref.ref.sha(BASE/'MODEL.json') and saved['previous_result_sha256']==ref.ref.sha(PREVIOUS/'RESULT.json') and saved['previous_audit_sha256']==ref.ref.sha(PREVIOUS/'AUDIT.json')
 old=json.loads((BASE/'RESULT.json').read_text());model=json.loads((BASE/'MODEL.json').read_text());arc=np.load(PREVIOUS/'BOUNDS.npz',allow_pickle=False);data,words,meta=ref.ref.reconstruct();assert meta==old['metadata'];tr=np.flatnonzero(np.isin(data['doc'],old['inner_fit_doc_indices']));vr=np.flatnonzero(np.isin(data['doc'],old['inner_select_doc_indices']));ta=tr[data['q'][tr]>=0];va=vr[data['q'][vr]>=0];books=ref.ref.books();codec=np.load(H.parent/'_glim_legal_fork_b34_20261001/CODEC.npz',allow_pickle=False);nodes,rank=codec['nodes'],codec['rank'];pool=old['output_pool'];project=ref.projections(ref.reference.build(data,tr),nodes,pool,rank);R=ref.relations(data,ta,project,nodes,pool,rank);V=ref.relations(data,va,project,nodes,pool,rank)
 X,defs=ref.prior.independent_features(data,ta,words,'TRUE',books);XV,_=ref.prior.independent_features(data,va,words,'TRUE',books);candidates=ref.prior.registered(defs,'TRUE',True);M=len(candidates);Q=len(pool);subsets=a.subset_table(Q);ranks=np.load(BASE/model['scans']['TRUE_JOINT']['rank_archive'],allow_pickle=False);root=model['root_inner']['select_gain_bits']
 previous=json.loads((PREVIOUS/'RESULT.json').read_text());previous_audit=json.loads((PREVIOUS/'AUDIT.json').read_text());assert previous_audit['status']=='PASS' and previous_audit['result_sha256']==ref.ref.sha(PREVIOUS/'RESULT.json');open_rules=np.argwhere(arc['rule_upper_net_bits']>0);assert len(open_rules)==23 and len(saved['rules'])==23;rows=[]
 for (ci,si),e in zip(open_rules,saved['rules']):
  ci,si=int(ci),int(si);js=subsets[si];assert e['candidate_index']==ci and e['subset_index']==si and e['queries']==list(js) and e['features']==[defs[i] for i in candidates[ci]];N,_,_=ref.moment(R,ref.reference.code(X,candidates[ci]));group=ref.reference.code(XV,candidates[ci]);theta=np.zeros((4,len(js)));gain=certificate=0.
  for k,j in enumerate(js):
   s=V['info'][j];labels=group[s['rows']]
   for g in range(4):
    if N[g,j]==0:continue
    keep=labels==g;b=s['b'][keep];t=s['t'][keep];value,delta=independent_oracle(b,t);theta[g,k]=value;gain+=delta
    if len(b):
     transformed=1/(1+np.exp(-(np.log(b)-np.log1p(-b)+value)));derivative=float(np.sum(t)-np.sum(transformed));upper=delta+max(derivative*(-1-value),derivative*(1-value),0)/math.log(2)
    else:upper=0.
    certificate+=upper
  C=len(np.flatnonzero(np.any(N[:,js]>0,axis=1)));cost=a.cost(C,len(js),M,len(X),Q);coarse=float(arc['rule_upper_net_bits'][ci,si])+cost+root;certificate=min(certificate,coarse);margin=certificate-root-cost+1e-6
  assert np.allclose(theta,e['theta'],atol=1e-6,rtol=0) and abs(gain-e['oracle_gain_bits'])<1e-6 and abs(certificate-e['tangent_upper_gain_bits'])<1e-6 and abs(cost-e['cost_bits'])<1e-10 and abs(margin-e['certified_net_upper_bits'])<1e-6 and e['certified_cost_miss']==(margin<0) and gain<=certificate+1e-6
  rows.append((ci,si,gain-root-cost,margin))
 other=float(np.nanmax(arc['rule_upper_net_bits'][arc['rule_upper_net_bits']<=0]));negative_count=int(np.sum(np.isfinite(arc['rule_upper_net_bits'])&(arc['rule_upper_net_bits']<=0)));assert negative_count==saved['previous_negative_upper_count']==54661;assert abs(other-saved['previous_negative_max_upper_bits'])<1e-6;assert saved['open_rules_verified']==23 and saved['sources_verified']==8 and saved['single_open_rules']==5 and saved['joint_open_rules']==18
 assert saved['all_registered_family_rules']==54684 and saved['all_registered_family_cost_miss_certified']==(all(v[3]<0 for v in rows) and other+1e-6<0);assert saved['positive_oracle_rules']==sum(v[2]>0 for v in rows) and saved['uncertified_rules']==sum(v[3]>=0 for v in rows)
 for field,k in (('best_oracle_single',1),('best_oracle_joint',2)):
  best=max((v for v in rows if len(subsets[v[1]])==k),key=lambda v:v[2]);assert (best[0],best[1])==(saved[field]['candidate_index'],saved[field]['subset_index'])
 out=dict(status='PASS',independent_Counter_string_data_parent_source=True,exact_oracle_rules_verified=23,global_family_rules_certified=saved['all_registered_family_rules'] if saved['all_registered_family_cost_miss_certified'] else 0,independent_derivative_and_tangent=True,original_model_result_unchanged=True,result_sha256=ref.ref.sha(H/'RESULT.json'),elapsed_seconds=time.perf_counter()-start)
 (H/'AUDIT.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
if __name__=='__main__':main()
