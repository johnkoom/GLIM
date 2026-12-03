import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import importlib.util,json,math,time
from pathlib import Path
import numpy as np
from bound import curvature,upper,oracle
H=Path(__file__).resolve().parent;BASE=H.parent/'_glim_joint_forks_b42_20261001'
s=importlib.util.spec_from_file_location('b42_frozen_core',BASE/'core.py');c=importlib.util.module_from_spec(s);s.loader.exec_module(c)

def main():
 started=time.perf_counter();lock=json.loads((H/'LOCK.json').read_text());assert all(c.old.sha(Path(v['path']))==v['sha256'] for v in lock['files'])
 old=json.loads((BASE/'RESULT.json').read_text());model=json.loads((BASE/'MODEL.json').read_text());coverage=np.load(BASE/'COVERAGE_ARRAYS.npz',allow_pickle=False)
 data,words,meta=c.old.dataset();assert meta==old['metadata'];tr=np.flatnonzero(np.isin(data['doc'],old['inner_fit_doc_indices']));vr=np.flatnonzero(np.isin(data['doc'],old['inner_select_doc_indices']));tr=tr[data['q'][tr]>=0];vr=vr[data['q'][vr]>=0]
 archive=np.load(BASE/'TABLES_INNER.npz',allow_pickle=False);ts={}
 for name in ('U','c1','c2','u','RECENT'):
  table=c.old.Table.__new__(c.old.Table)
  for field in ('address','total','key','count'):setattr(table,field,archive[name+'_'+field])
  ts[name]=table
 parent=c.PrefixParent(ts,c.codec_load());pool=old['output_pool'];R=c.relations(data,tr,parent,pool);V=c.relations(data,vr,parent,pool);Q=len(pool)
 f=c.program.Features(words,c.old.codebooks());X,defs=f.get(data,tr,'TRUE');XV,_=f.get(data,vr,'TRUE');assert defs==model['definitions']['TRUE_JOINT'];candidates=c.program.family(defs,'TRUE',True);M=len(candidates);subsets=c.subsets(Q);ranks=np.load(BASE/model['scans']['TRUE_JOINT']['rank_archive'],allow_pickle=False)
 U=np.zeros((M,4,Q));ceilings=np.full_like(ranks,np.nan);penalties=np.full_like(ranks,np.nan);root=model['root_inner']['select_gain_bits'];ks=[curvature(v['b']) for v in V['info']]
 for ci,fs in enumerate(candidates):
  N,_,_=c.previous.moments(R,c.previous.encoded(X,fs));groups=c.previous.encoded(XV,fs);_,G,_=c.previous.moments(V,groups);K=np.column_stack([np.bincount(groups[v['rows']],weights=k,minlength=4) for v,k in zip(V['info'],ks)]);U[ci]=upper(G,K);U[ci][N==0]=0.
  for si in np.flatnonzero(np.isfinite(ranks[ci])):
   js=c.queries(subsets[si]);C=int(np.any(N[:,js]>0,axis=1).sum());penalties[ci,si]=c.charge(C,len(js),M,len(X),Q);ceilings[ci,si]=float(U[ci][:,js].sum())-root-penalties[ci,si]
 np.savez(H/'BOUNDS.npz',group_upper_bits=U,rule_upper_net_bits=ceilings,penalty_bits=penalties)
 indices=np.flatnonzero(np.isfinite(ceilings[:,Q:]));ci=indices//(len(subsets)-Q);si=indices%(len(subsets)-Q)+Q;values=ceilings[ci,si];order=np.lexsort((si,ci,-values))[:8];choices=[]
 for ix in order:
  source=int(ci[ix]);subset=int(si[ix]);js=c.queries(subsets[subset]);groups=c.previous.encoded(XV,candidates[source]);theta=np.zeros((4,len(js)));gain=0.;fitN,_,_=c.previous.moments(R,c.previous.encoded(X,candidates[source]))
  for k,j in enumerate(js):
   v=V['info'][j];labels=groups[v['rows']]
   for g in range(4):
    keep=(labels==g)&(fitN[g,j]>0);theta[g,k],saved_gain=oracle(v['b'][keep],v['t'][keep]);gain+=saved_gain
  bound=float(U[source][:,js].sum());cost=float(penalties[source,subset]);assert gain<=bound+1e-6
  choices.append(dict(candidate_index=source,subset_index=subset,queries=js,features=[defs[j] for j in candidates[source]],oracle_theta=theta.tolist(),oracle_gain_bits=gain,upper_gain_bits=bound,penalty_bits=cost,oracle_net_bits=gain-root-cost,original_fit_gain_bits=float(coverage['query_select_gain_bits'][source,js].sum())))
 result=dict(status='PASS_READONLY_DIAGNOSTIC',candidate_count=M,eligible_single_rules=int(np.isfinite(ceilings[:,:Q]).sum()),eligible_joint_rules=int(np.isfinite(ceilings[:,Q:]).sum()),upper_positive_single_rules=int((ceilings[:,:Q]>0).sum()),upper_positive_joint_rules=int((ceilings[:,Q:]>0).sum()),max_joint_upper_net_bits=float(np.nanmax(ceilings[:,Q:])),oracle_top_joint_rules=choices,oracle_top_positive_rules=sum(v['oracle_net_bits']>0 for v in choices),original_result_sha256=c.old.sha(BASE/'RESULT.json'),original_model_sha256=c.old.sha(BASE/'MODEL.json'),bounds_sha256=c.old.sha(H/'BOUNDS.npz'),inner_select_is_oracle_answers=True,claim='Answer-conditioned ceiling diagnosis; no deployable model or natural quality claim.',elapsed_seconds=time.perf_counter()-started)
 (H/'RESULT.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
if __name__=='__main__':main()
