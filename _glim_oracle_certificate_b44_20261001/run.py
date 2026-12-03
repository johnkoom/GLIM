import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import importlib.util,json,math,time
from pathlib import Path
import numpy as np
from certificate import optimum_certificate
H=Path(__file__).resolve().parent;BASE=H.parent/'_glim_joint_forks_b42_20261001';PREVIOUS=H.parent/'_glim_oracle_ceiling_b43_20261001'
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
 arc=np.load(PREVIOUS/'BOUNDS.npz',allow_pickle=False);prior=json.loads((PREVIOUS/'RESULT.json').read_text());open_rules=np.argwhere(arc['rule_upper_net_bits']>0);assert len(open_rules)==23 and len(set(int(ci) for ci,si in open_rules))==8;cache={};entries=[];root=model['root_inner']['select_gain_bits']
 for ci,si in open_rules:
  ci,si=int(ci),int(si);js=c.queries(subsets[si])
  if ci not in cache:
   N,_,_=c.previous.moments(R,c.previous.encoded(X,candidates[ci]));cache[ci]=(N,c.previous.encoded(XV,candidates[ci]),{})
  N,groups,scalars=cache[ci];theta=np.zeros((4,len(js)));gain=cert=0.
  for k,j in enumerate(js):
   if j not in scalars:
    v=V['info'][j];labels=groups[v['rows']];scalars[j]=[optimum_certificate(v['b'][labels==g],v['t'][labels==g]) if N[g,j]>0 else (0.,0.,0.) for g in range(4)]
   for g,(coefficient,delta,upper) in enumerate(scalars[j]):theta[g,k]=coefficient;gain+=delta;cert+=upper
  C=int(np.any(N[:,js]>0,axis=1).sum());cost=c.charge(C,len(js),M,len(X),Q);assert abs(cost-arc['penalty_bits'][ci,si])<1e-10;coarse=arc['rule_upper_net_bits'][ci,si]+cost+root;assert gain<=coarse+1e-6;cert=min(cert,float(coarse));margin=cert-root-cost+1e-6
  entries.append(dict(candidate_index=ci,subset_index=si,queries=js,features=[defs[i] for i in candidates[ci]],theta=theta.tolist(),oracle_gain_bits=gain,tangent_upper_gain_bits=cert,cost_bits=cost,certified_net_upper_bits=margin,oracle_net_bits=gain-root-cost,original_fit_gain_bits=float(coverage['query_select_gain_bits'][ci,js].sum()),certified_cost_miss=bool(margin<0)))
 fixed=arc['rule_upper_net_bits'];other=float(np.nanmax(fixed[fixed<=0]));certified_all=all(e['certified_cost_miss'] for e in entries) and other+1e-6<0
 out=dict(status='PASS_READONLY_CERTIFICATE',open_rules_verified=len(entries),sources_verified=len(cache),single_open_rules=sum(len(e['queries'])==1 for e in entries),joint_open_rules=sum(len(e['queries'])==2 for e in entries),positive_oracle_rules=sum(e['oracle_net_bits']>0 for e in entries),uncertified_rules=sum(not e['certified_cost_miss'] for e in entries),previous_negative_upper_count=int(np.sum(np.isfinite(fixed)&(fixed<=0))),previous_negative_max_upper_bits=other,all_registered_family_cost_miss_certified=certified_all,all_registered_family_rules=prior['eligible_single_rules']+prior['eligible_joint_rules'],best_oracle_single=max((e for e in entries if len(e['queries'])==1),key=lambda e:e['oracle_net_bits']),best_oracle_joint=max((e for e in entries if len(e['queries'])==2),key=lambda e:e['oracle_net_bits']),rules=entries,original_model_sha256=c.old.sha(BASE/'MODEL.json'),original_result_sha256=c.old.sha(BASE/'RESULT.json'),previous_result_sha256=c.old.sha(PREVIOUS/'RESULT.json'),previous_audit_sha256=c.old.sha(PREVIOUS/'AUDIT.json'),elapsed_seconds=time.perf_counter()-started,claim='Only this fixed source/parent/data/cost/logit range. Answer-conditioned certificate; no deployable learner.')
 (H/'RESULT.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items() if k!='rules'}))
if __name__=='__main__':main()
