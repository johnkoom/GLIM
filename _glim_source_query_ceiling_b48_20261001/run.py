import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,json,math,time
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent;B=ROOT/'_glim_source_query_natural_b47_20261001'
s=importlib.util.spec_from_file_location('b47_fixed',B/'core.py');c=importlib.util.module_from_spec(s);s.loader.exec_module(c)

def optimize(phi,e):
    keep=phi!=0;f=phi[keep];b=e['b'][keep];t=e['t'][keep]
    def d(v):
        p=b*np.exp(f*v)/(1-b+b*np.exp(f*v));return float(np.sum(f*(t-p)))
    lo=-1.;hi=1.
    if d(lo)<=0:v=lo
    elif d(hi)>=0:v=hi
    else:
        for _ in range(50):
            mid=(lo+hi)/2
            if d(mid)>0:lo=mid
            else:hi=mid
        v=(lo+hi)/2
    ll=float(np.sum(t*f*v-np.log1p(b*np.expm1(f*v))));dv=d(v);upper=(ll+max(dv*(-1-v),dv*(1-v),0))/math.log(2)+1e-6
    return v,ll/math.log(2),upper,dv

def main():
    lock=json.loads((H/'LOCK.json').read_text());assert all(c.old.old.sha(Path(e['path']))==e['sha256'] for e in lock['files']);prev=json.loads((B/'RESULT.json').read_text());sc=prev['scans']['TRUE'];fit=np.load(B/sc['archive'],allow_pickle=False);data,words,meta=c.old.old.dataset();assert meta==prev['metadata'];prefixes=c.prefix_strings(data,meta);assert prefixes==json.loads((B/'PREFIXES.json').read_text());old=json.loads((ROOT/'_glim_joint_forks_b42_20261001/RESULT.json').read_text());rows=np.flatnonzero(np.isin(data['doc'],old['inner_select_doc_indices']));rows=rows[data['q'][rows]>=0]
    ar=np.load(ROOT/'_glim_joint_forks_b42_20261001/TABLES_INNER.npz',allow_pickle=False);tables={}
    for n in ('U','c1','c2','u','RECENT'):
        t=c.old.old.Table.__new__(c.old.old.Table)
        for k in ('address','total','key','count'):setattr(t,k,ar[n+'_'+k])
        tables[n]=t
    parent=c.old.PrefixParent(tables,c.old.codec_load());V=c.old.relations(data,rows,parent,prev['output_pool']);view=c.views(data,rows,words,prefixes,c.old.old.codebooks(),'TRUE');M=sc['candidate_count'];Q=len(V['info']);pairs=c.subsets(Q);G=np.full((M,Q),np.nan);K=G.copy();U=G.copy();coeff=G.copy();ll=G.copy();tangent=G.copy();deriv=G.copy();phi_table=np.array([1,-1,-1,1,0]);curvature=[]
    for e in V['info']:
        b=e['b'];p0=b/math.e/(1-b+b/math.e);p1=b*math.e/(1-b+b*math.e);curvature.append(np.minimum(p0*(1-p0),p1*(1-p1)))
    for ci,predicate in enumerate(sc['predicates']):
        group=c.groups('TRUE',predicate,view)
        for j in np.flatnonzero(fit['eligible'][ci]):
            e=V['info'][j];phi=phi_table[group[e['rows']]];G[ci,j]=np.sum(phi*(e['t']-e['b']));K[ci,j]=np.sum(phi**2*curvature[j]);v=float(np.clip(G[ci,j]/K[ci,j],-1,1)) if K[ci,j]>0 else float(np.sign(G[ci,j]));U[ci,j]=(G[ci,j]*v-.5*K[ci,j]*v*v)/math.log(2)+1e-6
            f=fit['theta'][ci,0,j];fixed=float(np.sum(e['t']*phi*f-np.log1p(e['b']*np.expm1(phi*f)))/math.log(2));assert abs(fixed-fit['gain'][ci,j])<1e-6
    upper=np.full_like(fit['score'],np.nan);opened=[];needed=set()
    for ci in range(M):
        for si,js in enumerate(pairs):
            if all(fit['eligible'][ci,j] for j in js):
                upper[ci,si]=sum(U[ci,j] for j in js)-c.cost('TRUE',len(js),M,67390,Q)
                if upper[ci,si]>=0:opened.append((ci,si));needed.update((ci,j) for j in js)
    for ci,j in sorted(needed):
        e=V['info'][j];phi=phi_table[c.groups('TRUE',sc['predicates'][ci],view)[e['rows']]];coeff[ci,j],ll[ci,j],tangent[ci,j],deriv[ci,j]=optimize(phi,e)
    final=upper.copy();witnesses=[]
    for ci,si in opened:
        js=pairs[si];cost=c.cost('TRUE',len(js),M,67390,Q);final[ci,si]=sum(tangent[ci,j] for j in js)-cost;gain=float(sum(ll[ci,j] for j in js));witnesses.append(dict(candidate_index=ci,predicate=sc['predicates'][ci],subset_index=si,queries=list(js),oracle_gain_bits=gain,cost_bits=cost,oracle_score_bits=gain-cost,tangent_net_upper_bits=float(final[ci,si]),coefficients=[float(coeff[ci,j]) for j in js]))
    positives=[w for w in witnesses if w['oracle_score_bits']>1e-9];status='SELECT_ORACLE_CAPACITY_REMAINS' if positives else 'FIXED_OPERATOR_COST_CEILING' if np.nanmax(final)<0 else 'NUMERIC_BOUND_UNRESOLVED';np.savez(H/'BOUNDS.npz',G=G,K=K,U=U,coefficient=coeff,oracle_ll=ll,tangent=tangent,derivative=deriv,initial_upper=upper,final_upper=final)
    result=dict(status=status,eligible_rules=int(np.isfinite(upper).sum()),eligible_forks=int(fit['eligible'].sum()),opened_rules=len(opened),optimized_forks=len(needed),initial_net_upper_max=float(np.nanmax(upper)),final_net_upper_max=float(np.nanmax(final)),oracle_positive_rules=len(positives),witnesses=witnesses,best_open_oracle=sorted(witnesses,key=lambda w:(-w['oracle_score_bits'],w['candidate_index'],w['subset_index']))[:8],bounds_sha256=c.old.old.sha(H/'BOUNDS.npz'),original_B47_result_sha256=c.old.old.sha(B/'RESULT.json'),original_B47_scan_sha256=c.old.old.sha(B/sc['archive']),claim='Answer-informed SELECT oracle, unchanged fixed signed operator; no learned success, new model, BPC, ownership or full-family exact maximum claim.')
    (H/'RESULT.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='witnesses'}))
if __name__=='__main__':main()
