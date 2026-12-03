import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,json,math
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent;B=ROOT/'_glim_source_query_natural_b47_20261001'
s=importlib.util.spec_from_file_location('b47_independent',B/'audit.py');a=importlib.util.module_from_spec(s);s.loader.exec_module(a)

def optimum(f,e):
    b=e['b'];t=e['t'];mask=f!=0;f=f[mask];b=b[mask];t=t[mask];odds=b/(1-b)
    def d(v):
        o=odds*np.exp(f*v);return float(np.sum(f*(t-o/(1+o))))
    if d(-1)<=0:v=-1.
    elif d(1)>=0:v=1.
    else:
        lo=-1.;hi=1.
        for _ in range(60):
            mid=(lo+hi)/2
            if d(mid)>0:lo=mid
            else:hi=mid
        v=(lo+hi)/2
    L=float(np.sum(t*f*v-np.log(1-b+b*np.exp(f*v))))/math.log(2);dv=d(v);up=L+max(dv*(-1-v),dv*(1-v),0)/math.log(2)+1e-6;return v,L,up,dv

def main():
    lock=json.loads((H/'LOCK.json').read_text());assert all(a.sha(Path(e['path']))==e['sha256'] for e in lock['files']);r=json.loads((H/'RESULT.json').read_text());prev=json.loads((B/'RESULT.json').read_text());sc=prev['scans']['TRUE'];arc=np.load(H/'BOUNDS.npz',allow_pickle=False);fit=np.load(B/sc['archive'],allow_pickle=False);assert a.sha(H/'BOUNDS.npz')==r['bounds_sha256'] and a.sha(B/'RESULT.json')==r['original_B47_result_sha256'] and a.sha(B/sc['archive'])==r['original_B47_scan_sha256']
    data,words,meta=a.ref.ref.reconstruct();assert meta==prev['metadata'];queries=a.prefixes(data,meta);assert queries==json.loads((B/'PREFIXES.json').read_text());old=json.loads((ROOT/'_glim_joint_forks_b42_20261001/RESULT.json').read_text());tr=np.flatnonzero(np.isin(data['doc'],old['inner_fit_doc_indices']));vr=np.flatnonzero(np.isin(data['doc'],old['inner_select_doc_indices']));va=vr[data['q'][vr]>=0];codec=np.load(ROOT/'_glim_legal_fork_b34_20261001/CODEC.npz',allow_pickle=False);tables=a.ref.reference.build(data,tr);project=a.ref.projections(tables,codec['nodes'],old['output_pool'],codec['rank']);V=a.ref.relations(data,va,project,codec['nodes'],old['output_pool'],codec['rank']);view=a.view(data,va,words,queries,a.ref.ref.books(),'TRUE');M=len(sc['predicates']);Q=len(V['info']);pairs=[(j,) for j in range(Q)]+list(a.itertools.combinations(range(Q),2));upper=np.full_like(arc['initial_upper'],np.nan);Gs=np.full((M,Q),np.nan);Ks=Gs.copy();Us=Gs.copy();needed=set();opened=[];cached={}
    for ci,p in enumerate(sc['predicates']):
        group=a.labels('TRUE',p,view);equal=(group==0)|(group==3);f=np.where(group==4,0,np.where(equal,1,-1))
        for j in np.flatnonzero(fit['eligible'][ci]):
            e=V['info'][j];phi=f[e['rows']];b=e['b'];o=b/(1-b);minus=o/math.e;plus=o*math.e;k=np.minimum(minus/(1+minus)**2,plus/(1+plus)**2);G=float(np.sum(phi*e['t'])-np.sum(phi*b));K=float(np.sum(k[phi!=0]));point=max(-1,min(1,G/K)) if K>0 else float(np.sign(G));U=(G*point-K*point*point/2)/math.log(2)+1e-6;Gs[ci,j]=G;Ks[ci,j]=K;Us[ci,j]=U
        for si,js in enumerate(pairs):
            if all(fit['eligible'][ci,j] for j in js):
                upper[ci,si]=sum(Us[ci,j] for j in js)-a.penalty('TRUE',len(js),M,67390,Q)
                if upper[ci,si]>=0:opened.append((ci,si));needed.update((ci,j) for j in js)
        for j in range(Q):
            if (ci,j) in needed:
                e=V['info'][j];cached[ci,j]=optimum(f[e['rows']],e)
    for key,actual in (('G',Gs),('K',Ks),('U',Us),('initial_upper',upper)):assert np.allclose(arc[key],actual,atol=1e-6,rtol=0,equal_nan=True),key
    assert len(opened)==r['opened_rules'] and len(needed)==r['optimized_forks'];final=upper.copy();positives=0
    for (ci,si),w in zip(opened,r['witnesses']):
        js=pairs[si];values=[cached[ci,j] for j in js]
        for j,(v,L,U,dv) in zip(js,values):
            for key,val in (('coefficient',v),('oracle_ll',L),('tangent',U),('derivative',dv)):assert abs(arc[key][ci,j]-val)<1e-6
        cost=a.penalty('TRUE',len(js),M,67390,Q);gain=sum(v[1] for v in values);net=sum(v[2] for v in values)-cost;final[ci,si]=net;assert w['candidate_index']==ci and w['subset_index']==si and w['queries']==list(js) and w['predicate']==sc['predicates'][ci];assert abs(w['oracle_gain_bits']-gain)<1e-6 and abs(w['cost_bits']-cost)<1e-10 and abs(w['tangent_net_upper_bits']-net)<1e-6;positives+=w['oracle_score_bits']>1e-9
    assert np.allclose(arc['final_upper'],final,atol=1e-6,rtol=0,equal_nan=True) and positives==r['oracle_positive_rules'];assert r['eligible_rules']==int(np.isfinite(upper).sum())==14772 and r['eligible_forks']==int(fit['eligible'].sum())==2509;status='SELECT_ORACLE_CAPACITY_REMAINS' if positives else 'FIXED_OPERATOR_COST_CEILING' if np.nanmax(final)<0 else 'NUMERIC_BOUND_UNRESOLVED';assert status==r['status'];out=dict(status='PASS',independent_Counter_string_inputs=True,all_quadratic_bounds=True,all_open_oracle_tangent_bounds=True,eligible_rules=14772,optimized_forks=len(needed),oracle_positive_rules=positives,unchanged_B47_result_scan=True,result_sha256=a.sha(H/'RESULT.json'));(H/'AUDIT.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
if __name__=='__main__':main()
