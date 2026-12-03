import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,json,math,itertools
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent;B=ROOT/'_glim_source_query_natural_b47_20261001'
s=importlib.util.spec_from_file_location('b47_independent',B/'audit.py');a=importlib.util.module_from_spec(s);s.loader.exec_module(a)

def optimum(b,t):
    odds=b/(1-b)
    def derivative(v):
        o=odds*math.exp(v);return float(np.sum(t-o/(1+o)))
    if derivative(-1)<=0:v=-1.
    elif derivative(1)>=0:v=1.
    else:
        lo=-1.;hi=1.
        for _ in range(60):
            mid=(lo+hi)/2
            if derivative(mid)>0:lo=mid
            else:hi=mid
        v=(lo+hi)/2
    L=float(np.sum(t*v-np.log(1-b+b*math.exp(v))))/math.log(2);d=derivative(v);U=L+max(d*(-1-v),d*(1-v),0)/math.log(2)+1e-6;return v,L,U,d

def main():
    lock=json.loads((H/'LOCK.json').read_text());assert all(a.sha(Path(e['path']))==e['sha256'] for e in lock['files']);r=json.loads((H/'RESULT.json').read_text());prior=json.loads((B/'RESULT.json').read_text());proof=json.loads((B/'AUDIT.json').read_text());assert proof['status']=='PASS' and proof['result_sha256']==a.sha(B/'RESULT.json');scan=prior['scans']['TRUE'];assert a.sha(B/scan['archive'])==scan['sha256']==r['original_B47_scan_sha256'] and a.sha(B/'RESULT.json')==r['original_B47_result_sha256'];fit=np.load(B/scan['archive'],allow_pickle=False);arc=np.load(H/'DIAGNOSTIC.npz',allow_pickle=False);assert a.sha(H/'DIAGNOSTIC.npz')==r['diagnostic_sha256'];eligible=np.min(fit['N'][:,:4],axis=1)>=512;theta=np.minimum(1,np.maximum(-1,fit['G'][:,:4]/(1+fit['H'][:,:4])));assert np.array_equal(eligible,arc['eligible']) and np.allclose(theta,arc['fit_coefficient'],atol=1e-12,rtol=0)
    data,words,meta=a.ref.ref.reconstruct();assert meta==prior['metadata'];queries=a.prefixes(data,meta);assert queries==json.loads((B/'PREFIXES.json').read_text());old=json.loads((ROOT/'_glim_joint_forks_b42_20261001/RESULT.json').read_text());tr=np.flatnonzero(np.isin(data['doc'],old['inner_fit_doc_indices']));vr=np.flatnonzero(np.isin(data['doc'],old['inner_select_doc_indices']));va=vr[data['q'][vr]>=0];codec=np.load(ROOT/'_glim_legal_fork_b34_20261001/CODEC.npz',allow_pickle=False);tables=a.ref.reference.build(data,tr);project=a.ref.projections(tables,codec['nodes'],old['output_pool'],codec['rank']);V=a.ref.relations(data,va,project,codec['nodes'],old['output_pool'],codec['rank']);view=a.view(data,va,words,queries,a.ref.ref.books(),'TRUE');M=len(scan['predicates']);Q=len(V['info']);pairs=[(j,) for j in range(Q)]+list(itertools.combinations(range(Q),2));upper=np.full_like(arc['initial_upper'],np.nan);scores=upper.copy();Ns=np.zeros_like(arc['select_N']);Gs=np.full_like(arc['G'],np.nan);Ks=Gs.copy();Us=Gs.copy();Ls=Gs.copy();opened=[];needed=set();opt={}
    for ci,p in enumerate(scan['predicates']):
        role,bit,kind=p;S,valid,U,_=view
        for j in np.flatnonzero(eligible[ci]):
            e=V['info'][j];rows=e['rows'];source=S[role][rows,bit];query=U[kind][rows,bit];good=valid[role][rows]
            for cell in range(4):
                keep=good&(source==(cell//2))&(query==(cell%2));b=e['b'][keep];t=e['t'][keep];odds=b/(1-b);minus=odds/math.e;plus=odds*math.e;k=np.minimum(minus/(1+minus)**2,plus/(1+plus)**2);G=float(t.sum()-b.sum());K=float(k.sum());point=max(-1,min(1,G/K)) if K else float(np.sign(G));up=(G*point-K*point*point/2)/math.log(2)+1e-6;v=float(theta[ci,cell,j]);L=float(np.sum(t*v-np.log((1-b)+b*math.exp(v))))/math.log(2);Ns[ci,cell,j]=len(b);Gs[ci,cell,j]=G;Ks[ci,cell,j]=K;Us[ci,cell,j]=up;Ls[ci,cell,j]=L
        for si,js in enumerate(pairs):
            if all(eligible[ci,j] for j in js):
                cost=a.penalty('TRUE',len(js),4*M,67390,Q)
                for cell in range(4):
                    scores[ci,cell,si]=sum(Ls[ci,cell,j] for j in js)-cost;upper[ci,cell,si]=sum(Us[ci,cell,j] for j in js)-cost
                    if upper[ci,cell,si]>=0:opened.append((ci,cell,si));needed.update((ci,cell,j) for j in js)
        for cell in range(4):
            for j in range(Q):
                if (ci,cell,j) in needed:
                    e=V['info'][j];rows=e['rows'];keep=valid[role][rows]&(S[role][rows,bit]==cell//2)&(U[kind][rows,bit]==cell%2);opt[ci,cell,j]=optimum(e['b'][keep],e['t'][keep])
    assert np.array_equal(Ns,arc['select_N'])
    for key,val in (('G',Gs),('K',Ks),('U',Us),('fit_gain',Ls),('fit_score',scores),('initial_upper',upper)):assert np.allclose(arc[key],val,atol=1e-6,rtol=0,equal_nan=True),key
    assert len(opened)==r['opened_rules'] and len(needed)==r['optimized_cell_forks'];final=upper.copy();oracle_positive=0
    for (ci,cell,si),w in zip(opened,r['oracle_witnesses']):
        js=pairs[si];values=[opt[ci,cell,j] for j in js]
        for j,(v,L,U,d) in zip(js,values):
            for key,val in (('oracle_coefficient',v),('oracle_ll',L),('tangent',U),('derivative',d)):assert abs(arc[key][ci,cell,j]-val)<1e-6
        cost=a.penalty('TRUE',len(js),4*M,67390,Q);gain=sum(v[1] for v in values);net=sum(v[2] for v in values)-cost;final[ci,cell,si]=net;assert w['candidate_index']==ci and w['cell']==cell and w['subset_index']==si and w['queries']==list(js) and w['predicate']==scan['predicates'][ci];assert abs(w['oracle_gain_bits']-gain)<1e-6 and abs(w['cost_bits']-cost)<1e-10 and abs(w['tangent_net_upper_bits']-net)<1e-6 and abs(w['oracle_score_bits']-(gain-cost))<1e-6;oracle_positive+=w['oracle_score_bits']>1e-9
    assert np.allclose(arc['final_upper'],final,atol=1e-6,rtol=0,equal_nan=True);assert r['predicate_count']==4*M and r['eligible_forks']==int(eligible.sum());assert r['eligible_single_rules']==int(np.isfinite(scores[:,:,:Q]).sum()) and r['eligible_joint_rules']==int(np.isfinite(scores[:,:,Q:]).sum()) and r['eligible_rules']==int(np.isfinite(scores).sum());learned_positive=int(np.sum(scores>1e-9));assert r['FIT_positive_rules']==learned_positive and r['oracle_positive_rules']==oracle_positive;best=r['best_FIT_rule']
    if best is not None:
        ci,cell,si=best['candidate_index'],best['cell'],best['subset_index'];js=pairs[si];assert best['predicate']==scan['predicates'][ci] and best['queries']==list(js);assert abs(best['fit_score_bits']-scores[ci,cell,si])<1e-6 and abs(best['fit_score_bits']-np.nanmax(scores))<1e-6;assert np.allclose(best['fit_coefficients'],theta[ci,cell,list(js)],atol=1e-12,rtol=0)
    status='FIT_CONDITIONAL_SIGNAL_EXPLORATORY' if learned_positive else 'ORACLE_ONLY_CAPACITY_REMAINS' if oracle_positive else 'FIXED_ACTIVATION_COST_CEILING' if np.nanmax(final)<0 else 'NUMERIC_BOUND_UNRESOLVED';assert r['status']==status;out=dict(status='PASS',bound_original_FIT_stats=True,independent_Counter_parent_string_mask=True,all_four_cases_full_RULE_scores=True,all_bounds_and_oracles=True,eligible_rules=r['eligible_rules'],FIT_positive_rules=learned_positive,oracle_positive_rules=oracle_positive,result_sha256=a.sha(H/'RESULT.json'));(H/'AUDIT.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
if __name__=='__main__':main()
