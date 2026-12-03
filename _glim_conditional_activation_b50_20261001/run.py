import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,json,math
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent;B=ROOT/'_glim_source_query_natural_b47_20261001'
s=importlib.util.spec_from_file_location('b47_fixed',B/'core.py');c=importlib.util.module_from_spec(s);s.loader.exec_module(c)

def optimize(b,t):
    def derivative(v):
        p=b*math.exp(v)/(1-b+b*math.exp(v));return float(np.sum(t-p))
    lo=-1.;hi=1.
    if derivative(lo)<=0:v=lo
    elif derivative(hi)>=0:v=hi
    else:
        for _ in range(50):
            mid=(lo+hi)/2
            if derivative(mid)>0:lo=mid
            else:hi=mid
        v=(lo+hi)/2
    L=float(np.sum(t*v-np.log1p(b*math.expm1(v))))/math.log(2);d=derivative(v);upper=L+max(d*(-1-v),d*(1-v),0)/math.log(2)+1e-6;return v,L,upper,d

def main():
    lock=json.loads((H/'LOCK.json').read_text());assert all(c.old.old.sha(Path(e['path']))==e['sha256'] for e in lock['files']);prev=json.loads((B/'RESULT.json').read_text());scan=prev['scans']['TRUE'];fit=np.load(B/scan['archive'],allow_pickle=False);data,words,meta=c.old.old.dataset();assert meta==prev['metadata'];prefixes=c.prefix_strings(data,meta);assert prefixes==json.loads((B/'PREFIXES.json').read_text());old=json.loads((ROOT/'_glim_joint_forks_b42_20261001/RESULT.json').read_text());rows=np.flatnonzero(np.isin(data['doc'],old['inner_select_doc_indices']));rows=rows[data['q'][rows]>=0]
    ar=np.load(ROOT/'_glim_joint_forks_b42_20261001/TABLES_INNER.npz',allow_pickle=False);tables={}
    for n in ('U','c1','c2','u','RECENT'):
        t=c.old.old.Table.__new__(c.old.old.Table)
        for k in ('address','total','key','count'):setattr(t,k,ar[n+'_'+k])
        tables[n]=t
    parent=c.old.PrefixParent(tables,c.old.codec_load());V=c.old.relations(data,rows,parent,prev['output_pool']);view=c.views(data,rows,words,prefixes,c.old.old.codebooks(),'TRUE');M=scan['candidate_count'];Q=len(V['info']);pairs=c.subsets(Q);eligible=np.all(fit['N'][:,:4,:]>=512,axis=1);assert np.all(~eligible|fit['eligible']);vfit=np.clip(fit['G'][:,:4,:]/(fit['H'][:,:4,:]+1),-1,1);shape=(M,4,Q);N=np.zeros(shape,dtype=np.int64);G=np.full(shape,np.nan);K=G.copy();U=G.copy();learned=G.copy();coeff=G.copy();oracle=G.copy();tangent=G.copy();deriv=G.copy();curvature=[]
    for e in V['info']:
        b=e['b'];p0=b/math.e/(1-b+b/math.e);p1=b*math.e/(1-b+b*math.e);curvature.append(np.minimum(p0*(1-p0),p1*(1-p1)))
    for ci,predicate in enumerate(scan['predicates']):
        group=c.groups('TRUE',predicate,view)
        for j in np.flatnonzero(eligible[ci]):
            e=V['info'][j];g=group[e['rows']]
            for cell in range(4):
                keep=g==cell;b=e['b'][keep];t=e['t'][keep];N[ci,cell,j]=len(b);G[ci,cell,j]=np.sum(t-b);K[ci,cell,j]=np.sum(curvature[j][keep]);point=float(np.clip(G[ci,cell,j]/K[ci,cell,j],-1,1)) if K[ci,cell,j]>0 else float(np.sign(G[ci,cell,j]));U[ci,cell,j]=(G[ci,cell,j]*point-.5*K[ci,cell,j]*point*point)/math.log(2)+1e-6;v=float(vfit[ci,cell,j]);learned[ci,cell,j]=np.sum(t*v-np.log1p(b*math.expm1(v)))/math.log(2)
    score=np.full((M,4,len(pairs)),np.nan);upper=score.copy();opened=[];needed=set()
    for ci in range(M):
        for si,js in enumerate(pairs):
            if all(eligible[ci,j] for j in js):
                cost=c.cost('TRUE',len(js),4*M,67390,Q)
                for cell in range(4):
                    score[ci,cell,si]=sum(learned[ci,cell,j] for j in js)-cost;upper[ci,cell,si]=sum(U[ci,cell,j] for j in js)-cost
                    if upper[ci,cell,si]>=0:opened.append((ci,cell,si));needed.update((ci,cell,j) for j in js)
    for ci,cell,j in sorted(needed):
        e=V['info'][j];keep=c.groups('TRUE',scan['predicates'][ci],view)[e['rows']]==cell;coeff[ci,cell,j],oracle[ci,cell,j],tangent[ci,cell,j],deriv[ci,cell,j]=optimize(e['b'][keep],e['t'][keep])
    final=upper.copy();witness=[]
    for ci,cell,si in opened:
        js=pairs[si];cost=c.cost('TRUE',len(js),4*M,67390,Q);gain=sum(oracle[ci,cell,j] for j in js);final[ci,cell,si]=sum(tangent[ci,cell,j] for j in js)-cost;witness.append(dict(candidate_index=ci,predicate=scan['predicates'][ci],cell=cell,subset_index=si,queries=list(js),oracle_gain_bits=float(gain),cost_bits=cost,oracle_score_bits=float(gain-cost),tangent_net_upper_bits=float(final[ci,cell,si]),coefficients=[float(coeff[ci,cell,j]) for j in js]))
    best=None
    if np.any(np.isfinite(score)):
        ci,cell,si=map(int,np.unravel_index(np.nanargmax(score),score.shape));js=pairs[si];cost=c.cost('TRUE',len(js),4*M,67390,Q);best=dict(candidate_index=ci,predicate=scan['predicates'][ci],cell=cell,subset_index=si,queries=list(js),fit_gain_bits=float(sum(learned[ci,cell,j] for j in js)),cost_bits=cost,fit_score_bits=float(score[ci,cell,si]),fit_coefficients=[float(vfit[ci,cell,j]) for j in js])
    learned_positive=int(np.sum(score>1e-9));oracle_positive=sum(w['oracle_score_bits']>1e-9 for w in witness);status='FIT_CONDITIONAL_SIGNAL_EXPLORATORY' if learned_positive else 'ORACLE_ONLY_CAPACITY_REMAINS' if oracle_positive else 'FIXED_ACTIVATION_COST_CEILING' if np.nanmax(final)<0 else 'NUMERIC_BOUND_UNRESOLVED';np.savez(H/'DIAGNOSTIC.npz',eligible=eligible,fit_coefficient=vfit,select_N=N,G=G,K=K,U=U,fit_gain=learned,oracle_coefficient=coeff,oracle_ll=oracle,tangent=tangent,derivative=deriv,fit_score=score,initial_upper=upper,final_upper=final)
    result=dict(status=status,predicate_count=M*4,eligible_forks=int(eligible.sum()),eligible_single_rules=int(np.isfinite(score[:,:,:Q]).sum()),eligible_joint_rules=int(np.isfinite(score[:,:,Q:]).sum()),eligible_rules=int(np.isfinite(score).sum()),FIT_positive_rules=learned_positive,oracle_positive_rules=int(oracle_positive),opened_rules=len(opened),optimized_cell_forks=len(needed),best_FIT_rule=best,initial_net_upper_max=float(np.nanmax(upper)),final_net_upper_max=float(np.nanmax(final)),oracle_witnesses=witness,best_open_oracle=sorted(witness,key=lambda w:(-w['oracle_score_bits'],w['candidate_index'],w['cell'],w['subset_index']))[:8],diagnostic_sha256=c.old.old.sha(H/'DIAGNOSTIC.npz'),original_B47_result_sha256=c.old.old.sha(B/'RESULT.json'),original_B47_scan_sha256=c.old.old.sha(B/scan['archive']),claim='TRUE-only conditional on/off residual and oracle-capacity diagnostic. No matched GLIM quality, deployment, CAL/DEV/BPC/efficiency/uniqueness claim.')
    (H/'RESULT.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='oracle_witnesses'}))
if __name__=='__main__':main()
