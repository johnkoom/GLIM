import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,json,math
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;R=H.parent
s=importlib.util.spec_from_file_location('b56_independent',R/'_glim_field_substitution_learning_b56_20261001/audit.py');ref=importlib.util.module_from_spec(s);s.loader.exec_module(ref);o=ref.o

def derivative(b,t,f,v):
    exp=np.exp(f*v);p=b*exp/(1-b+b*exp);d=math.fsum(map(float,f*(t-p)))-v;negative_hessian=math.fsum(map(float,f*f*p*(1-p)))+1;return d,negative_hessian
def solve(b,t,f):
    lo=-1.;hi=1.
    if derivative(b,t,f,lo)[0]<=0:return lo
    if derivative(b,t,f,hi)[0]>=0:return hi
    v=0.
    for _ in range(45):
        d,h=derivative(b,t,f,v)
        if abs(d)<1e-10:return v
        if d>0:lo=v
        else:hi=v
        proposed=v+d/h;v=proposed if lo<proposed<hi else (lo+hi)/2
    assert abs(derivative(b,t,f,v)[0])<1e-7;return v
def obj(b,t,f,v):return ref.gain(b,t,f,v)*math.log(2)-v*v/2
def close(a,b,tol=1e-6):assert abs(a-b)<tol,(a,b)

def main():
    lock=json.loads((H/'LOCK.json').read_text());assert all(o.sha(Path(e['path']))==e['sha256'] for e in lock['files']);r=json.loads((H/'RESULT.json').read_text());B=R/'_glim_field_substitution_learning_b56_20261001';old=json.loads((B/'RESULT.json').read_text());assert r['original_B56_result_sha256']==o.sha(B/'RESULT.json')==json.loads((B/'AUDIT.json').read_text())['result_sha256'];assert r['original_B56_audit_sha256']==o.sha(B/'AUDIT.json');data,words,meta=o.reconstruct();assert meta==r['metadata'];prior=json.loads((R/'_glim_joint_forks_b42_20261001/RESULT.json').read_text());input_=json.loads((R/'_glim_field_substitution_input_b55_20261001/RESULT.json').read_text());eligible=[e for e in input_['programs'][0]['entries'] if e['support']['eligible']];tr=np.flatnonzero(np.isin(data['doc'],prior['inner_fit_doc_indices']));vr=np.flatnonzero(np.isin(data['doc'],prior['inner_select_doc_indices']));ta=tr[data['q'][tr]>=0];va=vr[data['q'][vr]>=0];assert [len(tr),len(ta),len(vr),len(va)]==[r[k] for k in ('fit_whole','fit_active','select_whole','select_active')];tables=ref.ref.build(data,tr);par=np.load(R/'_glim_joint_forks_b42_20261001/TABLES_INNER.npz',allow_pickle=False)
    for name,(counts,totals) in tables.items():o.verify_table(counts,par,name)
    maxvdiff=0.;total=0
    for e in eligible:
        E=ref.event(data,ta,e['program'],tables);V=ref.event(data,va,e['program'],tables)
        for parent in ('BASE','RECENT','PAIR'):
            for kind in ('ROOT','TRUE'):
                saved=next(x for x in r['entries'] if x['index']==e['index'] and x['parent']==parent and x['kind']==kind);original=next(x for x in old['entries'] if x['index']==e['index'] and x['parent']==parent and x['kind']==kind);assert saved['program']==e['program'];b,t=E['b'][parent],E['t'];f=np.ones(len(t)) if kind=='ROOT' else E['phi'];v=solve(b,t,f);v0=original['v'];maxvdiff=max(maxvdiff,abs(v-saved['exact_v']));close(v,saved['exact_v'],1e-10);close(v0,saved['original_v'],1e-12);close(v-v0,saved['coefficient_difference'],1e-10);j0=obj(b,t,f,v0);j=obj(b,t,f,v);close(j0,saved['fit_penalized_objective_old_nats']);close(j,saved['fit_penalized_objective_exact_nats']);close(j-j0,saved['fit_objective_improvement_nats']);assert j>=j0-1e-7;d=derivative(b,t,f,v)[0];close(d,saved['fit_derivative_at_exact']);assert abs(d)<1e-7 if -1<v<1 else d<=0 if v==-1 else d>=0;bv,tv=V['b'][parent],V['t'];fv=np.ones(len(tv)) if kind=='ROOT' else V['phi'];gain=ref.gain(bv,tv,fv,v);oldgain=ref.gain(bv,tv,fv,v0);close(gain,saved['exact_select_gain_bits']);close(oldgain,saved['original_select_gain_bits']);close(oldgain,original['select_gain_bits']);close(gain-oldgain,saved['select_gain_difference_bits']);cost=1+3+16+2+10+max(math.log2(3)+math.log2(len(ta)),.5*math.log2(len(ta)))+1;close(gain-cost,saved['exact_net_bits']);total+=1
    assert total==len(r['entries'])==822
    for parent in ('BASE','RECENT','PAIR'):
        bestroot=max(e['exact_select_gain_bits'] for e in r['entries'] if e['parent']==parent and e['kind']=='ROOT')
        for kind in ('ROOT','TRUE'):
            es=[e for e in r['entries'] if e['parent']==parent and e['kind']==kind];best=max(es,key=lambda e:e['exact_select_gain_bits']);summ=r['summaries'][parent][kind];assert summ['best_index']==best['index'];close(summ['best_gain_bits'],best['exact_select_gain_bits']);close(summ['best_net_bits'],best['exact_net_bits']);close(summ['beats_best_ROOT_bits'],best['exact_select_gain_bits']-bestroot);assert summ['cost_positive_count']==sum(e['exact_net_bits']>1e-9 for e in es);selected=best['exact_net_bits']>1e-9 and (kind=='ROOT' or best['exact_select_gain_bits']-bestroot>1e-9);assert summ['diagnostic_selected_index']==(best['index'] if selected else None);close(summ['max_abs_coefficient_difference'],max(abs(e['coefficient_difference']) for e in es));close(summ['max_fit_objective_improvement_nats'],max(e['fit_objective_improvement_nats'] for e in es));close(summ['cost_bits'],cost,1e-12)
    status='EXACT_FIT_COEFFICIENT_SIGNAL' if r['summaries']['RECENT']['TRUE']['diagnostic_selected_index'] is not None else 'ONE_STEP_APPROXIMATION_NOT_SUFFICIENT_EXPLANATION';assert r['status']==status;assert r['costs']['exact_coefficient_count']==822 and r['costs']['coefficient_array_payload_bytes']==822*8;assert r['costs']['parent_arrays_bytes']==sum(par[n+'_'+k].nbytes for n in tables for k in ('address','total','key','count'));out=dict(status='PASS',Counter_parent_and_Unicode_pairs=True,all_822_exact_FIT_prior1_optima_KKT_and_gain=True,independent_safeguarded_Newton=True,old_B56_coefficients_results_unchanged=True,all_select_comparisons_and_costs=True,max_exact_coefficient_error=maxvdiff,result_sha256=o.sha(H/'RESULT.json'));(H/'AUDIT.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
if __name__=='__main__':main()
