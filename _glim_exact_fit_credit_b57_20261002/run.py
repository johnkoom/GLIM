import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,json,math
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;R=H.parent
s=importlib.util.spec_from_file_location('b56_fixed',R/'_glim_field_substitution_learning_b56_20261001/core.py');c=importlib.util.module_from_spec(s);s.loader.exec_module(c);o=c.o

def derivative(b,t,f,v):return float(np.sum(f*(t-b*np.exp(f*v)/(1-b+b*np.exp(f*v)))))-v
def exact(b,t,f):
    lo=-1.;hi=1.
    if derivative(b,t,f,lo)<=0:return lo
    if derivative(b,t,f,hi)>=0:return hi
    for _ in range(50):
        m=(lo+hi)/2
        if derivative(b,t,f,m)>0:lo=m
        else:hi=m
    return (lo+hi)/2
def objective(b,t,f,v):return c.law.scalar(b,t,f,v)*math.log(2)-v*v/2

def main():
    lock=json.loads((H/'LOCK.json').read_text());assert all(o.sha(Path(e['path']))==e['sha256'] for e in lock['files']);B=R/'_glim_field_substitution_learning_b56_20261001';old=json.loads((B/'RESULT.json').read_text());assert json.loads((B/'AUDIT.json').read_text())['result_sha256']==o.sha(B/'RESULT.json');input_=json.loads((R/'_glim_field_substitution_input_b55_20261001/RESULT.json').read_text());prior=json.loads((R/'_glim_joint_forks_b42_20261001/RESULT.json').read_text());data,words,meta=o.dataset();assert meta==old['metadata'];tr=np.flatnonzero(np.isin(data['doc'],prior['inner_fit_doc_indices']));vr=np.flatnonzero(np.isin(data['doc'],prior['inner_select_doc_indices']));ta=tr[data['q'][tr]>=0];va=vr[data['q'][vr]>=0];arc=np.load(R/'_glim_joint_forks_b42_20261001/TABLES_INNER.npz',allow_pickle=False);tables={}
    for name in ('U','c1','c2','u','RECENT','PAIR'):
        table=o.Table.__new__(o.Table)
        for k in ('address','total','key','count'):setattr(table,k,arc[name+'_'+k])
        tables[name]=table
    codec=c.old.Codec(o.codebooks()['TRUE']);eligible=[e for e in input_['programs'][0]['entries'] if e['support']['eligible']];records=[]
    for e in eligible:
        E=c.event(data,ta,codec,e['program'],tables);V=c.event(data,va,codec,e['program'],tables)
        for parent in ('BASE','RECENT','PAIR'):
            for kind in ('ROOT','TRUE'):
                root=kind=='ROOT';original=next(x for x in old['entries'] if x['index']==e['index'] and x['parent']==parent and x['kind']==kind);b,t,f,d=c.group(E,parent,root);v=exact(b,t,f);v0=original['v'];j0=objective(b,t,f,v0);j=objective(b,t,f,v);assert j-j0>=-1e-7;der=derivative(b,t,f,v);assert abs(der)<1e-7 if -1<v<1 else der<=0 if v==-1 else der>=0;bv,tv,fv,dv=c.group(V,parent,root);gain=c.law.scalar(bv,tv,fv,v);oldgain=c.law.scalar(bv,tv,fv,v0);assert abs(oldgain-original['select_gain_bits'])<1e-8;records.append(dict(index=e['index'],program=e['program'],parent=parent,kind=kind,original_v=v0,exact_v=v,coefficient_difference=v-v0,fit_penalized_objective_old_nats=j0,fit_penalized_objective_exact_nats=j,fit_objective_improvement_nats=j-j0,fit_derivative_at_exact=der,original_select_gain_bits=oldgain,exact_select_gain_bits=gain,select_gain_difference_bits=gain-oldgain,exact_net_bits=gain-c.cost()))
    summaries={}
    for parent in ('BASE','RECENT','PAIR'):
        summaries[parent]={};bestroot=max(e['exact_select_gain_bits'] for e in records if e['parent']==parent and e['kind']=='ROOT')
        for kind in ('ROOT','TRUE'):
            es=[e for e in records if e['parent']==parent and e['kind']==kind];best=max(es,key=lambda e:e['exact_select_gain_bits']);selected=best['exact_net_bits']>1e-9 and (kind=='ROOT' or best['exact_select_gain_bits']-bestroot>1e-9);summaries[parent][kind]=dict(best_index=best['index'],best_gain_bits=best['exact_select_gain_bits'],cost_bits=c.cost(),best_net_bits=best['exact_net_bits'],cost_positive_count=sum(e['exact_net_bits']>1e-9 for e in es),beats_best_ROOT_bits=best['exact_select_gain_bits']-bestroot,diagnostic_selected_index=best['index'] if selected else None,max_abs_coefficient_difference=max(abs(e['coefficient_difference']) for e in es),max_fit_objective_improvement_nats=max(e['fit_objective_improvement_nats'] for e in es))
    status='EXACT_FIT_COEFFICIENT_SIGNAL' if summaries['RECENT']['TRUE']['diagnostic_selected_index'] is not None else 'ONE_STEP_APPROXIMATION_NOT_SUFFICIENT_EXPLANATION';result=dict(status=status,entries=records,summaries=summaries,metadata=meta,original_B56_result_sha256=o.sha(B/'RESULT.json'),original_B56_audit_sha256=o.sha(B/'AUDIT.json'),fit_whole=len(tr),fit_active=len(ta),select_whole=len(vr),select_active=len(va),costs=dict(exact_coefficient_count=len(records),coefficient_array_payload_bytes=len(records)*8,parent_arrays_bytes=sum(getattr(t,k).nbytes for t in tables.values() for k in ('address','total','key','count'))),claim='Same-prior exactFITobjective diagnostic on exposedSELECT; no independentquality/adoption/wholegoal/self-parentcausalproof.')
    (H/'RESULT.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:result[k] for k in ('status','summaries','costs')}))
if __name__=='__main__':main()
