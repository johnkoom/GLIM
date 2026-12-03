import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json,math
from pathlib import Path
import numpy as np
import core as c
H=Path(__file__).resolve().parent;R=H.parent;o=c.o

def main():
    lock=json.loads((H/'LOCK.json').read_text());assert all(o.sha(Path(e['path']))==e['sha256'] for e in lock['files']);old=json.loads((R/'_glim_exact_fit_credit_b57_20261002/RESULT.json').read_text());inp=json.loads((R/'_glim_field_substitution_input_b55_20261001/RESULT.json').read_text());eligible=[e for e in inp['programs'][0]['entries'] if e['support']['eligible']];prior=json.loads((R/'_glim_joint_forks_b42_20261001/RESULT.json').read_text());data,words,meta=o.dataset();assert meta==old['metadata'];tr=np.flatnonzero(np.isin(data['doc'],prior['inner_fit_doc_indices']));vr=np.flatnonzero(np.isin(data['doc'],prior['inner_select_doc_indices']));ta=tr[data['q'][tr]>=0];va=vr[data['q'][vr]>=0];codec=c.c.old.Codec(o.codebooks()['TRUE']);evs=c.events(data,ta,codec,eligible);query=c.queries(data,tr,evs);history=c.History(data,tr);probs=history.predict(data,query);arc=np.load(R/'_glim_joint_forks_b42_20261001/TABLES_INNER.npz',allow_pickle=False);tables={}
    for name,alpha in c.LEVELS:
        t=o.Table.__new__(o.Table)
        for k in ('address','total','key','count'):setattr(t,k,arc[name+'_'+k])
        tables[name]=t
    saved={'query':query};records=[]
    for protocol in ('PRE','POST'):
        for parent in c.PARENTS:saved[protocol+'_'+parent]=probs[protocol][parent]
    for e in evs:
        V=c.c.event(data,va,codec,e['program'],tables)
        for protocol in ('PRE','POST'):
            for parent in c.PARENTS:
                b,z=c.condition(query,probs[protocol],e,parent);assert np.all((b>0)&(z>0));t=e['t'];bv=V['b'][parent];tv=V['t']
                for kind in ('ROOT','TRUE'):
                    f=np.ones(len(t)) if kind=='ROOT' else e['phi'];fv=np.ones(len(tv)) if kind=='ROOT' else V['phi'];v=c.exact(b,z,t,f);obj=c.objective(b,z,t,f,v);der=c.derivative(b,z,t,f,v);assert obj>=-1e-7;assert abs(der)<1e-7 if -1<v<1 else der<=0 if v==-1 else der>=0;gain=c.c.law.scalar(bv,tv,fv,v);original=next(x for x in old['entries'] if x['index']==e['index'] and x['parent']==parent and x['kind']==kind);records.append(dict(index=e['index'],program=e['program'],protocol=protocol,parent=parent,kind=kind,v=v,G=float(np.sum(f*np.where(t,z,-b))),H=float(np.sum(f*f*b*z)),N=len(t),fit_objective_nats=obj,fit_derivative=der,select_gain_bits=gain,net_bits=gain-c.c.cost(),static_v=original['exact_v'],static_select_gain_bits=original['exact_select_gain_bits'],gain_minus_static_bits=gain-original['exact_select_gain_bits']))
    np.savez(H/'PROBABILITIES.npz',**saved);sums=c.summaries(records);actual=np.searchsorted(query,tr.astype(np.uint64)*np.uint64(o.RADIX)+data['y'][tr]);teacher={proto:{par:float(-np.log2(probs[proto][par][actual]).mean()) for par in c.PARENTS} for proto in ('PRE','POST')};baseline={name:float(-np.log2(p).mean()) for name,p in o.base_predictions(data,vr,tables).items()};status='PREQUENTIAL_FIELD_EXPLORATORY_SIGNAL' if sums['PRE']['RECENT']['TRUE']['diagnostic_selected_index'] is not None else 'NO_GAIN_IN_PREQUENTIAL_FIELD_SCOPE';out=dict(status=status,entries=records,summaries=sums,fit_whole=len(tr),fit_active=len(ta),select_whole=len(vr),select_active=len(va),metadata=meta,eligible_count=len(eligible),query_count=len(query),probabilities_sha256=o.sha(H/'PROBABILITIES.npz'),original_B57_result_sha256=o.sha(R/'_glim_exact_fit_credit_b57_20261002/RESULT.json'),original_B57_audit_sha256=o.sha(R/'_glim_exact_fit_credit_b57_20261002/AUDIT.json'),original_B56_result_sha256=o.sha(R/'_glim_field_substitution_learning_b56_20261001/RESULT.json'),teacher_fit_diagnostic_bpc=teacher,baseline_whole_select_bpc=baseline,costs=dict(query_payload_bytes=query.nbytes,probability_payload_bytes=sum(p.nbytes for dic in probs.values() for p in dic.values()),history_payload_bytes=history.payload(),coefficient_payload_bytes=len(records)*8,parent_arrays_bytes=sum(getattr(t,k).nbytes for t in tables.values() for k in ('address','total','key','count')),archive_bytes=(H/'PROBABILITIES.npz').stat().st_size),claim='Predict-before-write teacher credit, frozenfullFIT deployment, exposedSELECT diagnostic; POST answer-informed, no adoption/independentquality/GLIM-specific or hardware claim.');(H/'RESULT.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:out[k] for k in ('status','summaries','costs','query_count','teacher_fit_diagnostic_bpc')}))
if __name__=='__main__':main()
