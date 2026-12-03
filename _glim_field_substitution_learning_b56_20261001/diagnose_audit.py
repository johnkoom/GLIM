"""Bounded replay of first mismatch; inspect cancellation without changing tolerance/model."""
import audit as a
import json
import numpy as np
H=a.H;R=a.R;o=a.o
r=json.loads((H/'RESULT.json').read_text());prior=json.loads((R/'_glim_joint_forks_b42_20261001/RESULT.json').read_text());b55=json.loads((R/'_glim_field_substitution_input_b55_20261001/RESULT.json').read_text());data,words,meta=o.reconstruct();tr=np.flatnonzero(np.isin(data['doc'],prior['inner_fit_doc_indices']));vr=np.flatnonzero(np.isin(data['doc'],prior['inner_select_doc_indices']));ta=tr[data['q'][tr]>=0];va=vr[data['q'][vr]>=0];tables=a.ref.build(data,tr)
for source in (e for e in b55['programs'][0]['entries'] if e['support']['eligible']):
    V=a.event(data,va,source['program'],tables)
    for parent in ('BASE','RECENT','PAIR'):
        for kind in ('ROOT','TRUE'):
            saved=next(e for e in r['entries'] if e['index']==source['index'] and e['parent']==parent and e['kind']==kind);b,t=V['b'][parent],V['t'];f=np.ones(len(t)) if kind=='ROOT' else V['phi'];v=saved['v'];naive=a.gain(b,t,f,v);theta=f*v;den=1-b+b*np.exp(theta);first=b*np.exp(theta)/den;second=(1-b)/den;stable=float(np.sum(np.log2(np.where(t,first/b,second/(1-b)))))
            if abs(naive-saved['select_gain_bits'])>=1e-6:
                bad=np.flatnonzero((t==0)&(b>.999999));proof=dict(index=source['index'],parent=parent,kind=kind,v=v,original_main_gain=saved['select_gain_bits'],naive_subtraction_gain=naive,direct_second_probability_gain=stable,absolute_naive_error=abs(naive-saved['select_gain_bits']),absolute_stable_error=abs(stable-saved['select_gain_bits']),near_one_parent_second_target_count=len(bad),maximum_parent_conditional=float(b.max()),diagnosis='reference 1-posterior subtraction cancellation; compute second class probability directly');assert abs(stable-saved['select_gain_bits'])<1e-6;(H/'AUDIT_ROOT_CAUSE.json').write_text(json.dumps(proof,indent=2));print(json.dumps(proof));raise SystemExit(0)
raise AssertionError('No reproduced mismatch')
