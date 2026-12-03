import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,json,math
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
H=Path(__file__).resolve().parent;R=H.parent
s=importlib.util.spec_from_file_location('b59_Counter_reference',R/'_glim_joint_field_graph_b59_20261002/audit.py');ref=importlib.util.module_from_spec(s);s.loader.exec_module(ref);o=ref.o
s=importlib.util.spec_from_file_location('b60_under_test',H/'core.py');trial=importlib.util.module_from_spec(s);s.loader.exec_module(trial)
RADIX=1<<21;PARENTS=('BASE','RECENT','PAIR')

def close(a,b,tol=1e-6):assert abs(a-b)<tol,(a,b)
def gain(b,z,t,f,v):
    exp=np.exp(f*v);den=z+b*exp;return math.fsum(map(float,np.log2(np.where(t,exp/den,1/den))))

def reference_trace(b,z,t,f,docs,order,saved):
    G=H=0.;N=0;before=after=0.;maxerr=0.
    for j,d in enumerate(order):
        ix=np.flatnonzero(docs==d);bb,zz,tt,ff=b[ix],z[ix],t[ix],f[ix];dg=math.fsum(float(fi)*(float(zi) if ti else -float(bi)) for bi,zi,ti,fi in zip(bb,zz,tt,ff));dh=math.fsum(float(fi)**2*float(bi)*float(zi) for bi,zi,fi in zip(bb,zz,ff));v=max(-1.,min(1.,G/(H+1)));w=max(-1.,min(1.,(G+dg)/(H+dh+1)));score=gain(bb,zz,tt,ff,v);wrong=gain(bb,zz,tt,ff,w);row=saved['documents'][j];assert row['doc']==int(d) and row['N']==len(ix) and row['past_N']==N
        for name,value in dict(past_G=G,past_H=H,delta_G=dg,delta_H=dh,v_before=v,v_after=w,predictive_gain_bits=score,answer_informed_gain_bits=wrong).items():close(value,row[name]);maxerr=max(maxerr,abs(value-row[name]))
        if j==0:assert v==0. and abs(score)<1e-9
        before+=score;after+=wrong;G+=dg;H+=dh;N+=len(ix)
    for name,value in dict(G=G,H=H,N=N,final_v=max(-1.,min(1.,G/(H+1))),predictive_gain_bits=before,answer_informed_gain_bits=after).items():close(value,saved[name]);maxerr=max(maxerr,abs(value-saved[name]))
    assert len(saved['documents'])==len(order)==51;return maxerr

def main():
    lock=json.loads((H/'LOCK.json').read_text());assert all(o.sha(Path(e['path']))==e['sha256'] for e in lock['files']);r=json.loads((H/'RESULT.json').read_text());picks=json.loads((H/'RANK_SELECTION.json').read_text());assert o.sha(H/'RANK_SELECTION.json')==r['selection_sha256'];oldpath=R/'_glim_prequential_field_credit_b58_20261002';old=json.loads((oldpath/'RESULT.json').read_text());assert o.sha(oldpath/'RESULT.json')==r['original_B58_result_sha256']==json.loads((oldpath/'AUDIT.json').read_text())['result_sha256'];assert o.sha(oldpath/'AUDIT.json')==r['original_B58_audit_sha256'];assert o.sha(oldpath/'PROBABILITIES.npz')==r['reused_probability_archive_sha256']==old['probabilities_sha256'];assert o.sha(R/'_glim_joint_field_graph_b59_20261002/RESULT.json')==r['original_B59_result_sha256'];data,words,meta=o.reconstruct();assert meta==r['metadata'];prior=json.loads((R/'_glim_joint_forks_b42_20261001/RESULT.json').read_text());source=json.loads((R/'_glim_field_substitution_input_b55_20261001/RESULT.json').read_text());eligible=[e for e in source['programs'][0]['entries'] if e['support']['eligible']];assert len(eligible)==137;tr=np.flatnonzero(np.isin(data['doc'],prior['inner_fit_doc_indices']));ta=tr[data['q'][tr]>=0];assert [len(tr),len(ta)]==[r['fit_whole'],r['fit_active']];order=np.unique(data['doc'][tr]);assert order.astype(int).tolist()==r['document_order'];evs=ref.ref.make_events(data,ta,eligible);q=ref.ref.make_query(data,tr,evs);archive=np.load(oldpath/'PROBABILITIES.npz',allow_pickle=False);assert np.array_equal(q,archive['query']);probs,tables=ref.replay(data,tr,q);parentarc=np.load(R/'_glim_joint_forks_b42_20261001/TABLES_INNER.npz',allow_pickle=False)
    for name,(counts,totals) in tables.items():o.verify_table(counts,parentarc,name)
    maxprob=0.
    for par in PARENTS:
        err=float(np.max(np.abs(probs[par]-archive['PRE_'+par])));maxprob=max(maxprob,err);assert err<1e-14
    records={(e['parent'],e['kind'],e['index']):e for e in r['entries']};original={(e['parent'],e['kind'],e['index']):e for e in old['entries'] if e['protocol']=='PRE'};assert len(records)==len(r['entries'])==822;maxerr=0.;invariance=[];tested=set();total=0
    for e in evs:
        aa=np.searchsorted(q,e['rows'].astype(np.uint64)*np.uint64(RADIX)+e['first']);bb=np.searchsorted(q,e['rows'].astype(np.uint64)*np.uint64(RADIX)+e['second']);assert np.array_equal(q[aa],e['rows'].astype(np.uint64)*np.uint64(RADIX)+e['first']);assert np.array_equal(q[bb],e['rows'].astype(np.uint64)*np.uint64(RADIX)+e['second']);docs=data['doc'][e['rows']]
        for par in PARENTS:
            p,z_=probs[par][aa],probs[par][bb];b,z=p/(p+z_),z_/(p+z_)
            for kind in ('ROOT','TRUE'):
                key=(par,kind,e['index']);saved=records[key];orig=original[key];assert saved['program']==e['program'];close(orig['fit_objective_nats'],saved['original_fit_objective_nats'],1e-12);close(orig['v'],saved['original_exact_v'],1e-12);close(orig['select_gain_bits'],saved['reference_select_gain_bits'],1e-12);f=np.ones(len(e['t'])) if kind=='ROOT' else e['phi'];maxerr=max(maxerr,reference_trace(b,z,e['t'],f,docs,order,saved));assert saved['N']==orig['N'];total+=1;witness=(par,kind,e['program']['field'])
                if witness not in tested:
                    tested.add(witness);changed=e['t'].copy();cut=order[len(order)//2];changed[docs>cut]=1-changed[docs>cut];assert np.any(changed!=e['t']);before=trial.trace(b,z,e['t'],f,docs,order);after=trial.trace(b,z,changed,f,docs,order)
                    for j,d in enumerate(order):
                        if d<=cut:assert before['documents'][j]==after['documents'][j]
                    invariance.append(dict(parent=par,kind=kind,field=e['program']['field'],index=e['index'],cut_doc=int(cut)))
    assert total==822 and len(invariance)==18
    expected=[];fields=dict(FIT='original_fit_objective_nats',PREDICTIVE='predictive_gain_bits',AFTER='answer_informed_gain_bits')
    for par in PARENTS:
        for kind in ('ROOT','TRUE'):
            for field in range(3):
                es=[e for e in r['entries'] if e['parent']==par and e['kind']==kind and e['program']['field']==field];sets={name:[e['index'] for e in sorted(es,key=lambda e:(-e[key],e['index']))[:4]] for name,key in fields.items()};expected.append(dict(parent=par,kind=kind,field=field,pools=sets))
    assert picks==expected
    for par in PARENTS:
        for kind in ('ROOT','TRUE'):
            es=[e for e in r['entries'] if e['parent']==par and e['kind']==kind];truth=[e['reference_select_gain_bits'] for e in es];groups=[s for s in picks if s['parent']==par and s['kind']==kind]
            for name,key in fields.items():
                saved=r['evaluation'][par][kind][name];rho=float(spearmanr([e[key] for e in es],truth).statistic);close(rho,saved['spearman'],1e-12);chosen=[i for g in groups for i in g['pools'][name]];assert chosen==saved['chosen_indices'];values=[next(e['reference_select_gain_bits'] for e in es if e['index']==i) for i in chosen];close(math.fsum(values)/len(values),saved['mean_reference_gain_bits']);close(max(values),saved['max_reference_gain_bits']);assert saved['positive_reference_count']==sum(v>0 for v in values)
    primary=r['evaluation']['RECENT']['TRUE'];a=primary['PREDICTIVE']['spearman']>primary['FIT']['spearman'];b=primary['PREDICTIVE']['mean_reference_gain_bits']>primary['FIT']['mean_reference_gain_bits'];assert r['criteria']==dict(RECENT_TRUE_correlation_improves=a,RECENT_TRUE_top4_perfield_mean_improves=b);assert r['status']==('LIMITED_CAUSAL_RANK_DIRECTION' if a and b else 'NO_CAUSAL_RANK_GAIN_IN_SCOPE');costs=r['costs'];assert costs['state_payload_bytes']==822*3*8 and costs['query_payload_bytes']==q.nbytes and costs['reused_PRE_probability_payload_bytes']==sum(p.nbytes for p in probs.values()) and costs['document_traces']==822*51;assert costs['selection_file_bytes']==(H/'RANK_SELECTION.json').stat().st_size and costs['reused_archive_file_bytes']==(oldpath/'PROBABILITIES.npz').stat().st_size;out=dict(status='PASS',all_822_laws_and_41922_before_after_document_traces=True,Counter_PRE_all_queries_and_six_final_tables=True,Unicode_mates_source_and_fsum_credit=True,FIT_only_rank_selection_and_scipy_correlation=True,altered_future_preserves_all_prefix_traces_18_witnesses=invariance,original_models_reference_scores_unchanged=True,storage_counters=True,max_probability_error=maxprob,max_trace_error=maxerr,result_sha256=o.sha(H/'RESULT.json'));(H/'AUDIT.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:out[k] for k in ('status','max_probability_error','max_trace_error','result_sha256')}))
if __name__=='__main__':main()
