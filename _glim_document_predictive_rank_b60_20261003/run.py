import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json
from pathlib import Path
import numpy as np
import core as c
H=Path(__file__).resolve().parent;R=H.parent;o=c.o

def main():
    lock=json.loads((H/'LOCK.json').read_text());assert all(o.sha(Path(e['path']))==e['sha256'] for e in lock['files']);oldpath=R/'_glim_prequential_field_credit_b58_20261002';old=json.loads((oldpath/'RESULT.json').read_text());assert json.loads((oldpath/'AUDIT.json').read_text())['result_sha256']==o.sha(oldpath/'RESULT.json');source=json.loads((R/'_glim_field_substitution_input_b55_20261001/RESULT.json').read_text());eligible=[e for e in source['programs'][0]['entries'] if e['support']['eligible']];prior=json.loads((R/'_glim_joint_forks_b42_20261001/RESULT.json').read_text());data,words,meta=o.dataset();assert meta==old['metadata'];tr=np.flatnonzero(np.isin(data['doc'],prior['inner_fit_doc_indices']));ta=tr[data['q'][tr]>=0];docorder=np.unique(data['doc'][tr]);assert len(docorder)==51;archive=np.load(oldpath/'PROBABILITIES.npz',allow_pickle=False);assert o.sha(oldpath/'PROBABILITIES.npz')==old['probabilities_sha256'];query=archive['query'];probs={par:archive['PRE_'+par] for par in c.prev.PARENTS};codec=c.prev.c.old.Codec(o.codebooks()['TRUE']);events=c.prev.events(data,ta,codec,eligible);original={(e['parent'],e['kind'],e['index']):e for e in old['entries'] if e['protocol']=='PRE'};records=[]
    for e in events:
        assert np.all(e['doc'][1:]>=e['doc'][:-1])
        for par in c.prev.PARENTS:
            b,z=c.prev.condition(query,probs,e,par)
            for kind in ('ROOT','TRUE'):
                f=np.ones(len(e['t'])) if kind=='ROOT' else e['phi'];traces=c.trace(b,z,e['t'],f,e['doc'],docorder);orig=original[par,kind,e['index']];assert traces['N']==orig['N'];assert abs(traces['documents'][0]['predictive_gain_bits'])<1e-9;records.append(dict(index=e['index'],program=e['program'],parent=par,kind=kind,original_fit_objective_nats=orig['fit_objective_nats'],original_exact_v=orig['v'],**traces))
    picks=c.selection(records);(H/'RANK_SELECTION.json').write_text(json.dumps(picks,indent=2));selectionhash=o.sha(H/'RANK_SELECTION.json')
    # Ranking is finished and persisted before immutable reference outcome fields are attached.
    for e in records:e['reference_select_gain_bits']=original[e['parent'],e['kind'],e['index']]['select_gain_bits']
    evaluation=c.evaluate(records,picks);primary=evaluation['RECENT']['TRUE'];rho=primary['PREDICTIVE']['spearman']>primary['FIT']['spearman'];pool=primary['PREDICTIVE']['mean_reference_gain_bits']>primary['FIT']['mean_reference_gain_bits'];out=dict(status='LIMITED_CAUSAL_RANK_DIRECTION' if rho and pool else 'NO_CAUSAL_RANK_GAIN_IN_SCOPE',criteria=dict(RECENT_TRUE_correlation_improves=bool(rho),RECENT_TRUE_top4_perfield_mean_improves=bool(pool)),entries=records,selection_sha256=selectionhash,evaluation=evaluation,document_order=docorder.astype(int).tolist(),metadata=meta,fit_whole=len(tr),fit_active=len(ta),original_B58_result_sha256=o.sha(oldpath/'RESULT.json'),original_B58_audit_sha256=o.sha(oldpath/'AUDIT.json'),original_B59_result_sha256=o.sha(R/'_glim_joint_field_graph_b59_20261002/RESULT.json'),reused_probability_archive_sha256=o.sha(oldpath/'PROBABILITIES.npz'),costs=dict(state_payload_bytes=len(records)*3*8,query_payload_bytes=query.nbytes,reused_PRE_probability_payload_bytes=sum(p.nbytes for p in probs.values()),document_traces=len(records)*len(docorder),selection_file_bytes=(H/'RANK_SELECTION.json').stat().st_size,reused_archive_file_bytes=(oldpath/'PROBABILITIES.npz').stat().st_size),claim='Fixed candidate predictive rank diagnostic on exposedFIT/SELECT references; no new model adoption, joint fits, independentquality, bitcostpass or GLIMownership.');(H/'RESULT.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:out[k] for k in ('status','criteria','evaluation','costs')}))
if __name__=='__main__':main()
