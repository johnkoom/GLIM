import os
for n in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[n]='1'
from pathlib import Path
import json,hashlib,time
import numpy as np
from threadpoolctl import threadpool_info
h=Path(__file__).resolve().parent;start=time.perf_counter();load=lambda p:json.loads(p.read_text(encoding='utf8'))
def sha(p):
    a=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):a.update(b)
    return a.hexdigest()
for e in load(h/'SUPPORT_LOCK.json')['files']:assert sha(Path(e['path']))==e['sha256']
assert load(h/'AUDIT.json')['status']=='PASS_FIT_MATCHED_CREDIT_SCOPE'
assert all(t['num_threads']==1 for t in threadpool_info())
eps=1e-12;out={}
def view(g,c,name,operator=False):
    if operator:g=g.reshape(13,37,56,126).sum(axis=2);c=c.reshape(13,37,56,126).sum(axis=2)
    total=g.sum(axis=0)[:,:125];pos=(g[:,:,:125]>eps).sum(axis=0);neg=(g[:,:,:125]<-eps).sum(axis=0);used=c.sum(axis=0)[:,:125]>0
    qp=(total>eps)&(pos>=3);qn=(total<-eps)&(neg>=3);unitg=g[:,:,:125].sum(axis=2);nullg=g[:,:,125].sum(axis=0)
    rows=[]
    for i in range(g.shape[1]):
        rows.append(dict(unit=i,positive_state_cells_3docs=int(qp[i].sum()),negative_state_cells_3docs=int(qn[i].sum()),positive_state_cells_any=int(((total[i]>eps)&used[i]).sum()),negative_state_cells_any=int(((total[i]<-eps)&used[i]).sum()),maximum_positive_docs=int(pos[i].max()),maximum_negative_docs=int(neg[i].max()),pooled_gradient=float(unitg[:,i].sum()),pooled_positive_docs=int((unitg[:,i]>eps).sum()),pooled_negative_docs=int((unitg[:,i]<-eps).sum()),null_gradient=float(nullg[i])))
    out[name]=dict(active_unit_state_cells=int(used.sum()),positive_cells_3docs=int(qp.sum()),negative_cells_3docs=int(qn.sum()),units_with_positive_3docs=int(qp.any(axis=1).sum()),units_with_negative_3docs=int(qn.any(axis=1).sum()),units_with_both_3docs=int((qp.any(axis=1)&qn.any(axis=1)).sum()),maximum_positive_docs=int(pos.max()),maximum_negative_docs=int(neg.max()),negative_cell_docs_histogram={str(j):int(((total<-eps)&used&(neg==j)).sum()) for j in range(14)},unit_global_negative_3docs=int(((unitg.sum(axis=0)<-eps)&((unitg<-eps).sum(axis=0)>=3)).sum()),unit_global_positive_3docs=int(((unitg.sum(axis=0)>eps)&((unitg>eps).sum(axis=0)>=3)).sum()),units=rows)
with np.load(h/'FIT_CREDIT.npz') as z:
    g=z['gradient_by_doc_call_state'];c=z['active_action_row_counts'];view(g,c,'all_roles');view(g,c,'all_operators',True);del g,c
    g=z['gradient_noncopy'];c=z['counts_noncopy'];view(g,c,'noncopy_roles');view(g,c,'noncopy_operators',True)
rev=load(h/'RESULT.json')
for name,field in [('all_roles','reversal_summary'),('noncopy_roles','noncopy_role_reversal_summary'),('all_operators','operator_reversal_summary'),('noncopy_operators','noncopy_operator_reversal_summary')]:assert out[name]['units_with_both_3docs']==rev[field]['role_reversal_calls']
result=dict(status='DESCRIPTIVE_SAVED_FIT_CREDIT_SUPPORT',scope='No new scoring, fit, threshold change or model selection; support description of independently audited arrays. All125 states, NULL separately; not independent causal or generalization evidence.',views=out,internal_seconds=time.perf_counter()-start)
(h/'SUPPORT_SUMMARY.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8');print(json.dumps({n:{k:v for k,v in x.items() if k!='units'} for n,x in out.items()}))
