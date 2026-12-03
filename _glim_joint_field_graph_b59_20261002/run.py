import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json
from pathlib import Path
import numpy as np
import core as c
H=Path(__file__).resolve().parent;R=H.parent;o=c.o

def main():
    lock=json.loads((H/'LOCK.json').read_text());assert all(o.sha(Path(e['path']))==e['sha256'] for e in lock['files']);old=json.loads((R/'_glim_prequential_field_credit_b58_20261002/RESULT.json').read_text());assert json.loads((R/'_glim_prequential_field_credit_b58_20261002/AUDIT.json').read_text())['result_sha256']==o.sha(R/'_glim_prequential_field_credit_b58_20261002/RESULT.json');pools,cases=c.shortlist(old);data,words,meta=o.dataset();assert meta==old['metadata'];prior=json.loads((R/'_glim_joint_forks_b42_20261001/RESULT.json').read_text());tr=np.flatnonzero(np.isin(data['doc'],prior['inner_fit_doc_indices']));vr=np.flatnonzero(np.isin(data['doc'],prior['inner_select_doc_indices']));ta=tr[data['q'][tr]>=0];va=vr[data['q'][vr]>=0];codec=c.c.old.Codec(o.codebooks()['TRUE']);nodes={k:sorted({n for case in cases if case['field']==k for edge in case['edges'] for n in edge}) for k in range(3)};targets={k:c.compile_targets(codec,k,nodes[k]) for k in nodes};F=[c.events(data,ta,codec,case,targets[case['field']]) for case in cases];V=[c.events(data,va,codec,case,targets[case['field']]) for case in cases];query=c.queries(data,tr,F);vquery=c.queries(data,vr,V);probs,hbytes=c.pre_prob(data,tr,query);pararc=np.load(R/'_glim_joint_forks_b42_20261001/TABLES_INNER.npz',allow_pickle=False);tables={}
    for name,alpha in c.prev.LEVELS:
        table=o.Table.__new__(o.Table)
        for k in ('address','total','key','count'):setattr(table,k,pararc[name+'_'+k])
        tables[name]=table
    vp=c.c.point(data,(vquery//np.uint64(o.RADIX)).astype(np.int64),vquery%np.uint64(o.RADIX),tables);saved=dict(query=query,select_query=vquery);records=[]
    for par in c.PARENTS:saved['PRE_'+par]=probs[par];saved['SELECT_'+par]=vp[par]
    for ci,(case,e,vdata) in enumerate(zip(cases,F,V)):
        b=c.condition(query,probs[case['parent']],e);bv=c.condition(vquery,vp[case['parent']],vdata);naive=np.asarray(case['naive_v']);coef,it,kkt=c.learn(b,e,naive);fit,g,h,fitgain=c.stats(b,e,coef);naivefit=c.stats(b,e,naive)[0];assert fit>=naivefit-1e-7;gain=float(c.stats(bv,vdata,coef)[3].sum()/np.log(2));ngain=float(c.stats(bv,vdata,naive)[3].sum()/np.log(2));records.append(dict(case_index=ci,**case,nodes=c.graph(case['edges'])[0],connected=len(c.graph(case['edges'])[0])==3,fit_symbols=len(e['t']),select_symbols=len(vdata['t']),v=coef.tolist(),fit_objective_nats=fit,naive_fit_objective_nats=naivefit,joint_fit_improvement_nats=fit-naivefit,fit_gradient=g.tolist(),fit_KKT=kkt,iterations=it,select_gain_bits=gain,naive_select_gain_bits=ngain,joint_minus_naive_gain_bits=gain-ngain,cost_bits=c.cost(2),net_bits=gain-c.cost(2)))
    checks=[];synthetic=np.arange(1,11173,dtype=float);synthetic/=synthetic.sum();seen=set()
    for case,e in zip(cases,F):
        typ=(case['field'],len(c.graph(case['edges'])[0]));
        if typ in seen:continue
        seen.add(typ);v=np.asarray([.43,-.61]);edges=case['edges']
        for phi in (-1.,0.,1.):
            q=c.read(synthetic,codec,case['field'],edges,v,phi);reverse=c.read(synthetic,codec,case['field'],edges[::-1],v[::-1],phi);assert np.max(np.abs(q-reverse))<1e-15;assert abs(q.sum()-1)<1e-12 and np.all(q>0);key='READ_'+str(len(checks));saved[key]=q;checks.append(dict(key=key,field=case['field'],edges=edges,v=v.tolist(),phi=phi))
        for edge in edges:
            q=c.read(synthetic,codec,case['field'],[edge],np.asarray([.43]),-1);program=dict(field=case['field'],a=edge[0],b=edge[1]);first,second=codec.pairs(program);reference=c.c.old.read(synthetic,first,second,-.43);assert np.max(np.abs(q-reference))<1e-15
    np.savez(H/'PROBABILITIES.npz',**saved);baseline=old['baseline_whole_select_bpc'];choices=c.choices(records,old['entries'],baseline);out=dict(status='JOINT_FIELD_EXPLORATORY_SIGNAL' if choices['RECENT']['TRUE']['diagnostic_selected'] else 'NO_GAIN_IN_JOINT_FIELD_SCOPE',shortlist=pools,entries=records,choices=choices,checks=checks,metadata=meta,baseline_whole_select_bpc=baseline,original_B58_result_sha256=o.sha(R/'_glim_prequential_field_credit_b58_20261002/RESULT.json'),original_B58_audit_sha256=o.sha(R/'_glim_prequential_field_credit_b58_20261002/AUDIT.json'),probabilities_sha256=o.sha(H/'PROBABILITIES.npz'),fit_whole=len(tr),fit_active=len(ta),select_whole=len(vr),select_active=len(va),costs=dict(single_bits=c.cost(1),joint_bits=c.cost(2),history_payload_bytes=hbytes,query_payload_bytes=query.nbytes+vquery.nbytes,probability_payload_bytes=sum(p.nbytes for p in probs.values())+sum(p.nbytes for p in vp.values()),compiled_targets_bytes=sum(p.nbytes for dic in targets.values() for p in dic.values()),coefficient_payload_bytes=len(records)*16,parent_arrays_bytes=sum(getattr(t,k).nbytes for t in tables.values() for k in ('address','total','key','count')),archive_bytes=(H/'PROBABILITIES.npz').stat().st_size),claim='Limited FIT shortlist joint graph credit, exposedSELECT exploratory score, no adoption/independentquality/ownership/physicalefficiency.');(H/'RESULT.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:out[k] for k in ('status','choices','costs')}))
if __name__=='__main__':main()
