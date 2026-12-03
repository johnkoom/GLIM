import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,json,math,re
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;R=H.parent;B=R/'_glim_coda_pair_law_b53_20261001'
s=importlib.util.spec_from_file_location('b26_counter',R/'_glim_bit_mask_tree_b26_20261001/audit.py');o=importlib.util.module_from_spec(s);s.loader.exec_module(o)
PAIRS=((ord('은'),ord('는')),(ord('이'),ord('가')),(ord('을'),ord('를')),(ord('과'),ord('와')))
def main():
    lock=json.loads((H/'LOCK.json').read_text());assert all(o.sha(Path(x['path']))==x['sha256'] for x in lock['files']);r=json.loads((H/'RESULT.json').read_text());old=json.loads((B/'RESULT.json').read_text());audit=json.loads((B/'AUDIT.json').read_text());assert audit['status']=='PASS' and audit['result_sha256']==o.sha(B/'RESULT.json')==r['original_B53_result_sha256'];assert o.sha(B/'AUDIT.json')==r['original_B53_audit_sha256'];prev=json.loads((R/'_glim_joint_forks_b42_20261001/RESULT.json').read_text());data,words,meta=o.reconstruct();assert meta==old['metadata'];tr=np.flatnonzero(np.isin(data['doc'],prev['inner_fit_doc_indices']));vr=np.flatnonzero(np.isin(data['doc'],prev['inner_select_doc_indices']));va=vr[data['q'][vr]>=0];position={int(row):j for j,row in enumerate(va)};fitprefix={int(data['u'][row]) for row in tr if data['q'][row]>0 and 0xac00<=data['c1'][row]<=0xd7a3};assert len(fitprefix)==r['fit_valid_prefix_values'];classes={};f={};stringprefix={};docs=[json.loads(x) for x in (R/'_glim_natural_source_b25_20261001/FIT.jsonl').read_text().splitlines()];offset=0;prefix_ids={};fitstrings=set()
    for di,doc in enumerate(docs):
        current=''
        for ch in list('\n'.join(doc['forms']))+[None]:
            row=offset;offset+=1
            if data['q'][row]>0:
                assert re.fullmatch('[가-힣]+',current) and len(current)==data['q'][row] and ord(current[-1])==data['c1'][row];u=int(data['u'][row]);assert u not in prefix_ids or prefix_ids[u]==current;prefix_ids[u]=current;stringprefix[row]=current
                if int(data['doc'][row]) in prev['inner_fit_doc_indices']:fitstrings.add(current)
            if ch is not None:current='' if ch.isspace() else current+ch
    assert offset==len(data['y']);assert {prefix_ids[u] for u in fitprefix}==fitstrings
    for row in vr:
        row=int(row);valid=data['q'][row]>0 and 0xac00<=data['c1'][row]<=0xd7a3
        if not valid:classes[row]='OUTSIDE';f[row]=0
        else:
            bystring=stringprefix[row] in fitstrings;assert bystring==(int(data['u'][row]) in fitprefix);classes[row]='SEEN' if bystring else 'NOVEL';f[row]=1 if (int(data['c1'][row])-0xac00)%28 else -1
    arc=np.load(B/'PROBABILITIES.npz',allow_pickle=False)
    for label in ('SEEN','NOVEL','OUTSIDE'):
        whole=[row for row in vr if classes[int(row)]==label];events=[int(row) for row in whole if f[int(row)] and any(int(data['y'][row]) in p for p in PAIRS)];active=[int(row) for row in whole if row in position];saved=r['parts'][label];counts=[sum(int(data['y'][row]) in p for row in active) if label!='OUTSIDE' else 0 for p in PAIRS];assert saved['whole_symbols']==len(whole) and saved['pair_events']==len(events) and saved['pair_documents']==len({int(data['doc'][row]) for row in events}) and saved['prefix_values']==len({int(data['u'][row]) for row in active});assert saved['coda_event_counts']==[sum(f[row]==v for row in events) for v in (-1,1)];assert saved['pair_counts']==counts
        for parent in ('BASE','RECENT','PAIR'):
            probs=arc[parent+'_select_pairs'];out={}
            for model in ('ROOT_SHARED','TRUE_SHARED'):
                entry=next(e for e in old['entries'] if e['parent']==parent and e['name']==model);v=entry['coefficients'][0];terms=[]
                for row in events:
                    y=int(data['y'][row]);k=next(k for k,p in enumerate(PAIRS) if y in p);a,b=probs[position[row],2*k:2*k+2];theta=v*(1 if model.startswith('ROOT') else f[row]);den=a*math.exp(theta)+b;actual=(a+b)*(a*math.exp(theta) if y==PAIRS[k][0] else b)/den;original=a if y==PAIRS[k][0] else b;terms.append(math.log2(actual/original))
                out[model]=math.fsum(terms);assert abs(out[model]-r['gains'][parent][label][model])<1e-8
            extra=out['TRUE_SHARED']-out['ROOT_SHARED'];assert abs(extra-r['gains'][parent][label]['source_extra_gain_bits'])<1e-8;delta=out['TRUE_SHARED']/len(whole) if whole else 0.;assert abs(delta-r['gains'][parent][label]['delta_bpc'])<1e-12
    for parent in ('BASE','RECENT','PAIR'):
        for model in ('ROOT_SHARED','TRUE_SHARED'):
            gain=next(e for e in old['entries'] if e['parent']==parent and e['name']==model)['select_gain_bits'];assert abs(sum(r['gains'][parent][label][model] for label in ('SEEN','NOVEL','OUTSIDE'))-gain)<1e-8
    n=r['parts']['NOVEL'];support=n['pair_events']>=100 and n['pair_documents']>=6 and min(n['coda_event_counts'])>=32 and sum(v>=10 for v in n['pair_counts'])>=2;positive=all(r['gains'][p]['NOVEL']['TRUE_SHARED']>0 and r['gains'][p]['NOVEL']['source_extra_gain_bits']>0 for p in ('RECENT','PAIR'));assert r['novel_support']==support and r['novel_signs']==positive;status='NEW_PREFIX_RAW_SIGNAL' if support and positive else 'NO_NEW_PREFIX_GAIN' if support else 'INCONCLUSIVE_SAMPLE';assert status==r['status'];result=dict(status='PASS',raw_string_novelty_matches_independent_intern_IDs=True,all_three_partitions_and_six_laws=True,whole_B53_gain_additivity=True,all_coefficients_parents_costs_unchanged=True,no_new_training_or_cost_waiver=True,result_sha256=o.sha(H/'RESULT.json'));(H/'AUDIT.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
if __name__=='__main__':main()
