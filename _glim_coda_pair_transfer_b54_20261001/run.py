import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,json,math
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;R=H.parent;B=R/'_glim_coda_pair_law_b53_20261001'
s=importlib.util.spec_from_file_location('b53_fixed',B/'core.py');c=importlib.util.module_from_spec(s);s.loader.exec_module(c);o=c.old
def main():
    lock=json.loads((H/'LOCK.json').read_text());assert all(o.sha(Path(e['path']))==e['sha256'] for e in lock['files']);prior=json.loads((B/'RESULT.json').read_text());assert json.loads((B/'AUDIT.json').read_text())['result_sha256']==o.sha(B/'RESULT.json');source=json.loads((R/'_glim_joint_forks_b42_20261001/RESULT.json').read_text());data,words,meta=o.dataset();assert meta==prior['metadata'];tr=np.flatnonzero(np.isin(data['doc'],source['inner_fit_doc_indices']));vr=np.flatnonzero(np.isin(data['doc'],source['inner_select_doc_indices']));ta=tr[data['q'][tr]>=0];va=vr[data['q'][vr]>=0];book=np.asarray(o.codebooks()['TRUE'],dtype=np.uint64);f,ok=c.source(data,ta,book);vf,vok=c.source(data,va,book);fitprefix=set(map(int,data['u'][ta[ok]]));known=np.asarray([int(v) in fitprefix for v in data['u'][va]]);masks=dict(SEEN=vok&known,NOVEL=vok&~known,OUTSIDE=~vok);arc=np.load(B/'PROBABILITIES.npz',allow_pickle=False);parts={};gains={};fullmasks={}
    for name,mask in masks.items():
        full=np.isin(vr,va[mask]) if name!='OUTSIDE' else ~np.isin(vr,va[vok]);fullmasks[name]=full;actual=data['y'][va];pairmask=np.isin(actual,np.asarray(c.PAIRS).reshape(-1));events=mask&pairmask&vok;counts=[int(np.sum(mask&vok&np.isin(actual,p))) for p in c.PAIRS];parts[name]=dict(whole_symbols=int(full.sum()),pair_events=int(events.sum()),pair_documents=len(set(map(int,data['doc'][va[events]]))),prefix_values=len(set(map(int,data['u'][va[mask]]))),coda_event_counts=[int(np.sum(events&(vf==v))) for v in (-1,1)],pair_counts=counts)
    for parent in ('BASE','RECENT','PAIR'):
        E=c.events(data,va,arc[parent+'_select_pairs'],vf,vok);gains[parent]={}
        for name,mask in masks.items():
            gains[parent][name]={}
            for model in ('ROOT_SHARED','TRUE_SHARED'):
                e=next(e for e in prior['entries'] if e['parent']==parent and e['name']==model);v=e['coefficients'][0];root=model.startswith('ROOT');terms=[]
                for ev in E:
                    keep=mask[ev['ix']];b=ev['b'][keep];t=ev['t'][keep];phi=np.ones(len(b)) if root else ev['phi'][keep];terms.append(c.scalar(b,t,phi,v))
                gains[parent][name][model]=sum(terms)
            row=gains[parent][name];row['source_extra_gain_bits']=row['TRUE_SHARED']-row['ROOT_SHARED'];row['delta_bpc']=row['TRUE_SHARED']/parts[name]['whole_symbols'] if parts[name]['whole_symbols'] else 0.
        for model in ('ROOT_SHARED','TRUE_SHARED'):
            original=next(e for e in prior['entries'] if e['parent']==parent and e['name']==model);assert abs(sum(gains[parent][n][model] for n in masks)-original['select_gain_bits'])<1e-8
    n=parts['NOVEL'];support=n['pair_events']>=100 and n['pair_documents']>=6 and min(n['coda_event_counts'])>=32 and sum(v>=10 for v in n['pair_counts'])>=2;positive=all(gains[p]['NOVEL']['TRUE_SHARED']>0 and gains[p]['NOVEL']['source_extra_gain_bits']>0 for p in ('RECENT','PAIR'));status='NEW_PREFIX_RAW_SIGNAL' if support and positive else 'NO_NEW_PREFIX_GAIN' if support else 'INCONCLUSIVE_SAMPLE';result=dict(status=status,fit_valid_prefix_values=len(fitprefix),parts=parts,gains=gains,novel_support=bool(support),novel_signs=bool(positive),original_B53_result_sha256=o.sha(B/'RESULT.json'),original_B53_audit_sha256=o.sha(B/'AUDIT.json'),claim='Read-only partition of frozen exposed B53 law; no new stem/author/CI/fullcost/GLIM uniqueness/Stage2 completion.')
    (H/'RESULT.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
if __name__=='__main__':main()
