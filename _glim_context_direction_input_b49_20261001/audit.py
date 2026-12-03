import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json,hashlib
from collections import Counter
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    lock=json.loads((H/'LOCK.json').read_text());assert all(sha(Path(e['path']))==e['sha256'] for e in lock['files']);r=json.loads((H/'RESULT.json').read_text());old=json.loads((ROOT/'_glim_context_cancellation_b45_20261001/RESULT.json').read_text());queries=json.loads((ROOT/'_glim_source_query_natural_b47_20261001/PREFIXES.json').read_text());defs=old['definitions']['TRUE'];cells=np.load(ROOT/'_glim_context_cancellation_b45_20261001/PROFILE_TRUE.npz',allow_pickle=False)['cells'];counts=Counter();trace=[];keys=set()
    for cell in cells:
        fi,qi,uid=map(int,cell[:3])
        if defs[fi][0] in ('LA','LB'):continue
        assert all(v>=32 for v in cell[3:7]);assert np.sign(cell[7])==np.sign(cell[8])==np.sign(cell[9]) and all(abs(v)>=.05+1e-8 for v in cell[7:9]);d=cell[15]-cell[14];assert abs(d-cell[9])<1e-12;y=int(d>0);fold=int(hashlib.sha256(queries[uid].encode('utf8')).hexdigest()[:16],16)%3;trace.append([fi,qi,uid,y,fold]);counts[fi,qi,int(fold==2),y]+=1;keys.add((fi,qi))
    expected=[]
    for fi,qi in sorted(keys):
        train=[counts[fi,qi,0,y] for y in (0,1)];validation=[counts[fi,qi,1,y] for y in (0,1)];n=sum(train+validation);ok=n>=18 and train[0]>=4 and train[1]>=4 and validation[0]>=2 and validation[1]>=2;expected.append(dict(feature_index=fi,feature=defs[fi],query_index=qi,node=old['output_pool'][qi],prefixes=n,fit_label_counts=train,validation_label_counts=validation,eligible=ok))
    assert expected==r['groups'] and [g for g in expected if g['eligible']]==r['eligible_groups'];assert sha(H/'TRACE.npy')==r['trace_sha256'] and np.array_equal(np.load(H/'TRACE.npy',allow_pickle=False),trace);assert len(trace)==r['stable_source_cells'] and len({v[2] for v in trace})==r['unique_prefix_values'];assert r['source_fork_groups']==len(keys) and r['eligible_count']==sum(g['eligible'] for g in expected);assert r['failed_total_support']==sum(g['prefixes']<18 for g in expected) and r['failed_fit_balance']==sum(min(g['fit_label_counts'])<4 for g in expected) and r['failed_validation_balance']==sum(min(g['validation_label_counts'])<2 for g in expected);assert r['gate_fit_cells']==sum(v[4]!=2 for v in trace) and r['gate_validation_cells']==sum(v[4]==2 for v in trace);assert r['max_prefixes_per_group']==max(g['prefixes'] for g in expected);assert r['status']==('INPUT_SUPPORT_READY' if r['eligible_count'] else 'INCONCLUSIVE_SAMPLE')
    out=dict(status='PASS',FIT_only_labels_checked=True,independent_hash_and_Counter=True,all_groups_and_support=True,prefix_value_split_no_leakage=True,no_gate_training=True,result_sha256=sha(H/'RESULT.json'));(H/'AUDIT.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
if __name__=='__main__':main()
