import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json,hashlib
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent;B45=ROOT/'_glim_context_cancellation_b45_20261001';B47=ROOT/'_glim_source_query_natural_b47_20261001'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    lock=json.loads((H/'LOCK.json').read_text());assert all(sha(Path(e['path']))==e['sha256'] for e in lock['files']);old=json.loads((B45/'RESULT.json').read_text());assert json.loads((B45/'AUDIT.json').read_text())['status']=='PASS';queries=json.loads((B47/'PREFIXES.json').read_text());arc=np.load(B45/'PROFILE_TRUE.npz',allow_pickle=False);assert sha(B45/'PROFILE_TRUE.npz')==old['variants']['TRUE']['sha256'];defs=old['definitions']['TRUE'];cells=arc['cells'];fold=np.asarray([int.from_bytes(hashlib.sha256(q.encode('utf8')).digest()[:8],'big')%3 for q in queries]);rows=[];counts={}
    for cell in cells:
        fi,qi,uid=map(int,cell[:3]);role,bit=defs[fi]
        if '.' not in role:continue
        assert role in ('B.FIRST','B.LAST','B.INNER2','A.FIRST','A.LAST','A.INNER2')
        assert np.all(cell[3:7]>=32) and cell[7]*cell[8]>0 and np.all(np.abs(cell[7:9])>=.05+1e-8) and cell[9]*cell[7]>0
        assert abs(cell[9]-(cell[15]-cell[14]))<1e-12
        y=int(cell[9]>0);f=int(fold[uid]);rows.append([fi,qi,uid,y,f]);c=counts.setdefault((fi,qi),np.zeros((2,2),dtype=np.int64));c[int(f==2),y]+=1
    trace=np.asarray(rows,dtype=np.int64);assert len(set(tuple(v[:3]) for v in rows))==len(rows);groups=[]
    for (fi,qi),n in sorted(counts.items()):
        eligible=int(n.sum())>=18 and np.all(n[0]>=4) and np.all(n[1]>=2)
        groups.append(dict(feature_index=fi,feature=defs[fi],query_index=qi,node=old['output_pool'][qi],prefixes=int(n.sum()),fit_label_counts=n[0].tolist(),validation_label_counts=n[1].tolist(),eligible=bool(eligible)))
    np.save(H/'TRACE.npy',trace);eligible=[g for g in groups if g['eligible']];r=dict(status='INPUT_SUPPORT_READY' if eligible else 'INCONCLUSIVE_SAMPLE',groups=groups,eligible_groups=eligible,stable_source_cells=len(rows),unique_prefix_values=len(set(int(v[2]) for v in rows)),source_fork_groups=len(groups),gate_fit_cells=int(np.sum(trace[:,4]!=2)),gate_validation_cells=int(np.sum(trace[:,4]==2)),max_prefixes_per_group=max(g['prefixes'] for g in groups),eligible_count=len(eligible),failed_total_support=sum(g['prefixes']<18 for g in groups),failed_fit_balance=sum(min(g['fit_label_counts'])<4 for g in groups),failed_validation_balance=sum(min(g['validation_label_counts'])<2 for g in groups),trace_sha256=sha(H/'TRACE.npy'),B45_result_sha256=sha(B45/'RESULT.json'),B47_prefix_sha256=sha(B47/'PREFIXES.json'),claim='FIT diagnostic labels only; prefix-value split support, no gate training or natural LM claim.')
    (H/'RESULT.json').write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k!='groups'}))
if __name__=='__main__':main()
