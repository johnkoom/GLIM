"""B38 input/Fork contract with document-held-out Credit teachers only."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import importlib.util
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
s=importlib.util.spec_from_file_location('b38_inputs',ROOT/'_glim_internal_read_b38_20261001/core.py'); previous=importlib.util.module_from_spec(s); s.loader.exec_module(previous)
def __getattr__(name): return getattr(previous,name)
def folds(meta,docids):
    groups={}; output=[[],[]]
    for di in docids: groups.setdefault(meta['documents'][di]['author'],[]).append(di)
    for author,items in sorted(groups.items()):
        items.sort(key=lambda di:meta['documents'][di]['id']); start=int(len(output[0])>len(output[1]))
        for i,di in enumerate(items): output[(start+i)%2].append(di)
    assert output[0] and output[1] and not set(output[0])&set(output[1]) and set(output[0]+output[1])==set(docids)
    return output
def teacher_relations(data,rows,parents,pool,fold_of_doc,protocol):
    assert protocol in ('IN','OUT')
    codec=parents[0].codec; rank=previous.target_rank(data['y'][rows],codec); info=[]
    who=np.asarray([fold_of_doc[int(di)] for di in data['doc'][rows]],dtype=np.int8)^(protocol=='OUT')
    assert np.all((who==0)|(who==1))
    for ni in pool:
        lo,hi,mid=map(int,codec.nodes[ni,:3]); r=np.flatnonzero((rank>=lo)&(rank<hi)); b=np.empty(len(r))
        for teacher in (0,1):
            take=np.flatnonzero(who[r]==teacher)
            if len(take):
                mass=parents[teacher].mass(data,rows[r[take]],list(map(int,codec.nodes[ni,[3,4]]))); b[take]=mass[:,1]/mass.sum(axis=1)
        t=(rank[r]>=mid).astype(float); assert np.all((b>0)&(b<1))
        info.append(dict(rows=r,b=b,t=t,residual=t-b,variance=b*(1-b)))
    return dict(n=len(rows),info=info)
