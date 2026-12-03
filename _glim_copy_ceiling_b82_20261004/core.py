import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,json,hashlib,math
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent;B79=ROOT/'_glim_joint_binding_b79_20261004';B80=ROOT/'_glim_certified_binding_b80_20261004';B81=ROOT/'_glim_context_guard_b81_20261004';B77=ROOT/'_glim_binding_partition_b77_20261004'
spec=importlib.util.spec_from_file_location('frozen_b79',B79/'core.py');c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)
KINDS=c.KINDS+['TRUE_SWAP']
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_text(encoding='utf8'))
def save(n,v):(H/n).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf8')
def verify():
    lock=read(H/'LOCK.json')
    for n,v in lock['inputs'].items():assert sha(ROOT/n)==v,n
    for n,v in lock['code'].items():assert sha(H/n)==v,n
def ceiling(p,L,allowed):
    T,top=c.scaled(L);root=(p*T).sum(axis=1);branch=p[:,0,None]*T[:,0,None]+p[:,1:].sum(axis=1)[:,None]*T[:,1:];best=np.maximum(root,np.where(allowed,branch,0).max(axis=1))
    return top+np.log(best),top+np.log(root)
def temporal(rows):
    out=np.zeros((len(rows),8),bool);readers=np.zeros(len(rows),bool)
    for i,r in enumerate(rows):
        indices=[k for k,w in zip(r['query_chunks'],r['query_words']) if c.han(w)];readers[i]=bool(indices)
        for j,k in enumerate(r['source_chunks']):out[i,j]=any(k<q for q in indices)
    return out,readers
def summary(ll,root,records,allowed,hit,readers,time):
    gain=(ll-root)/math.log(2);positive=hit.any(axis=1);unseen=np.array([r['unseen_pool'] for r in records]);docs=sorted(set(r['doc'] for r in records));doc=np.array([r['doc'] for r in records]);symbols=sum(len(r['w'])+1 for r in records);reachable=(allowed&hit).any(axis=1)
    reason=np.full(len(records),'REACHABLE',dtype='<U30');reason[~positive]='NOT_IN_SOURCE_POOL';reason[positive&~readers]='NO_VALID_READER';reason[positive&readers&~(time&hit).any(axis=1)]='NO_OLDER_CORRECT_SOURCE';reason[positive&readers&(time&hit).any(axis=1)&~reachable]='NO_FIELD_MATCH'
    nearest=hit[:,0];older=hit[:,1:].any(axis=1);only=nearest&~older
    assert np.min(gain)>-1e-8 and np.max(np.abs(gain[~positive]))<1e-9
    return dict(symbols=symbols,chunks=len(records),copy_positive_chunks=int(positive.sum()),copy_positive_symbols=sum(len(r['w'])+1 for r,v in zip(records,positive) if v),reachable_correct_word_chunks=int(reachable.sum()),upper_gain_bits_vs_COUNT=float(gain.sum()),upper_gain_bits_per_symbol=float(gain.sum()/symbols),optimistic_loss_lower_bound_bits=float(-ll.sum()/math.log(2)),optimistic_loss_lower_bound_per_symbol=float(-ll.sum()/math.log(2)/symbols),COUNT_loss_bits=float(-root.sum()/math.log(2)),unseen_pool_upper_gain_bits=float(gain[unseen].sum()),noncopy_word_upper_gain_bits=float(gain[~positive].sum()),noncopy_word_COUNT_loss_bits=float(-root[~positive].sum()/math.log(2)),nearest_hit_chunks=int(nearest.sum()),nearest_only_hit_chunks=int(only.sum()),nearest_and_older_duplicate_hit_chunks=int((nearest&older).sum()),older_hit_chunks=int(older.sum()),nearest_only_upper_gain_bits=float(gain[only].sum()),per_doc_upper_gain_bits={str(d):float(gain[doc==d].sum()) for d in docs},access_reason_counts={k:int((reason==k).sum()) for k in ['NOT_IN_SOURCE_POOL','NO_VALID_READER','NO_OLDER_CORRECT_SOURCE','NO_FIELD_MATCH','REACHABLE']})
