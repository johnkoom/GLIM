import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys,json,hashlib
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;R=H.parent;B=R/'_glim_natural_transport_b71_20261003'
sys.path.insert(0,str(B))
import core as c
NAMES=('TRUE/DIRECTED','ROOT/DIRECTED','TRUE/SWAP','ROOT/SWAP')
def load(path):return json.loads(Path(path).read_text(encoding='utf8'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(name,value):(H/name).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf8')
def verify():
    for e in load(H/'LOCK.json')['files']:assert sha(e['path'])==e['sha256'],e
def read():
    data,words,meta=c.o.dataset();ev=dict(np.load(B/'EVAL_ROWS.npz'));reg=load(B/'REGISTRY.json');models={m['family']+'/'+m['method']:m for m in load(B/'MODEL.json')};parent=dict(np.load(B/'PARENTS.npz'));cache=[]
    for i in (0,1):
        z=dict(np.load(B/f'EVAL_CACHE_{i}.npz'));cache.append(dict(p=z['p'],roles=z['roles'],han=z['han'],fields={k:z['field'+str(k)] for k in range(3)}))
    books=dict(np.load(B/'FEATURES.npz'));probs=dict(np.load(B/'EVAL_PROBABILITIES.npz'))
    return dict(data=data,ev=ev,reg=reg,models=models,parent=parent,cache=cache,books=books,probs=probs,triples={int(k):v for k,v in reg['triples'].items()})
def counts(state,name,index):
    ev=state['ev'];data=state['data'];rows=ev['rows'];p=state['parent'];prefix=f'parent{index}_{name}_';addr=np.zeros(len(rows),dtype=np.uint64) if name=='U' else c.o.addresses(data,name)[rows];a=p[prefix+'address'];total=p[prefix+'total'];key=p[prefix+'key'];cnt=p[prefix+'count'];ix=np.searchsorted(a,addr);safe=np.minimum(ix,len(a)-1);valid=(ix<len(a))&(a[safe]==addr);query=safe.astype(np.uint64)*c.o.RADIX+ev['y'];j=np.searchsorted(key,query);sj=np.minimum(j,len(key)-1);good=valid&(j<len(key))&(key[sj]==query)
    return np.where(good,cnt[sj],0),np.where(valid,total[safe],0)
def partitions(state):
    ev=state['ev'];active=ev['active'];han=state['cache'][0]['han'];pos=np.zeros(len(active),int);pos[active&han&(ev['q']==0)]=1;pos[active&han&(ev['q']>0)]=2;pos[active&~han]=3
    groups={'position':(pos,['inactive','active_Han_q0','active_Han_inside','active_nonHan'])};values={}
    for layer in ('U','c2','RECENT'):
        pair=[counts(state,layer,i) for i in (0,1)];target=pair[0][0]+pair[1][0];address=pair[0][1]+pair[1][1];values[layer+'_target']=np.stack([p[0] for p in pair]);values[layer+'_address']=np.stack([p[1] for p in pair])
        if layer=='U':
            cat=np.zeros(len(active),int);cat[(target>=1)&(target<=5)]=1;cat[(target>=6)&(target<=31)]=2;cat[target>=32]=3;labels=['target_0','target_1_to5','target_6_to31','target_32plus'];name='global_U'
        else:
            cat=np.ones(len(active),int);cat[(address>0)&(target==0)]=2;cat[(target>=1)&(target<=5)]=3;cat[target>=6]=4
            if layer=='RECENT':cat[~active]=0
            labels=['not_used','address_unseen_both','target_unseen_in_seen_address','target_seen_1_to5','target_seen_6plus'];name=layer
        groups[name]=(cat,labels)
        if layer!='U':groups['position_x_'+name]=(pos*len(labels)+cat,[pl+' / '+cl for pl in groups['position'][1] for cl in labels])
    return groups,values
def summarise(gain,parentloss,mask,N):
    n=int(mask.sum());return dict(N=n,changed_N=int(np.sum(mask&(np.abs(gain)>1e-12))),parent_loss_bits=float(parentloss[mask].sum()),gain_bits=float(gain[mask].sum()),wholetext_delta_BPC=float(gain[mask].sum()/N),conditional_gain_bits=float(gain[mask].mean()) if n else None,positive_N=int(np.sum(mask&(gain>1e-12))),negative_N=int(np.sum(mask&(gain< -1e-12))))
