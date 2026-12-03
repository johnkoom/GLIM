"""Sparse exact RECENT prefix masses, reusing the audited legal Fork codec."""
import os
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[v]='1'
import importlib.util
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
fork=module('b34_fork',ROOT/'_glim_legal_fork_b34_20261001/core.py')
old=module('b26_original',ROOT/'_glim_bit_mask_tree_b26_20261001/run.py')
NAMES=('U','c1','c2','u','RECENT'); ALPHA=(1,16,16,32,32)
def load():
    a=np.load(ROOT/'_glim_legal_fork_b34_20261001/CODEC.npz',allow_pickle=False)
    codec=fork.Codec.__new__(fork.Codec)
    for k in ('nodes','book','order','rank'): setattr(codec,k,a[k])
    codec.reps=a['reps'].tolist()
    b=np.load(ROOT/'_glim_bit_mask_tree_b26_20261001/TABLES.npz',allow_pickle=False); tables={}
    for name in NAMES:
        t=old.Table.__new__(old.Table)
        for k in ('address','total','key','count'): setattr(t,k,b['BASE_'+name+'_'+k])
        tables[name]=t
    b.close(); a.close(); return codec,tables
def samples(data,metadata,tables):
    out=[]
    for di,doc in enumerate(metadata['documents']):
        if doc['part']!=0: continue
        rows=np.flatnonzero(data['doc']==di); ina=rows[data['q'][rows]<0]; act=rows[data['q'][rows]>=0]
        if min(len(ina),len(act))<2: continue
        for row in list(ina[:2])+list(act[:2]):
            out.append(dict(row=int(row),doc=di,doc_id=doc['id'],active=bool(data['q'][row]>=0),y=int(data['y'][row]),addresses={
                'U':0,'c1':int(data['c1'][row]),'c2':int(data['c2'][row]),'u':int(data['u'][row]),
                'RECENT':int(data['b'][row]*np.uint64(65536)+data['u'][row])}))
        if len(out)==8: break
    assert len(out)==8
    out.append(dict(row=None,doc=None,doc_id='ARTIFICIAL_ALL_MISSING',active=True,y=None,addresses={name:0 if name=='U' else int(tables[name].address[-1])+1 for name in NAMES}))
    return out
class Parent:
    def __init__(self,codec,tables):
        self.codec,self.tables=codec,tables
        self.index={n:fork.SparseRangeIndex(t.key,t.count,codec) for n,t in tables.items()}
    def address(self,name,sample):
        t=self.tables[name]; value=sample['addresses'][name]; i=int(np.searchsorted(t.address,value))
        return (i,int(t.total[i])) if i<len(t.address) and int(t.address[i])==value else (None,0)
    def counts(self,name,sample,lo,hi):
        i,total=self.address(name,sample)
        return (np.zeros(np.broadcast(np.asarray(lo),np.asarray(hi)).shape,dtype=np.int64) if i is None else self.index[name].query(i,lo,hi)),total
    def mass(self,sample,lo,hi):
        p=(np.asarray(hi,dtype=float)-np.asarray(lo,dtype=float))/old.UNIFORM**-1
        for name,alpha in zip(NAMES,ALPHA):
            if name in ('u','RECENT') and not sample['active']: continue
            c,n=self.counts(name,sample,lo,hi); p=(c+alpha*p)/(n+alpha)
        return p
    def getter(self,sample):
        cache={}
        def get(ni):
            if ni not in cache:
                node=self.codec.nodes[ni]; cache[ni]=float(self.mass(sample,int(node[0]),int(node[1])))
            return cache[ni]
        return get,cache
    def read_probability(self,target,sample,theta):
        if not 0<=target<=0x110000 or 0xd800<=target<=0xdfff: raise ValueError('Not a legal Unicode scalar or EOS')
        if 0xac00<=target<=0xd7a3:
            get,_=self.getter(sample)
            return self.codec.point_from_getter(target-0xac00,get,theta)
        return float(original_parent(self.tables,sample,[target])[0])
def original_parent(tables,sample,target):
    target=np.asarray(target,dtype=np.uint64); p=np.full(target.shape,old.UNIFORM,dtype=float)
    for name,alpha in zip(NAMES,ALPHA):
        if name in ('u','RECENT') and not sample['active']: continue
        p=tables[name].p(np.full(target.shape,sample['addresses'][name],dtype=np.uint64),target,p,alpha)
    return p
