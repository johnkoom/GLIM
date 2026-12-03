"""Full legal codeword forks, stable joint Read and sparse prefix count queries."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import json,math
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
FIELDS=('lo','hi','mid','left','right','glyph','bit','cursor','guard_mask','guard_value','forced_mask','forced_value')
F={name:i for i,name in enumerate(FIELDS)}
RADIX=1<<21; LEGAL=0x110000-2048+1


class Codec:
    def __init__(self,book,registry):
        self.book=np.asarray(book,dtype=np.uint64); self.registry=registry
        self.reps=sorted(registry['representatives'],reverse=True)
        signatures=[sum(((int(w)>>b)&1)<<(len(self.reps)-1-j) for j,b in enumerate(self.reps)) for w in book]
        self.order=np.asarray(sorted(range(len(book)),key=lambda i:signatures[i]),dtype=np.uint16)
        self.rank=np.empty(len(book),dtype=np.uint16); self.rank[self.order]=np.arange(len(book))
        X=np.asarray([[(int(book[g])>>b)&1 for b in self.reps] for g in self.order],dtype=np.uint8)
        nodes=[]
        def build(lo,hi,cursor,mask,value):
            fm=fv=0
            while cursor<len(self.reps) and X[lo,cursor]==X[hi-1,cursor]:
                bit=self.reps[cursor]; fm|=1<<bit; fv|=int(X[lo,cursor])<<bit; cursor+=1
            mask|=fm; value|=fv; ni=len(nodes); node=[lo,hi,-1,-1,-1,-1,-1,cursor,mask,value,fm,fv]; nodes.append(node)
            if hi-lo==1:
                assert cursor==len(self.reps); node[F['glyph']]=int(self.order[lo]); return ni
            assert cursor<len(self.reps); bit=self.reps[cursor]
            mid=lo+int(np.searchsorted(X[lo:hi,cursor],1))
            assert lo<mid<hi
            node[F['mid']]=mid; node[F['bit']]=bit
            node[F['left']]=build(lo,mid,cursor+1,mask|(1<<bit),value)
            node[F['right']]=build(mid,hi,cursor+1,mask|(1<<bit),value|(1<<bit))
            return ni
        build(0,len(book),0,0,0); self.nodes=np.asarray(nodes,dtype=np.int64)
        assert len(nodes)==2*len(book)-1

    def save(self,path):
        np.savez(path,nodes=self.nodes,book=self.book,order=self.order,rank=self.rank,reps=np.asarray(self.reps,dtype=np.uint8))

    def logical_bytes(self): return sum(v.nbytes for v in (self.nodes,self.book,self.order,self.rank,np.asarray(self.reps,dtype=np.uint8)))

    def path(self,glyph):
        rank=int(self.rank[glyph]); node=0; out=[]
        while self.nodes[node,F['glyph']]<0:
            row=self.nodes[node]; side=int(rank>=row[F['mid']]); out.append((node,side)); node=int(row[F['right' if side else 'left']])
        assert self.nodes[node,F['glyph']]==glyph
        return out

    def decode(self,choices):
        it=iter(choices); ni=0; mask=value=0
        while True:
            node=self.nodes[ni]; mask|=int(node[F['forced_mask']]); value|=int(node[F['forced_value']])
            assert mask==int(node[F['guard_mask']]) and value==int(node[F['guard_value']])
            if node[F['glyph']]>=0: break
            try: side=next(it)
            except StopIteration: raise ValueError('Missing fork choice')
            if side not in (0,1): raise ValueError('Invalid fork choice')
            bit=int(node[F['bit']]); mask|=1<<bit; value|=int(side)<<bit
            ni=int(node[F['right' if side else 'left']])
        try: next(it)
        except StopIteration: pass
        else: raise ValueError('Extra fork choice')
        full=0
        for rule in self.registry['rules']:
            flag=rule['forced'] if 'forced' in rule else ((value>>rule['representative'])&1)^int(rule['complement'])
            full|=int(flag)<<rule['bit']
        glyph=int(node[F['glyph']]); assert full==int(self.book[glyph])
        return glyph,full

    def masses(self,parent):
        parent=np.asarray(parent); assert len(parent)==len(self.book) and np.all(parent>0)
        mass=np.empty(len(self.nodes))
        for ni in range(len(self.nodes)-1,-1,-1):
            node=self.nodes[ni]; glyph=int(node[F['glyph']])
            mass[ni]=parent[glyph] if glyph>=0 else mass[node[F['left']]]+mass[node[F['right']]]
        return mass

    def read(self,parent,theta):
        for ni,v in theta.items():
            if not 0<=ni<len(self.nodes) or self.nodes[ni,F['glyph']]>=0 or not math.isfinite(v) or abs(v)>1: raise ValueError('Invalid fork coefficient')
        mass=self.masses(parent); incoming=np.empty_like(mass); incoming[0]=mass[0]; result=np.empty(len(parent))
        for ni,node in enumerate(self.nodes):
            glyph=int(node[F['glyph']])
            if glyph>=0: result[glyph]=incoming[ni]; continue
            left,right=int(node[F['left']]),int(node[F['right']]); weight0=mass[left]; weight1=mass[right]*math.exp(theta.get(ni,0.))
            total=weight0+weight1
            incoming[left]=incoming[ni]*(weight0/total); incoming[right]=incoming[ni]*(weight1/total)
        return result,incoming,mass

    def point(self,glyph,masses,theta):
        logp=math.log(masses[0])
        for ni,side in self.path(glyph):
            node=self.nodes[ni]; left,right=int(node[F['left']]),int(node[F['right']]); v=theta.get(ni,0.)
            weight0=masses[left]; weight1=masses[right]*math.exp(v)
            logp+=math.log(weight1 if side else weight0)-math.log(weight0+weight1)
        return math.exp(logp)

    def fork_between(self,a,b):
        for (ia,sa),(ib,sb) in zip(self.path(a),self.path(b)):
            assert ia==ib
            if sa!=sb: return ia
        raise ValueError('Same glyph')

    def point_from_getter(self,glyph,get_mass,theta):
        logp=math.log(get_mass(0))
        for ni,side in self.path(glyph):
            node=self.nodes[ni]; v=theta.get(ni,0.)
            weight0=get_mass(int(node[F['left']])); weight1=get_mass(int(node[F['right']]))*math.exp(v)
            logp+=math.log(weight1 if side else weight0)-math.log(weight0+weight1)
        return math.exp(logp)


class SparseRangeIndex:
    def __init__(self,keys,counts,codec):
        keys=np.asarray(keys,dtype=np.uint64); counts=np.asarray(counts,dtype=np.int64)
        targets=keys%RADIX; han=(targets>=0xac00)&(targets<=0xd7a3)
        target_rank=codec.rank[(targets[han]-0xac00).astype(np.int64)]
        transformed=(keys[han]//RADIX)*RADIX+target_rank
        order=np.argsort(transformed); self.key=transformed[order]; self.prefix=np.append(np.int64(0),np.cumsum(counts[han][order],dtype=np.int64))
    def query(self,index,lo,hi):
        start=np.asarray(index,dtype=np.uint64)*RADIX+np.asarray(lo,dtype=np.uint64)
        end=np.asarray(index,dtype=np.uint64)*RADIX+np.asarray(hi,dtype=np.uint64)
        return self.prefix[np.searchsorted(self.key,end)]-self.prefix[np.searchsorted(self.key,start)]
    def logical_bytes(self): return self.key.nbytes+self.prefix.nbytes


def learn_moments(N,G,H): return np.clip(np.asarray(G)/(np.asarray(H)+1),-1.,1.)
