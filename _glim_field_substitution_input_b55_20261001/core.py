import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,itertools
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
s=importlib.util.spec_from_file_location('b26_fixed',ROOT/'_glim_bit_mask_tree_b26_20261001/run.py');old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
FIELDS=(('CHO',37,58,19,588),('JUNG',23,37,21,28),('JONG',0,23,28,1))
FAMILY=[dict(field=k,a=a,b=b) for k,(_,lo,hi,K,stride) in enumerate(FIELDS) for a,b in itertools.combinations(range(K),2)]

class Codec:
    def __init__(self,book):
        self.book=np.asarray(book,dtype=np.uint64);self.inverse={int(x):i for i,x in enumerate(book)};self.fragments=[];self.ids=[]
        for name,lo,hi,K,stride in FIELDS:
            mask=(1<<(hi-lo))-1;parts=np.asarray([(int(old.encode_syllable(chr(0xac00+i*stride)),2)>>lo)&mask for i in range(K)],dtype=np.uint64);assert len(set(map(int,parts)))==K;lookup={int(x):i for i,x in enumerate(parts)};values=(self.book>>np.uint64(lo))&np.uint64(mask);self.fragments.append(parts);self.ids.append(np.asarray([lookup[int(x)] for x in values],dtype=np.int16))
    def pairs(self,program):
        k=program['field'];name,lo,hi,K,stride=FIELDS[k];a,b=program['a'],program['b'];first=np.flatnonzero(self.ids[k]==a);mask=np.uint64(((1<<(hi-lo))-1)<<lo);changed=(self.book[first]&~mask)|(self.fragments[k][b]<<np.uint64(lo));second=np.asarray([self.inverse[int(x)] for x in changed],dtype=np.int64);return first,second
    def source(self,data,rows):
        glyph=data['c1'][rows];valid=(data['q'][rows]>0)&(glyph>=0xac00)&(glyph<=0xd7a3);phi=np.zeros(len(rows),dtype=np.int8);frame=self.book[glyph[valid]-0xac00];phi[valid]=2*((frame&np.uint64((1<<23)-1))!=0).astype(np.int8)-1;return phi,valid

def support(data,rows,codec,program,phi,valid):
    y=data['y'][rows];han=(y>=0xac00)&(y<=0xd7a3);value=np.full(len(rows),-1,dtype=np.int16);value[han]=codec.ids[program['field']][y[han]-0xac00];take=valid&np.isin(value,[program['a'],program['b']]);counts=[];docs=[]
    for src in (-1,1):
        for target in (program['a'],program['b']):
            keep=take&(phi==src)&(value==target);counts.append(int(keep.sum()));docs.append(len(set(map(int,data['doc'][rows[keep]]))))
    N=sum(counts);source=[counts[0]+counts[1],counts[2]+counts[3]];target=[counts[0]+counts[2],counts[1]+counts[3]];eligible=N>=2048 and min(source)>=512 and min(target)>=512 and min(counts)>=128 and min(docs)>=2
    return dict(N=N,cells=counts,cell_docs=docs,source_counts=source,target_counts=target,eligible=bool(eligible))

def read(p,first,second,theta):
    q=p.copy();mass=p[first]+p[second];den=p[first]*np.exp(theta)+p[second];q[first]=mass*p[first]*np.exp(theta)/den;q[second]=mass*p[second]/den;return q
