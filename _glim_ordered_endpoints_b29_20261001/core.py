"""Ordered program state and endpoint predicate families; no learned embeddings."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='1'
import importlib.util,itertools,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path); obj=importlib.util.module_from_spec(spec); spec.loader.exec_module(obj); return obj
old=module('b26_util',ROOT/'_glim_bit_mask_tree_b26_20261001/run.py')
joint=module('b28_util',ROOT/'_glim_context_joint_b28_20261001/run.py')
MODELS={'CURRENT_SINGLE':('CURRENT',False),'CURRENT_JOINT':('CURRENT',True),'TRUE_SINGLE':('TRUE',False),
        'TRUE_JOINT':('TRUE',True),'SHUFFLE_JOINT':('SHUFFLE',True),'TOKEN_JOINT':('TOKEN',True),
        'JAMO_JOINT':('JAMO',True),'UNDIR_JOINT':('UNDIR',True)}
COMPARATORS=('BASE','RECENT','PAIR','CURRENT_SINGLE','CURRENT_JOINT','UNDIR_JOINT')

def pack(word,book,width=58):
    w=0
    for c in word: w=(w<<width)|book[ord(c)-0xac00]
    return len(word),w

def unpack(state,inverse,width=58):
    n,w=state
    if type(n)!=int or type(w)!=int or n<0 or w<0 or w.bit_length()>width*n: raise ValueError('Invalid frame length')
    output=[]; mask=(1<<width)-1
    for _ in range(n):
        part=w&mask
        if part not in inverse: raise ValueError('Unregistered frame')
        output.append(inverse[part]); w>>=width
    return ''.join(reversed(output))

def word_endpoints(words,book,width):
    first=[]; last=[]
    for word in words:
        n,w=pack(word,book,width)
        first.append((w>>(width*(n-1)))&((1<<width)-1) if n else 0)
        last.append(w&((1<<width)-1) if n else 0)
    return (np.asarray([[(x>>i)&1 for i in range(width)] for x in first],dtype=np.uint8),
            np.asarray([[(x>>i)&1 for i in range(width)] for x in last],dtype=np.uint8))

class Features:
    def __init__(self,words,books): self.words=words; self.books=books; self.cache={}
    def get(self,data,rows,variant,swap=False):
        key=variant if variant in self.books else 'TRUE'; width=68 if key=='JAMO' else 58
        if key not in self.cache: self.cache[key]=word_endpoints(self.words,self.books[key],width)
        first,last=self.cache[key]; a=data['b' if swap else 'a'][rows]; b=data['a' if swap else 'b'][rows]
        matrices=[]; defs=[]
        roles=('B.FIRST','B.LAST') if variant=='CURRENT' else ('OR.FIRST','OR.LAST','XOR.FIRST','XOR.LAST') if variant=='UNDIR' else ('B.FIRST','B.LAST','A.FIRST','A.LAST')
        for role in roles:
            source,pos=role.split('.'); frame=first if pos=='FIRST' else last
            values=frame[b] if source=='B' else frame[a] if source=='A' else np.maximum(frame[a],frame[b]) if source=='OR' else (frame[a]!=frame[b]).astype(np.uint8)
            matrices.append(values); defs.extend([[role,i] for i in range(width)])
        lengths=np.asarray([len(w) for w in self.words]); la,lb=lengths[a],lengths[b]
        for name in (('LB',) if variant=='CURRENT' else ('MIN','MAX') if variant=='UNDIR' else ('LB','LA')):
            value=lb if name=='LB' else la if name=='LA' else np.minimum(la,lb) if name=='MIN' else np.maximum(la,lb)
            for t in (1,2,3,4): matrices.append((value<=t)[:,None]); defs.append([name,t])
        return np.hstack(matrices).astype(np.uint8),defs

def family(defs,variant,joint_mask):
    candidates=[(i,) for i in range(len(defs))]
    if not joint_mask: return candidates
    index={tuple(d):i for i,d in enumerate(defs)}
    fields=((0,19),(19,40),(40,68)) if variant=='JAMO' else ((0,18),(18,23),(23,33),(33,37),(37,53),(53,58))
    roles=tuple(dict.fromkeys(d[0] for d in defs if '.' in d[0]))
    for role in roles:
        for low,high in fields:
            for bit in range(low,high-1): candidates.append(tuple(sorted((index[role,bit],index[role,bit+1]))))
    pairs=[('B.FIRST','B.LAST')] if variant=='CURRENT' else [('OR.FIRST','XOR.FIRST'),('OR.LAST','XOR.LAST'),('OR.FIRST','OR.LAST'),('XOR.FIRST','XOR.LAST')] if variant=='UNDIR' else [('A.FIRST','B.FIRST'),('A.LAST','B.LAST'),('A.FIRST','A.LAST'),('B.FIRST','B.LAST')]
    for a,b in pairs:
        for bit in range(68 if variant=='JAMO' else 58): candidates.append(tuple(sorted((index[a,bit],index[b,bit]))))
    assert len(candidates)==len(set(candidates)) and len(candidates)<=812
    return candidates
