"""Full packed source State with an internal codeword view, old Fork learning unchanged."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import importlib.util,sys,types
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
s=importlib.util.spec_from_file_location('b36_fixed',ROOT/'_glim_conditional_fork_b36_20261001/core.py'); base=importlib.util.module_from_spec(s); s.loader.exec_module(base)
oldprogram=base.program
def __getattr__(name): return getattr(base,name)
class Features(oldprogram.Features):
    def __init__(self,words,books):
        super().__init__(words,books); self.states={}; self.internal={}; self.payload={}; self.host_state_bytes={}
    def ensure(self,key):
        if key in self.states: return
        width=68 if key=='JAMO' else 58; mask=(1<<width)-1; states=[oldprogram.pack(w,self.books[key],width) for w in self.words]
        views=[[],[],[]]
        for n,w in states:
            views[0].append((w>>(width*(n-1)))&mask if n else 0); views[1].append(w&mask if n else 0); views[2].append((w>>width)&mask if n>=3 else 0)
        def matrix(values): return np.asarray([[(v>>i)&1 for i in range(width)] for v in values],dtype=np.uint8)
        self.cache[key]=(matrix(views[0]),matrix(views[1])); self.internal[key]=matrix(views[2]); self.states[key]=states
        self.payload[key]=sum(4+(width*n+7)//8 for n,w in states)
        self.host_state_bytes[key]=sys.getsizeof(states)+sum(sys.getsizeof(v)+sum(sys.getsizeof(x) for x in v) for v in states)
    def get(self,data,rows,variant,swap=False):
        key=variant if variant in self.books else 'TRUE'; self.ensure(key); X,defs=super().get(data,rows,variant,swap)
        table=self.internal[key]; a=data['b' if swap else 'a'][rows]; b=data['a' if swap else 'b'][rows]
        roles=('B.INNER2',) if variant=='CURRENT' else ('OR.INNER2','XOR.INNER2') if variant=='UNDIR' else ('B.INNER2','A.INNER2')
        parts=[X]
        for role in roles:
            source=role.split('.')[0]; values=table[b] if source=='B' else table[a] if source=='A' else np.maximum(table[a],table[b]) if source=='OR' else (table[a]!=table[b]).astype(np.uint8)
            parts.append(values); defs.extend([[role,i] for i in range(table.shape[1])])
        return np.hstack(parts),defs
def family(defs,variant,joint):
    older=[d for d in defs if not d[0].endswith('.INNER2')]; candidates=oldprogram.family(older,variant,joint)
    index={tuple(d):i for i,d in enumerate(defs)}; roles=list(dict.fromkeys(d[0] for d in defs if d[0].endswith('.INNER2')))
    for i,d in enumerate(defs):
        if d[0].endswith('.INNER2'): candidates.append((i,))
    if joint:
        fields=((0,19),(19,40),(40,68)) if variant=='JAMO' else ((0,18),(18,23),(23,33),(33,37),(37,53),(53,58)); width=68 if variant=='JAMO' else 58
        def add(a,b): candidates.append(tuple(sorted((index[a],index[b]))))
        for role in roles:
            for lo,hi in fields:
                for bit in range(lo,hi-1): add((role,bit),(role,bit+1))
        if len(roles)==2:
            for bit in range(width): add((roles[0],bit),(roles[1],bit))
        for role in roles:
            last=role.replace('.INNER2','.LAST')
            for bit in range(width): add((role,bit),(last,bit))
        for role in roles:
            presence='MIN' if variant=='UNDIR' else 'LB' if role.startswith('B.') else 'LA'
            for bit in range(width): add((role,bit),(presence,2))
    assert len(candidates)==len(set(candidates)); return candidates
program=types.SimpleNamespace(Features=Features,family=family,MODELS=oldprogram.MODELS)
def position_stats(data,rows,words):
    out={}
    for name in ('a','b'):
        values=data[name][rows]; unique=set(map(int,values)); groups=defaultdict(list)
        for wi in unique:
            w=words[wi]; sig=(w[:1],w[-1:],tuple(len(w)<=t for t in (1,2,3,4))); groups[sig].append(wi)
        splits=[ids for ids in groups.values() if len({words[i][-2] if len(words[i])>=3 else None for i in ids})>1]; splitids={i for ids in splits for i in ids}
        out[name]=dict(active_positions=len(rows),valid_inner_positions=sum(len(words[int(i)])>=3 for i in values),valid_inner_word_values=sum(len(words[i])>=3 for i in unique),
            endpoint_groups=len(groups),endpoint_collision_groups=sum(len(v)>1 for v in groups.values()),groups_split_by_inner_glyph=len(splits),word_values_in_split_groups=len(splitids),positions_in_split_groups=sum(int(i) in splitids for i in values))
    return out
