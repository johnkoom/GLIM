"""Independent string source views and phase-wise registry, no packed-state helper."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import importlib.util
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
s=importlib.util.spec_from_file_location('b29_string_inputs',ROOT/'_glim_ordered_endpoints_b29_20261001/audit.py'); older=importlib.util.module_from_spec(s); s.loader.exec_module(older)
ref=older.ref; CONFIG=older.CONFIG; MIDDLE={}
def independent_features(data,rows,words,variant,books,swap=False):
    before,desc=older.independent_features(data,rows,words,variant,books,swap); key=variant if variant in books else 'TRUE'; width=68 if key=='JAMO' else 58
    if key not in MIDDLE:
        inside=np.zeros((len(words),width),dtype=np.uint8)
        for i,w in enumerate(words):
            if len(w)>=3: inside[i]=[int(b) for b in reversed(books[key][ord(w[-2])-0xac00])]
        MIDDLE[key]=inside
    inside=MIDDLE[key]; ai=data['b' if swap else 'a'][rows]; bi=data['a' if swap else 'b'][rows]
    roles=('B.INNER2',) if variant=='CURRENT' else ('OR.INNER2','XOR.INNER2') if variant=='UNDIR' else ('B.INNER2','A.INNER2'); cols=[before]
    for label in roles:
        source=label.split('.')[0]
        columns=inside[bi] if source=='B' else inside[ai] if source=='A' else (inside[ai]|inside[bi]) if source=='OR' else (inside[ai]^inside[bi])
        cols.append(columns); desc += [[label,bit] for bit in range(width)]
    return np.concatenate(cols,axis=1),desc
def registered(desc,variant,joint):
    olddesc=[v for v in desc if not v[0].endswith('.INNER2')]; result=older.registered(olddesc,variant,joint); positions={tuple(v):i for i,v in enumerate(desc)}
    newlabels=tuple(dict.fromkeys(v[0] for v in desc if v[0].endswith('.INNER2'))); newindexes=[i for i,v in enumerate(desc) if v[0].endswith('.INNER2')]; result.extend((i,) for i in newindexes)
    if not joint: return result
    spans=((0,19),(19,40),(40,68)) if variant=='JAMO' else ((0,18),(18,23),(23,33),(33,37),(37,53),(53,58)); width=68 if variant=='JAMO' else 58
    terms=[]
    for label in newlabels:
        terms += [((label,j),(label,j+1)) for start,end in spans for j in range(start,end-1)]
    if len(newlabels)>1: terms += [((newlabels[0],j),(newlabels[1],j)) for j in range(width)]
    terms += [((label,j),(label.replace('INNER2','LAST'),j)) for label in newlabels for j in range(width)]
    for label in newlabels:
        length='MIN' if variant=='UNDIR' else {'B':'LB','A':'LA'}[label.split('.')[0]]
        terms += [((label,j),(length,2)) for j in range(width)]
    result.extend(tuple(sorted((positions[a],positions[b]))) for a,b in terms); assert len(set(result))==len(result); return result
