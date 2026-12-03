import ast
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

EOS, START = 0x110000, 0x110001
M = 1112065
LAYERS = [('U',1),('c1',16),('c2',16),('u',32),('RECENT',32)]

def definitions(source, book):
    class Encoder:
        def encode_syllable(self,ch):
            return format(book['native58'][ord(ch)-0xAC00], '058b')
    names={'word','state_active','state_key','advance','scalar'}
    tree=ast.parse(Path(source).read_text(encoding='utf-8'))
    body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert len(body)==len(names)
    ns={'enc':Encoder(),'lru_cache':lru_cache,'START':START,'EOS':EOS,
        'LAYERS':LAYERS,'UNIFORM':1/M}
    exec(compile(ast.Module(body=body,type_ignores=[]),str(source),'exec'),ns)
    return ns

def validate(ys):
    if not ys or ys[-1]!=EOS or EOS in ys[:-1]:raise ValueError('exactly one final EOS required')
    if any(type(y)!=int or not 0<=y<=EOS or 0xD800<=y<=0xDFFF for y in ys):
        raise ValueError('illegal scalar')

def count_documents(documents,ns):
    tables={name:defaultdict(Counter) for name,_ in LAYERS}
    seen=set()
    for doc,ys in documents:
        if doc in seen:raise ValueError('duplicate document')
        seen.add(doc);validate(ys);state=(START,START,(),())
        for y in ys:
            active=ns['state_active'](state)
            for name,_ in LAYERS:
                if name in ('u','RECENT') and not active:continue
                tables[name][ns['state_key'](state,name)][y]+=1
            state=ns['advance'](state,y)
    return {name:{key:(dict(count),sum(count.values())) for key,count in groups.items()}
            for name,groups in tables.items()}

def subtract(full,held):
    result={name:{} for name,_ in LAYERS}
    if set(full)!=set(result) or set(held)!=set(result):raise ValueError('layer mismatch')
    for name in result:
        if not set(held[name])<=set(full[name]):raise ValueError('absent held key')
        for key,(counts,n) in full[name].items():
            removed,rn=held[name].get(key,({},0))
            if n!=sum(counts.values()) or rn!=sum(removed.values()):raise ValueError('total mismatch')
            if not set(removed)<=set(counts):raise ValueError('absent held output')
            values={y:c-removed.get(y,0) for y,c in counts.items()}
            if any(c<0 for c in values.values()):raise ValueError('negative count')
            values={y:c for y,c in values.items() if c}
            if values:result[name][key]=(values,n-rn)
    return result
