import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import hashlib,importlib.util,json,math,pickle,re
from collections import Counter
from dataclasses import dataclass,replace,asdict
from pathlib import Path
import numpy as np

H=Path(__file__).resolve().parent;ROOT=H.parent
B71=ROOT/'_glim_natural_transport_b71_20261003';B77=ROOT/'_glim_binding_partition_b77_20261004';B88=ROOT/'_glim_dynamic_program_tilt_b88_20261004'
spec=importlib.util.spec_from_file_location('b89_tilt',B88/'core.py');tilt=importlib.util.module_from_spec(spec);spec.loader.exec_module(tilt)
EOS=0x110000;START=EOS+1;RADIX=1<<21;UNIFORM=1/(EOS-2048+1)
LAYERS=(('U',1),('c1',16),('c2',16),('u',32),('RECENT',32))
def load(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def save(n,v):(H/n).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def verify():
    for e in load(H/'LOCK.json')['files']:assert sha(e['path'])==e['sha256'],e['path']
    for e in load(B88/'CLOSURE.json')['artifacts']:assert sha(e['path'])==e['sha256'],e['path']
    for n,digest in load(B77/'TRAIN_FREEZE.json')['files'].items():assert sha(B77/n)==digest,n

@dataclass(frozen=True)
class State:
    previous2:int=START
    previous:int=START
    prefix:str=''
    raw_history:tuple=()
    copy_history:tuple=()

def state_from_json(x):return State(**{**x,'raw_history':tuple(x['raw_history']),'copy_history':tuple(x['copy_history'])})
def active(state):return len(state.raw_history)>=2 and len(state.prefix)<=4 and all('가'<=c<='힣' for c in state.prefix)
def address(state,name):
    if name=='U':return 0
    if name=='c1':return state.previous
    if name=='c2':return (state.previous2,state.previous)
    if name=='u':return state.prefix
    return (state.raw_history[-1],state.prefix)

def advance(state,target):
    if target==EOS:return state
    assert 0<=target<EOS and not 0xd800<=target<=0xdfff
    char=chr(target);raw=state.raw_history;copy=state.copy_history
    if char.isspace():
        end=len(state.prefix)
        while end and not '가'<=state.prefix[end-1]<='힣':end-=1
        word=state.prefix[:end]
        if word and all('가'<=c<='힣' for c in word):raw=(*raw[-7:],word)
        if state.prefix and all('가'<=c<='힣' for c in state.prefix):copy=(*copy[-7:],state.prefix)
        prefix=''
    else:prefix=state.prefix+char
    return State(state.previous,target,prefix,raw,copy)

def train_documents():
    with np.load(B71/'TRAIN_ROWS.npz') as z:
        data={name:z[name] for name in ('doc','y','active','source')}
    docs={};offsets={};cursor=0
    for doc in sorted(set(map(int,data['doc']))):
        ix=np.flatnonzero(data['doc']==doc);ys=data['y'][ix]
        assert int(ys[-1])==EOS and np.all(ys[:-1]<EOS) and np.array_equal(ix,np.arange(cursor,cursor+len(ix)))
        text=''.join(map(chr,map(int,ys[:-1])));docs[doc]=text;offsets[doc]=cursor;cursor+=len(ix)
    assert cursor==len(data['y'])
    return docs,offsets,data

def build_parents(docs,registry):
    parents=[{name:{} for name,_ in LAYERS} for _ in (0,1)]
    fold={doc:i for i,members in enumerate(registry['parent_docs']) for doc in members}
    assert set(fold)==set(docs)
    for doc,text in docs.items():
        state=State();tables=parents[fold[doc]]
        for target in [*map(ord,text),EOS]:
            on=active(state)
            for name,_ in LAYERS:
                if name in ('u','RECENT') and not on:continue
                addr=address(state,name);counts=tables[name].setdefault(addr,Counter());counts[target]+=1
            state=advance(state,target)
    return parents,fold

def validate_parent_counts(parents):
    checked=0;array_bytes=0
    with np.load(B71/'PARENTS.npz') as archive:
        array_bytes=sum(archive[n].nbytes for n in archive.files)
        for i,tables in enumerate(parents):
            for name,_ in LAYERS:
                a=archive[f'parent{i}_{name}_address'];n=archive[f'parent{i}_{name}_total'];keys=archive[f'parent{i}_{name}_key'];counts=archive[f'parent{i}_{name}_count']
                original={int(x):Counter() for x in a}
                for k,cnt in zip(keys,counts):original[int(a[int(k)//RADIX])][int(k)%RADIX]=int(cnt)
                for x,total in zip(a,n):assert sum(original[int(x)].values())==int(total)
                if name in ('U','c1','c2'):
                    rebuilt={addr if name!='c2' else addr[0]*RADIX+addr[1]:dict(c) for addr,c in tables[name].items()}
                    assert rebuilt=={a:dict(c) for a,c in original.items()}
                else:
                    profile=lambda d:sorted((sum(c.values()),tuple(sorted(c.items()))) for c in d.values())
                    assert profile(tables[name])==profile(original)
                for counter in tables[name].values():assert all(0<=y<=EOS and not 0xd800<=y<=0xdfff for y in counter)
                checked+=len(keys)
    return checked,array_bytes

class Parent:
    def __init__(self,tables):
        self.tables=[{name:{a:(dict(c),sum(c.values())) for a,c in values.items()} for name,values in p.items()} for p in tables]
        self.scalar_queries=0;self.layer_lookups=0
        self.bounds=[]
        for p in self.tables:
            lower=UNIFORM
            for name,alpha in LAYERS:
                maximum=max(n for c,n in p[name].values());lower*=alpha/(maximum+alpha)
            self.bounds.append(lower)
        assert min(self.bounds)>0

    def scalar_one(self,state,target,index):
        p=UNIFORM;on=active(state)
        for name,alpha in LAYERS:
            if name in ('u','RECENT') and not on:continue
            counts,total=self.tables[index][name].get(address(state,name),({},0))
            p=(counts.get(target,0)+alpha*p)/(total+alpha);self.layer_lookups+=1
        return p

    def scalar(self,state,target,mode):
        assert 0<=target<=EOS and not 0xd800<=target<=0xdfff
        self.scalar_queries+=1
        if mode=='CHAR_MIX':return (self.scalar_one(state,target,0)+self.scalar_one(state,target,1))/2
        return self.scalar_one(state,target,int(mode))

    def prefix(self,state,word,mode):
        assert not any(c.isspace() for c in word)
        lp=0.
        for char in word:
            lp+=math.log(self.scalar(state,ord(char),mode));state=advance(state,ord(char))
        return state,lp

    def word(self,state,word,mode,boundaries):
        end,lp=self.prefix(state,word,mode)
        terminal={d:self.scalar(end,d,mode) for d in boundaries}
        return {'prefix_logprob':lp,'joint':{d:lp+math.log(p) for d,p in terminal.items()},
                'mass':math.exp(lp)*math.fsum(terminal.values()),'terminal_mass':math.fsum(terminal.values())}

    def bulk(self,state,words,mode,boundaries):
        assert len(set(words))==len(words)
        nodes={'':(state,0.)};output={};prefixes=sorted({w[:j] for w in words for j in range(1,len(w)+1)},key=lambda x:(len(x),x))
        for prefix in prefixes:
            prior,lp=nodes[prefix[:-1]];char=prefix[-1]
            assert not char.isspace()
            nodes[prefix]=(advance(prior,ord(char)),lp+math.log(self.scalar(prior,ord(char),mode)))
        for word in words:
            end,lp=nodes[word];terminal={d:self.scalar(end,d,mode) for d in boundaries}
            output[word]={'prefix_logprob':lp,'joint':{d:lp+math.log(p) for d,p in terminal.items()},
                          'mass':math.exp(lp)*math.fsum(terminal.values()),'terminal_mass':math.fsum(terminal.values())}
        return output,len(nodes)-1

def copy_weights(model,state):
    hist=state.copy_history
    key=tuple(hist.count(w) for w in hist)
    lookup={tuple(k):v for k,v in zip(model['keys'],model['weights'])}
    weight=lookup.get(key,model['global']);sources=list(reversed(hist))
    none=weight[0]+sum(weight[len(sources)+1:])
    return none,[(word,float(weight[j+1])) for j,word in enumerate(sources)]

def mix_word(base,word,state,model,D):
    none,copy=copy_weights(model,state);hit=math.fsum(weight for value,weight in copy if value==word)
    joint={d:float(np.logaddexp(math.log(none)+lp,math.log(D[d])+math.log(hit) if hit else -math.inf)) for d,lp in base['joint'].items()}
    return {'joint':joint,'mass':none*base['mass']+hit,'base_mass':base['mass'],'copy_hit_mass':hit}

def outside_mass(base_words,selected,state,model):
    none,copy=copy_weights(model,state)
    p0outside=math.fsum([1.]+[-base_words[w]['mass'] for w in selected])
    assert p0outside>=-1e-12
    # For this finite query pool p0outside is far from cancellation at zero.
    assert p0outside>0
    return none*p0outside+math.fsum(p for w,p in copy if w not in selected)

def boundary_distribution():
    D={int(k):float(v) for k,v in load(B77/'BOUNDARY.json').items()}
    expected=[i for i in range(EOS) if not 0xd800<=i<=0xdfff and chr(i).isspace()]+[EOS]
    assert sorted(D)==sorted(expected) and abs(math.fsum(D.values())-1)<1e-12
    return D

PROGRAMS=[[0,0,'IDENTITY',0],[0,0,'IDENTITY',0],[0,0,'CHO',5],[0,'LAST','JONG',1],[0,99,'JUNG',4]]
THETA=[.2,-.1,.35,-.4,0.]
