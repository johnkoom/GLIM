"""Exact sparse field statistics for a fixed bank of two-frame bit predicates."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys,json,hashlib,time
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent;M=11172;N=4096;ROOT_BITS=(53,111)
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def save(name,obj):
    p=H/name;assert not p.exists();p.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def verify():
    for r in load(H/'LOCK.json')['files']:assert sha(r['path'])==r['sha256'],r['path']

def fragments(codec):
    code=np.asarray(codec['native58'],dtype=np.uint64)
    out=[(code[np.arange(19)*588]>>np.uint64(37)),
         (code[np.arange(21)*28]>>np.uint64(23))&np.uint64(16383),code[:28]&np.uint64(8388607)]
    assert [len(np.unique(f)) for f in out]==[19,21,28]
    assert np.array_equal((out[0][np.arange(M)//588]<<np.uint64(37))|(out[1][np.arange(M)//28%21]<<np.uint64(23))|out[2][np.arange(M)%28],code)
    assert all(set(((code>>np.uint64(b%58))&np.uint64(1)).tolist())=={0,1} for b in ROOT_BITS)
    return out

def queries():
    out=[(1<<b,1<<b) for b in range(116)]
    for root in ROOT_BITS:
        for b in range(116):
            if b==root:continue
            for value in (0,1):out.append(((1<<root)|(1<<b),(1<<root)|(value<<b)))
    assert len(out)==576;return out

def encode(raw,kind,frag):
    c=(raw//588).astype(np.uint16);v=(raw//28%21).astype(np.uint16);t=(raw%28).astype(np.uint16)
    if kind=='JAMO':return (c*1024+v*32+t).astype(np.uint16)
    return (frag[0][c]<<np.uint64(37))|(frag[1][v]<<np.uint64(23))|frag[2][t]

def decode_fields(source,kind,frag):
    result=[]
    for frame in (0,1):
        x=source[:,frame]
        if kind=='JAMO':result.extend([(x//1024).astype(np.uint8),(x//32%32).astype(np.uint8),(x%32).astype(np.uint8)])
        else:
            for f,shift,width in [(0,37,21),(1,23,14),(2,0,23)]:
                pieces=(x>>np.uint64(shift))&np.uint64((1<<width)-1)
                order=np.argsort(frag[f]);at=np.searchsorted(frag[f][order],pieces)
                assert np.array_equal(frag[f][order][at],pieces)
                result.append(order[at].astype(np.uint8))
    return np.asarray(result,dtype=np.uint8)

def full_words(source,kind,frag):
    if kind=='JAMO':
        fields=decode_fields(source,kind,frag)
        words=[(frag[0][fields[3*f]]<<np.uint64(37))|(frag[1][fields[3*f+1]]<<np.uint64(23))|frag[2][fields[3*f+2]] for f in (0,1)]
    else:words=[source[:,0],source[:,1]]
    return [int(a)+(int(b)<<58) for a,b in zip(*words)]

def native_words(source,kind,frag):
    if kind=='TRUE':return source.copy()
    fields=decode_fields(source,kind,frag)
    return np.column_stack([(frag[0][fields[3*f]]<<np.uint64(37))|(frag[1][fields[3*f+1]]<<np.uint64(23))|frag[2][fields[3*f+2]] for f in (0,1)])

def bit_location(bit):
    frame,local=divmod(bit,58)
    if local<23:return frame*3+2,local
    if local<37:return frame*3+1,local-23
    return frame*3,local-37

def plan(mask,value):
    bits=[b for b in range(116) if mask>>b&1]
    if len(bits)==1:
        bit=bits[0];field,local=bit_location(bit);return (0,field,1<<local,((value>>bit)&1)<<local)
    root=next(b for b in ROOT_BITS if (mask>>b&1) and (value>>b&1))
    other=next(b for b in bits if b!=root);field,local=bit_location(other)
    return (1+ROOT_BITS.index(root),field,1<<local,((value>>other)&1)<<local)

def csr(ids,y,size):
    code,count=np.unique(ids.astype(np.int64)*M+y,return_counts=True)
    fields=code//M;target=(code%M).astype(np.uint16)
    offset=np.r_[0,np.cumsum(np.bincount(fields,minlength=size))].astype(np.uint32)
    assert int(count.max(initial=0))<=65535
    return {'offset':offset,'target':target,'count':count.astype(np.uint16)}

def prepare(source,y,kind,method,frag,qs):
    state={'frag':frag,'total':np.bincount(y,minlength=M).astype(np.uint32)}
    if method=='SCAN':state.update(words=full_words(source,kind,frag),y=y.copy(),queries=qs)
    elif method=='PACKED':
        state.update(words=native_words(source,kind,frag),y=y.copy(),queries=np.asarray(
            [[mask&((1<<58)-1),mask>>58,value&((1<<58)-1),value>>58] for mask,value in qs],dtype=np.uint64))
    elif method=='BITCACHE':
        words=native_words(source,kind,frag);bits=np.empty((116,len(y)),dtype=np.bool_)
        for b in range(116):bits[b]=((words[:,b//58]>>np.uint64(b%58))&np.uint64(1)).astype(np.bool_)
        literals=np.full((576,2,2),-1,dtype=np.int16)
        for i,(mask,value) in enumerate(qs):
            for j,b in enumerate([b for b in range(116) if mask>>b&1]):literals[i,j]=[b,(value>>b)&1]
        state.update(bits=bits,y=y.copy(),literals=literals)
    else:
        ids=decode_fields(source,kind,frag);groups=[]
        for root in (None,*ROOT_BITS):
            take=np.ones(len(y),dtype=np.bool_)
            if root is not None:
                f,b=bit_location(root);take=((frag[f%3][ids[f]]>>np.uint64(b))&np.uint64(1)).astype(np.bool_)
            groups.append([csr(ids[f,take],y[take],len(frag[f%3])) for f in range(6)])
        state.update(groups=groups,plans=np.asarray([plan(*q) for q in qs],dtype=np.uint32))
    return state

def answer(state,method,i):
    if method=='SCAN':
        mask,value=state['queries'][i]
        branch=np.fromiter(((x&mask)==value for x in state['words']),dtype=np.bool_,count=len(state['words']))
        positive=np.bincount(state['y'][branch],minlength=M).astype(np.uint32)
    elif method=='PACKED':
        mask0,mask1,value0,value1=state['queries'][i];x=state['words']
        branch=((x[:,0]&mask0)==value0)&((x[:,1]&mask1)==value1)
        positive=np.bincount(state['y'][branch],minlength=M).astype(np.uint32)
    elif method=='BITCACHE':
        literals=state['literals'][i];branch=state['bits'][literals[0][0]]==bool(literals[0][1])
        for bit,val in literals[1:]:
            if bit>=0:branch=branch&(state['bits'][bit]==bool(val))
        positive=np.bincount(state['y'][branch],minlength=M).astype(np.uint32)
    else:
        group,field,mask,value=map(int,state['plans'][i]);tab=state['groups'][group][field]
        take=np.flatnonzero((state['frag'][field%3]&np.uint64(mask))==np.uint64(value))
        targets=[];counts=[]
        for f in take:
            lo,hi=tab['offset'][f:f+2];targets.append(tab['target'][lo:hi]);counts.append(tab['count'][lo:hi])
        yy=np.concatenate(targets) if targets else np.empty(0,dtype=np.uint16)
        nn=np.concatenate(counts) if counts else np.empty(0,dtype=np.uint16)
        positive=np.bincount(yy,weights=nn,minlength=M).astype(np.uint32)
    return np.stack([state['total']-positive,positive])

def run_bank(state,method,hashes=False):
    t=time.perf_counter();s=0;digest=[]
    for i in range(576):
        result=answer(state,method,i);s+=int(result.sum(dtype=np.uint64))
        if hashes:digest.append(hashlib.sha256(result.astype('<u4',copy=False).tobytes()).hexdigest())
    return time.perf_counter()-t,s,digest

def object_bytes(obj,seen=None):
    if seen is None:seen=set()
    if id(obj) in seen:return 0
    seen.add(id(obj));n=sys.getsizeof(obj)
    if isinstance(obj,dict):n+=sum(object_bytes(k,seen)+object_bytes(v,seen) for k,v in obj.items())
    elif isinstance(obj,(list,tuple)):n+=sum(object_bytes(v,seen) for v in obj)
    elif isinstance(obj,np.ndarray) and obj.base is not None:n+=object_bytes(obj.base,seen)
    return n

def payload_bytes(obj,seen=None):
    if seen is None:seen=set()
    if id(obj) in seen:return 0
    seen.add(id(obj))
    if isinstance(obj,np.ndarray):return obj.nbytes
    if isinstance(obj,dict):return sum(payload_bytes(v,seen) for v in obj.values())
    if isinstance(obj,(tuple,list)):return sum(payload_bytes(v,seen) for v in obj)
    return 0

def pack(state):
    arrays={'total':state['total'],'plans':state['plans']}
    arrays.update({f'frag_{f}':a for f,a in enumerate(state['frag'])})
    for g,group in enumerate(state['groups']):
        for f,tab in enumerate(group):
            for name,a in tab.items():arrays[f'{g}_{f}_{name}']=a
    return arrays

def unpack(arrays):
    return {'total':arrays['total'],'plans':arrays['plans'],'frag':[arrays[f'frag_{f}'] for f in range(3)],
        'groups':[[{name:arrays[f'{g}_{f}_{name}'] for name in ('offset','target','count')} for f in range(6)] for g in range(3)]}

def compose(left,right):
    assert np.array_equal(left['plans'],right['plans']) and all(np.array_equal(a,b) for a,b in zip(left['frag'],right['frag']))
    total=left['total'].astype(np.uint64)+right['total'];assert int(total.sum())<=N
    groups=[]
    for ga,gb in zip(left['groups'],right['groups']):
        group=[]
        for a,b in zip(ga,gb):
            keys=[];numbers=[]
            for tab in (a,b):
                fi=np.repeat(np.arange(len(tab['offset'])-1),np.diff(tab['offset']).astype(np.int64))
                keys.append(fi*M+tab['target']);numbers.append(tab['count'])
            unique,inverse=np.unique(np.concatenate(keys),return_inverse=True)
            counts=np.bincount(inverse,weights=np.concatenate(numbers)).astype(np.uint32)
            assert int(counts.max(initial=0))<=65535
            offset=np.r_[0,np.cumsum(np.bincount(unique//M,minlength=len(a['offset'])-1))].astype(np.uint32)
            group.append({'offset':offset,'target':(unique%M).astype(np.uint16),'count':counts.astype(np.uint16)})
        groups.append(group)
    return {'total':total.astype(np.uint32),'frag':[f.copy() for f in left['frag']],'plans':left['plans'].copy(),'groups':groups}

def legal_probability(counts):
    h=counts.reshape(2,19,21,28).astype(np.float64);n=h.sum(axis=(1,2,3));nc=h.sum(axis=(2,3));ncv=h.sum(axis=3)
    pc=(nc+64/19)/(n[:,None]+64);pv=(ncv+64/21)/(nc[:,:,None]+64);pt=(h+64/28)/(ncv[:,:,:,None]+64)
    return ((.9/M+.9*pc[:,:,None,None]*pv[:,:,:,None]*pt)/2).reshape(2,M)
