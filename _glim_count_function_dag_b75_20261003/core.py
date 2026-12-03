import os
for variable in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[variable]='1'
import hashlib,json,math,importlib.util,sys
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;R=H.parent;B=R/'_glim_natural_transport_b71_20261003'
spec=importlib.util.spec_from_file_location('encoder',R/'glim_encoder.py');encoder=importlib.util.module_from_spec(spec);spec.loader.exec_module(encoder)
RADIX=1<<21;FLAG=1<<31;FAMILIES=('TRUE','JAMO','TOKEN','SHUFFLE');LAYERS=('U','c1','c2','u','RECENT','PAIR')
def load(name):return json.loads((H/name).read_text(encoding='utf8'))
def write(name,value):(H/name).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf8')
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def verify():
    for e in load('LOCK.json')['files']:assert sha(e['path'])==e['sha256'],e['path']
def dtype(maximum):return np.uint16 if maximum<=65535 else np.uint32 if maximum<2**32 else np.uint64
def fragments():
    return [np.asarray([(int(encoder.encode_syllable(chr(0xac00+i*stride)),2)>>lo)&((1<<(hi-lo))-1) for i in range(size)],np.uint64) for lo,hi,size,stride in ((37,58,19,588),(23,37,21,28),(0,23,28,1))]
def encode(glyph,family,frag,shuffle=None):
    g=np.asarray(glyph,np.uint64)
    if family=='TOKEN':return g
    if family=='JAMO':return ((g//588)<<10)|((g//28%21)<<5)|(g%28)
    if family=='SHUFFLE':return shuffle[g.astype(int)]
    return (frag[0][(g//588).astype(int)]<<37)|(frag[1][(g//28%21).astype(int)]<<23)|frag[2][(g%28).astype(int)]
def source():
    z=dict(np.load(B/'PARENTS.npz'));out={};frequency=np.zeros(11172,np.int64)
    for parent in (0,1):
        for layer in LAYERS:
            prefix=f'parent{parent}_{layer}_';address=z[prefix+'address'];total=z[prefix+'total'];key=z[prefix+'key'];count=z[prefix+'count'];idx=(key//RADIX).astype(int);y=(key%RADIX).astype(np.uint32)
            assert np.all(idx<len(address)) and np.all(count>0)
            assert np.array_equal(np.bincount(idx,weights=count,minlength=len(address)).astype(np.int64),total)
            han=(y>=0xac00)&(y<=0xd7a3)
            out[f'{parent}/{layer}']=dict(address=address.astype(np.uint64),total=total.astype(dtype(int(total.max()))),idx=idx,y=y,count=count,han=han)
            if layer=='U':frequency[(y[han]-0xac00).astype(int)]+=count[han]
    frag=fragments();book=encode(np.arange(11172),'TRUE',frag);shuffle=book.copy();rng=np.random.default_rng(7501)
    for f in np.unique(frequency):
        positions=np.flatnonzero(frequency==f);shuffle[positions]=book[rng.permutation(positions)]
    assert len(set(map(int,shuffle)))==11172
    return out,frag,shuffle,frequency
def csr(rows,target,count,n):
    counts=np.bincount(rows,minlength=n);offset=np.r_[0,np.cumsum(counts)].astype(np.uint32)
    assert int(offset[-1])==len(target)
    return dict(offset=offset,target=target,count=count.astype(dtype(int(count.max()) if len(count) else 0)))
def make_direct(table):
    h=table['han'];n=len(table['address'])
    return dict(address=table['address'],total=table['total'],han=csr(table['idx'][h],(table['y'][h]-0xac00).astype(np.uint16),table['count'][h],n),other=csr(table['idx'][~h],table['y'][~h],table['count'][~h],n))
def find_rows(table,address):
    address=np.asarray(address,np.uint64);i=np.searchsorted(table['address'],address);safe=np.minimum(i,len(table['address'])-1);return np.where((i<len(table['address']))&(table['address'][safe]==address),i,-1)
def csr_read(data,row,target):
    out=np.zeros(len(row),np.uint64);valid=row>=0
    if not np.any(valid):return out
    where=np.flatnonzero(valid);r=row[where];y=target[where];lo=data['offset'][r].astype(np.int64);end=data['offset'][r+1].astype(np.int64);hi=end.copy()
    while np.any(lo<hi):
        active=np.flatnonzero(lo<hi);mid=(lo[active]+hi[active])//2;smaller=data['target'][mid]<y[active];lo[active]=np.where(smaller,mid+1,lo[active]);hi[active]=np.where(smaller,hi[active],mid)
    active=np.flatnonzero(lo<end)
    good=active[data['target'][lo[active]]==y[active]];out[where[good]]=data['count'][lo[good]]
    return out
def valid_symbols(target):
    y=np.asarray(target)
    if y.dtype.kind not in 'iu' or np.any(y<0) or np.any(y>0x110000) or np.any((y>=0xd800)&(y<=0xdfff)):raise ValueError('Illegal Unicode/EOS symbol')
    return y.astype(np.uint32)
def direct_read(table,address,target):
    y=valid_symbols(target);row=find_rows(table,address);h=(y>=0xac00)&(y<=0xd7a3);out=np.zeros(len(y),np.uint64)
    out[h]=csr_read(table['han'],row[h],(y[h]-0xac00).astype(np.uint16));out[~h]=csr_read(table['other'],row[~h],y[~h]);return out
class Pool:
    def __init__(self,width):self.width=width;self.nodes=[];self.unique={};self.values=[];self.terminals={};self.leaf(0)
    def leaf(self,value):
        if not isinstance(value,(int,np.integer)) or value<0 or value>=2**64:raise ValueError('Count must be exact uint64')
        v=int(value)
        if v not in self.terminals:
            assert len(self.values)<FLAG;self.terminals[v]=FLAG+len(self.values);self.values.append(v)
        return self.terminals[v]
    def node(self,bit,low,high):
        if low==high:return low
        key=(bit,low,high)
        if key not in self.unique:
            assert len(self.nodes)<FLAG;self.unique[key]=len(self.nodes);self.nodes.append(key)
        return self.unique[key]
    def build(self,pairs,bit=None):
        if not pairs:return self.leaf(0)
        b=self.width-1 if bit is None else bit
        if b<0:
            assert len(pairs)==1;return self.leaf(pairs[0][1])
        low=[p for p in pairs if not (p[0]>>b)&1];high=[p for p in pairs if (p[0]>>b)&1]
        return self.node(b,self.build(low,b-1),self.build(high,b-1))
    def set(self,root,code,value,bit=None):
        if not 0<=code<2**self.width:raise ValueError('Code outside domain')
        b=self.width-1 if bit is None else bit
        if b<0:return self.leaf(value)
        if root<FLAG and self.nodes[root][0]==b:_,lo,hi=self.nodes[root]
        else:lo=hi=root
        if (code>>b)&1:hi=self.set(hi,code,value,b-1)
        else:lo=self.set(lo,code,value,b-1)
        return self.node(b,lo,hi)
    def add(self,left,right,memo=None):
        memo={} if memo is None else memo
        key=(left,right)
        if key in memo:return memo[key]
        if left>=FLAG and right>=FLAG:return self.leaf(self.values[left-FLAG]+self.values[right-FLAG])
        lb=-1 if left>=FLAG else self.nodes[left][0];rb=-1 if right>=FLAG else self.nodes[right][0];bit=max(lb,rb)
        _,ll,lh=self.nodes[left] if lb==bit else (bit,left,left);_,rl,rh=self.nodes[right] if rb==bit else (bit,right,right)
        result=self.node(bit,self.add(ll,rl,memo),self.add(lh,rh,memo));memo[key]=result;return result
    def pack(self):
        a=np.asarray(self.nodes,np.uint64).reshape(-1,3)
        return dict(bit=a[:,0].astype(np.uint8),low=a[:,1].astype(np.uint32),high=a[:,2].astype(np.uint32),values=np.asarray(self.values,dtype=dtype(max(self.values))))
def walk(pool,roots,code):
    roots=np.asarray(roots,np.uint32).copy();code=np.asarray(code,np.uint64)
    while np.any(roots<FLAG):
        active=np.flatnonzero(roots<FLAG);node=roots[active];side=(code[active]>>pool['bit'][node].astype(np.uint64))&1;roots[active]=np.where(side,pool['high'][node],pool['low'][node])
    return pool['values'][(roots.astype(np.uint64)-FLAG).astype(int)].astype(np.uint64)
def dag_read(table,pool,address,target,family,frag,shuffle):
    y=valid_symbols(target);row=find_rows(table,address);h=(y>=0xac00)&(y<=0xd7a3);out=np.zeros(len(y),np.uint64);good=h&(row>=0)
    out[good]=walk(pool,table['roots'][row[good]],encode(y[good]-0xac00,family,frag,shuffle));out[~h]=csr_read(table['other'],row[~h],y[~h]);return out
def payload(value):
    if isinstance(value,np.ndarray):return value.nbytes
    if isinstance(value,dict):return sum(payload(v) for v in value.values())
    if isinstance(value,(list,tuple)):return sum(payload(v) for v in value)
    return 0
def resident(value,seen=None):
    seen=set() if seen is None else seen
    if id(value) in seen:return 0
    seen.add(id(value));size=sys.getsizeof(value)
    if isinstance(value,dict):size+=sum(resident(k,seen)+resident(v,seen) for k,v in value.items())
    elif isinstance(value,(list,tuple)):size+=sum(resident(v,seen) for v in value)
    if isinstance(value,np.ndarray) and value.base is not None:size+=resident(value.base,seen)
    return size
def save_state(family,pool,tables,frag,shuffle):
    arrays={'pool_'+k:v for k,v in pool.items()}
    for name,t in tables.items():
        prefix=name.replace('/','_')+'_';arrays[prefix+'address']=t['address'];arrays[prefix+'total']=t['total'];arrays[prefix+'roots']=t['roots']
        for k,v in t['other'].items():arrays[prefix+'other_'+k]=v
    if family=='TRUE':
        for i,f in enumerate(frag):arrays['fragment'+str(i)]=f
    if family=='SHUFFLE':arrays['shuffle']=shuffle
    np.savez_compressed(H/(family+'_STATE.npz'),**arrays)
def load_state(family):
    z=dict(np.load(H/(family+'_STATE.npz')));pool={k:z['pool_'+k] for k in ('bit','low','high','values')};tables={}
    for parent in (0,1):
        for layer in LAYERS:
            name=f'{parent}/{layer}';prefix=name.replace('/','_')+'_';tables[name]={k:z[prefix+k] for k in ('address','total','roots')};tables[name]['other']={k:z[prefix+'other_'+k] for k in ('offset','target','count')}
    frag=[z['fragment'+str(i)] for i in range(3)] if family=='TRUE' else fragments();shuffle=z.get('shuffle');return pool,tables,frag,shuffle
