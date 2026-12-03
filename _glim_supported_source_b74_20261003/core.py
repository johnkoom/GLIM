import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json,hashlib,importlib.util,itertools,math,struct
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;R=H.parent;B=R/'_glim_natural_transport_b71_20261003'
spec=importlib.util.spec_from_file_location('parent_b71',B/'core.py');c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)
spec=importlib.util.spec_from_file_location('codec_b73',R/'_glim_supported_transport_b73_20261003/kernel.py');native=importlib.util.module_from_spec(spec);spec.loader.exec_module(native)
FAMILIES=c.FAMILIES;METHODS=('DIRECTED','SWAP','SINGLE','UNCOND');KINDS=('DIRECTED','SWAP','SINGLE_E','SINGLE_F','UNCOND');GRID=c.GRID;PAIRS=c.PAIRS
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load(path):return json.loads(Path(path).read_text(encoding='utf8'))
def write(name,obj):(H/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')
def verify():
    for e in load(H/'LOCK.json')['files']:assert sha(e['path'])==e['sha256'],e
def ca(name):
    z=dict(np.load(B/name));return dict(p=z['p'],roles=z['roles'],han=z['han'],fields={f:z['field'+str(f)] for f in range(3)})
def inputs(with_eval=True):
    data,words,meta=c.o.dataset();reg=load(B/'REGISTRY.json');par=dict(np.load(B/'PARENTS.npz'));parents=[]
    for i in (0,1):
        tables={}
        for name in ('U','c1','c2','u','RECENT','PAIR'):
            table=object.__new__(c.o.Table)
            for attr in ('address','total','key','count'):setattr(table,attr,par[f'parent{i}_{name}_{attr}'])
            tables[name]=table
        parents.append(tables)
    return dict(data=data,words=words,reg=reg,parents=parents,train=dict(np.load(B/'TRAIN_ROWS.npz')),ev=dict(np.load(B/'EVAL_ROWS.npz')) if with_eval else None,tc=ca('TRAIN_CACHE.npz'),ec=[ca('EVAL_CACHE_0.npz'),ca('EVAL_CACHE_1.npz')] if with_eval else None,books=dict(np.load(B/'FEATURES.npz')),triples={int(k):v for k,v in reg['triples'].items()},parent_array_bytes=sum(a.nbytes for a in par.values()))
def maps(state):
    codec=native.Codec(c.o.encode_syllable);out={}
    for f,labels in state['triples'].items():
        lo,hi,_,_=native.FIELDS[f];mask=((1<<(hi-lo))-1)<<lo;columns=[]
        for label in labels:
            fragment=codec.fragments[f][label]<<lo;columns.append(np.asarray([codec.inverse[(int(word)&~mask)|fragment] for word in codec.words],dtype=np.int32))
        out[f]=np.stack(columns,axis=1)
    return codec,out
def support_cache(state,archive,tables,mate):
    y=archive['y'];han=(y>=0xac00)&(y<=0xd7a3);glyph=np.where(han,y-0xac00,0).astype(int);rows=archive['rows'];out={}
    for f in state['triples']:
        columns=[]
        for j in range(3):
            target=y.copy();target[han]=0xac00+mate[f][glyph[han],j];count,_=tables['c2'].lookup(state['data']['c2'][rows],target);columns.append(count)
        out[f]=np.stack(columns,axis=1)
    return out
def fee(kind,feature):return c.fee(kind,feature)
def initial(family,method):return c.initial(family,method)
def key(m):return (round(m['score_nats'],9),int(m['identity']),-KINDS.index(m.get('kind','DIRECTED')),-m.get('field',0),tuple(-v for v in m.get('triple',[])),-m.get('order',0),-m['feature'],tuple(-v for v in m.get('grid_indices',[])))
def gains(cache,counts,active,field,triple,labels,kind,order):
    ix=[labels.index(v) for v in triple];a,b,d=cache['fields'][field][:,ix].T;u=GRID[PAIRS[:,0]][None,:];v=GRID[PAIRS[:,1]][None,:]
    if kind!='UNCOND':u=u*(counts[field][:,ix[1]]==0)[:,None];v=v*(counts[field][:,ix[2]]==0)[:,None]
    if kind in ('DIRECTED','UNCOND'):
        Q=[(1-u)*a[:,None],(1-v)*(b[:,None]+u*a[:,None]) if order==0 else (1-v)*b[:,None]+u*a[:,None],d[:,None]+v*(b[:,None]+u*a[:,None]) if order==0 else d[:,None]+v*b[:,None]]
    else:
        if order==0:
            aa=(1-u)*a[:,None]+u*b[:,None];bb=(1-u)*b[:,None]+u*a[:,None];Q=[aa,(1-v)*bb+v*d[:,None],(1-v)*d[:,None]+v*bb]
        else:
            bb=(1-v)*b[:,None]+v*d[:,None];dd=(1-v)*d[:,None]+v*b[:,None];Q=[(1-u)*a[:,None]+u*bb,(1-u)*bb+u*a[:,None],dd]
    out=np.zeros((len(cache['p']),25));use=c.affected(cache,active,field,triple)
    for j,role in enumerate(triple):
        take=use&(cache['roles'][:,field]==role);out[take]=np.log(Q[j][take]/cache['p'][take,None])
    assert np.all(np.isfinite(out));return out
def fit(state,counts):
    train=state['train'];active=train['active'];source=train['source'];models={(f,m):initial(f,m) for f in FAMILIES+('ROOT',) for m in METHODS};support=load(B/'SOURCE_ELIGIBILITY.json');X={};eligible={}
    for family in FAMILIES:
        values=state['books'][family][source];matrix=values.T.astype(float);matrix[:,~active]=0.;X[family]=matrix;eligible[family]=[v['feature'] for v in support[family] if v['eligible']]
    records=[]
    for field,labels in state['triples'].items():
        for triple in itertools.permutations(labels):
            for kind in ('DIRECTED','SWAP','UNCOND'):
                for order in (0,1):
                    g=gains(state['tc'],counts,active,field,triple,labels,kind,order);total=g.sum(axis=0);branches={family:X[family]@g for family in FAMILIES};variants=[(kind,np.arange(25))]
                    if kind=='DIRECTED':variants.extend([('SINGLE_E',np.flatnonzero(PAIRS[:,1]==0)),('SINGLE_F',np.flatnonzero(PAIRS[:,0]==0))])
                    for variant,columns in variants:
                        method='SINGLE' if variant.startswith('SINGLE') else variant
                        for family in FAMILIES+('ROOT',):
                            for feature in eligible[family] if family!='ROOT' else [-1]:
                                scores=total[None,:] if feature<0 else np.stack((total-branches[family][feature],branches[family][feature]));best=columns[np.argmax(scores[:,columns],axis=1)];raw=float(sum(scores[j,i] for j,i in enumerate(best)));m=dict(identity=False,family=family,method=method,kind=variant,field=field,triple=list(triple),order=order,feature=feature,grid_indices=best.astype(int).tolist(),raw_gain_nats=raw,score_nats=raw-fee(variant,feature)*8*math.log(2),packet_bytes=fee(variant,feature));records.append(m)
                                if key(m)>key(models[family,method]):models[family,method]=m
    return list(models.values()),records,support
def probability(m,cache,counts,archive,state):
    if m['identity']:return cache['p'].copy()
    kind='DIRECTED' if m['kind'].startswith('SINGLE') else m['kind'];g=gains(cache,counts,archive['active'],m['field'],m['triple'],state['triples'][m['field']],kind,m['order']);leaf=np.zeros(len(cache['p']),int) if m['feature']<0 else state['books'][m['family']][archive['source'],m['feature']];index=np.asarray(m['grid_indices'])[leaf];return cache['p']*np.exp(g[np.arange(len(leaf)),index])
def packet(m,tokens):
    if m['identity']:return b''
    f=m['feature'];kind=m['kind'];encoded=65535 if f<0 else tokens[f] if m['family']=='TOKEN_EQUAL' else f;head=struct.pack('<BBBBBBBH',KINDS.index(kind),m['field'],*m['triple'],m['order'],FAMILIES.index(m['family']) if m['family']!='ROOT' else 255,encoded);rates=[]
    for ix in m['grid_indices']:
        pair=PAIRS[ix];rates.extend([int(pair[1] if kind=='SINGLE_F' else pair[0])] if kind.startswith('SINGLE') else pair.astype(int).tolist())
    b=head+bytes(rates);assert len(b)==fee(kind,f);return b
