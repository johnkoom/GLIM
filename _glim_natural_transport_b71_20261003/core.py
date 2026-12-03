import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,json,math,struct,itertools
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent.parent
s=importlib.util.spec_from_file_location('fixed_b26',R/'_glim_bit_mask_tree_b26_20261001/run.py');o=importlib.util.module_from_spec(s);s.loader.exec_module(o)
FAMILIES=('TRUE','SHUFFLE','JAMO_BIN','TOKEN_EQUAL');KINDS=('DIRECTED','SWAP','TILT','SINGLE_E','SINGLE_F');GRID=np.linspace(0,.5,5);PAIRS=np.asarray(list(itertools.product(range(5),repeat=2)));TGRID=np.linspace(-math.log(2),math.log(2),5)

def parent(data,train):
    return o.base_model(data,np.asarray(train,dtype=int))
def predict(data,rows,target,tables):
    rows=np.asarray(rows,dtype=int);target=np.asarray(target,dtype=np.uint64);active=data['q'][rows]>=0;p=tables['U'].p(np.zeros(len(rows),dtype=np.uint64),target,o.UNIFORM,1)
    for name in ('c1','c2'):p=tables[name].p(data[name][rows],target,p,16)
    for name in ('u','RECENT'):
        p[active]=tables[name].p(o.addresses(data,name)[rows][active],target[active],p[active],32)
    return p
def source(data,words,rows):
    valid=data['q'][rows]>=0;glyph=np.zeros(len(rows),dtype=int)
    for j in np.flatnonzero(valid):
        word=words[int(data['b'][rows[j]])];assert word and '가'<=word[-1]<='힣';glyph[j]=ord(word[-1])-0xac00
    return valid,glyph
def feature_book(book,token_labels):
    glyph=np.arange(11172);roles=(glyph//588,glyph//28%21,glyph%28);rng=np.random.default_rng(6401);perm=[rng.permutation(n) for n in (19,21,28)];mapped=perm[0][roles[0]]*588+perm[1][roles[1]]*28+perm[2][roles[2]];out={}
    for name,values in (('TRUE',book),('SHUFFLE',book[mapped])):out[name]=np.stack([((values>>np.uint64(bit))&np.uint64(1)).astype(np.int8) for bit in range(58)],axis=1)
    out['JAMO_BIN']=np.stack([((role>>bit)&1).astype(np.int8) for role in roles for bit in range(5)],axis=1);out['TOKEN_EQUAL']=np.stack([(glyph==value).astype(np.int8) for value in token_labels],axis=1)
    return out,[x.tolist() for x in perm]
def cache(data,rows,tables,triples):
    y=data['y'][rows];han=(y>=0xac00)&(y<=0xd7a3);glyph=np.where(han,y-0xac00,0).astype(int);roles=np.stack((glyph//588,glyph//28%21,glyph%28),axis=1);p=predict(data,rows,y,tables);fields={}
    for field,labels in triples.items():
        stride=(588,28,1)[field];columns=[]
        for label in labels:
            target=y.copy();target[han]=(0xac00+glyph[han]+(label-roles[han,field])*stride).astype(np.uint64);columns.append(predict(data,rows,target,tables))
        fields[field]=np.stack(columns,axis=1)
    return dict(p=p,fields=fields,roles=roles,han=han)
def combine(caches):
    return dict(p=sum(x['p'] for x in caches)/len(caches),fields={k:sum(x['fields'][k] for x in caches)/len(caches) for k in caches[0]['fields']},roles=caches[0]['roles'],han=caches[0]['han'])
def affected(ca,active,field,triple):return active&ca['han']&np.isin(ca['roles'][:,field],triple)
def gains(ca,active,field,triple,labels,kind,order):
    indices=[labels.index(value) for value in triple];P=ca['fields'][field][:,indices];a,b,c=P.T;u=GRID[PAIRS[:,0]][None,:];v=GRID[PAIRS[:,1]][None,:]
    if kind=='TILT':
        w1=np.exp(TGRID[PAIRS[:,0]])[None,:];w2=np.exp(TGRID[PAIRS[:,1]])[None,:];mass=(a+b+c)[:,None];den=a[:,None]+b[:,None]*w1+c[:,None]*w2;Q=[mass*a[:,None]/den,mass*b[:,None]*w1/den,mass*c[:,None]*w2/den]
    elif kind=='DIRECTED':
        Q=[(1-u)*a[:,None],(1-v)*(b[:,None]+u*a[:,None]) if order==0 else (1-v)*b[:,None]+u*a[:,None],c[:,None]+v*(b[:,None]+u*a[:,None]) if order==0 else c[:,None]+v*b[:,None]]
    else:
        if order==0:
            aa=(1-u)*a[:,None]+u*b[:,None];bb=(1-u)*b[:,None]+u*a[:,None];Q=[aa,(1-v)*bb+v*c[:,None],(1-v)*c[:,None]+v*bb]
        else:
            bb=(1-v)*b[:,None]+v*c[:,None];cc=(1-v)*c[:,None]+v*b[:,None];Q=[(1-u)*a[:,None]+u*bb,(1-u)*bb+u*a[:,None],cc]
    out=np.zeros((len(ca['p']),25));use=affected(ca,active,field,triple)
    for j,role in enumerate(triple):
        take=use&(ca['roles'][:,field]==role);out[take]=np.log(Q[j][take]/ca['p'][take,None])
    assert np.all(np.isfinite(out));return out
def fee(kind,feature):return (10 if kind.startswith('SINGLE') else 11) if feature<0 else (11 if kind.startswith('SINGLE') else 13)
def packet(model,token_labels):
    if model['identity']:return b''
    kind=model['kind'];feature=model['feature'];family=model['family'];encoded=65535 if feature<0 else token_labels[feature] if family=='TOKEN_EQUAL' else feature;a,b,c=model['triple'];head=struct.pack('<BBBBBBBH',KINDS.index(kind),model['field'],a,b,c,model['order'],FAMILIES.index(family) if family!='ROOT' else 255,encoded);numbers=[]
    for index in model['grid_indices']:
        pair=PAIRS[index];numbers.extend([int(pair[1] if kind=='SINGLE_F' else pair[0])] if kind.startswith('SINGLE') else pair.astype(int).tolist())
    result=head+bytes(numbers);assert len(result)==fee(kind,feature);return result
def initial(family,method):return dict(identity=True,family=family,method=method,score_nats=0.,raw_gain_nats=0.,feature=-1)
def key(model):return (round(model['score_nats'],9),int(model['identity']),-KINDS.index(model.get('kind','DIRECTED')),-model.get('field',0),tuple(-v for v in model.get('triple',[])),-model.get('order',0),-model['feature'],tuple(-v for v in model.get('grid_indices',[])))
def fit(data,rows,active,sourceglyph,featurebooks,ca,triples):
    docs=data['doc'][rows];models={(family,method):initial(family,method) for family in FAMILIES+('ROOT',) for method in ('DIRECTED','SWAP','TILT','SINGLE')};eligible={};X={};support={}
    for family in FAMILIES:
        values=featurebooks[family][sourceglyph];matrix=values.T.astype(float);matrix[:,~active]=0.;eligible[family]=[];X[family]=matrix;support[family]=[]
        for f in range(values.shape[1]):
            counts=[int(np.sum(active&(values[:,f]==j))) for j in (0,1)];nd=[len(np.unique(docs[active&(values[:,f]==j)])) for j in (0,1)];ok=min(counts)>=128 and min(nd)>=8;support[family].append(dict(feature=f,N=counts,docs=nd,eligible=ok))
            if ok:eligible[family].append(f)
    candidates=[]
    for field,labels in triples.items():
        for triple in itertools.permutations(labels):
            for basekind in ('DIRECTED','SWAP','TILT'):
                for order in (0,1) if basekind!='TILT' else (0,):
                    g=gains(ca,active,field,triple,labels,basekind,order);total=g.sum(axis=0);variants=[(basekind,np.arange(25))]
                    if basekind=='DIRECTED':variants += [('SINGLE_E',np.flatnonzero(PAIRS[:,1]==0)),('SINGLE_F',np.flatnonzero(PAIRS[:,0]==0))]
                    branch={family:X[family]@g for family in FAMILIES}
                    for kind,columns in variants:
                        method='SINGLE' if kind.startswith('SINGLE') else kind
                        for family in FAMILIES+('ROOT',):
                            features=eligible[family] if family!='ROOT' else [-1]
                            for feature in features:
                                if feature<0:scores=total[None,:]
                                else:one=branch[family][feature];scores=np.stack((total-one,one))
                                best=columns[np.argmax(scores[:,columns],axis=1)];raw=float(sum(scores[j,i] for j,i in enumerate(best)));model=dict(identity=False,family=family,method=method,kind=kind,field=field,triple=list(triple),order=order,feature=feature,grid_indices=best.astype(int).tolist(),raw_gain_nats=raw,score_nats=raw-fee(kind,feature)*8*math.log(2),packet_bytes=fee(kind,feature));candidates.append(dict(family=family,method=method,kind=kind,field=field,triple=list(triple),order=order,feature=feature,grid_indices=model['grid_indices'],raw_gain_nats=raw,score_nats=model['score_nats']))
                                if key(model)>key(models[family,method]):models[family,method]=model
    return list(models.values()),candidates,support
def probability(model,ca,active,sourceglyph,featurebooks,triples):
    if model['identity']:return ca['p'].copy()
    kind=model['kind'];base='DIRECTED' if kind.startswith('SINGLE') else kind;g=gains(ca,active,model['field'],model['triple'],triples[model['field']],base,model['order']);leaf=np.zeros(len(active),dtype=int) if model['feature']<0 else featurebooks[model['family']][sourceglyph,model['feature']];ix=np.asarray(model['grid_indices'])[leaf];return ca['p']*np.exp(g[np.arange(len(active)),ix])
