import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,math
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent.parent
s=importlib.util.spec_from_file_location('b63_fixed',R/'_glim_nested_source_credit_b63_20261003/core.py');old=importlib.util.module_from_spec(s);s.loader.exec_module(old);o=old.o;prev=old.prev
FAMILIES=('TRUE','SHUFFLE','JAMO_BIN','JAMO_OH')

def features(book):
    book=np.asarray(book,dtype=np.uint64)
    offset=np.arange(11172);roles=(offset//588,offset//28%21,offset%28);rng=np.random.default_rng(6401);perm=[rng.permutation(n) for n in (19,21,28)];mapped=perm[0][roles[0]]*588+perm[1][roles[1]]*28+perm[2][roles[2]];out={};desc={}
    for k in range(3):
        for family in FAMILIES:
            columns=[];labels=[]
            if family in ('TRUE','SHUFFLE'):
                source=book if family=='TRUE' else book[mapped]
                for j,(name,lo,hi,K,stride) in enumerate(prev.c.old.FIELDS):
                    if j==k:continue
                    for bit in range(lo,hi):columns.append(((source>>np.uint64(bit))&np.uint64(1)).astype(np.int8));labels.append(dict(type='BIT',bit=bit))
            else:
                for j,K in enumerate((19,21,28)):
                    if j==k:continue
                    for value in range(5 if family=='JAMO_BIN' else K):columns.append(((roles[j]>>value)&1).astype(np.int8) if family=='JAMO_BIN' else (roles[j]==value).astype(np.int8));labels.append(dict(type=family,role=j,value=value))
            key=str(k)+'_'+family;out[key]=np.stack(columns,axis=1);desc[key]=labels
    return out,desc,[p.tolist() for p in perm]

def q(G,H,w):return float(np.sum(G*w-.5*(H+.5)*w*w))

def learn(G,H,N,values):
    g=G.sum(axis=0);h=H.sum(axis=0);w=np.clip(g/(h+.5),-1,1);baseline=dict(feature=-1,invert=0,leaf_G=[g.tolist()],leaf_H=[h.tolist()],leaf_N=[N.sum(axis=0).tolist()],w=[w.tolist()],Q=q(g,h,w));candidates=[];seen=set()
    for j in range(values.shape[1]):
        invert=int(values[0,j]) if len(values) else 0;v=values[:,j]^invert;signature=tuple(map(int,v))
        if signature in seen:continue
        seen.add(signature);stats=[]
        for side in (0,1):
            use=v==side
            if int(use.sum())<2:break
            gg=G[use].sum(axis=0);hh=H[use].sum(axis=0);nn=N[use].sum(axis=0)
            if min(nn)<64:break
            ww=np.clip(gg/(hh+.5),-1,1);stats.append((gg,hh,nn,ww))
        if len(stats)!=2:continue
        candidates.append(dict(feature=j,invert=invert,leaf_G=[x[0].tolist() for x in stats],leaf_H=[x[1].tolist() for x in stats],leaf_N=[x[2].tolist() for x in stats],w=[x[3].tolist() for x in stats],Q=sum(q(x[0],x[1],x[3]) for x in stats)))
    penalty=math.log(len(candidates)+1);baseline.update(score=baseline['Q'],rounded_score=round(baseline['Q'],9));pool=[baseline]
    for x in candidates:x.update(score=x['Q']-penalty,rounded_score=round(x['Q']-penalty,9));pool.append(x)
    best=max(pool,key=lambda x:(x['rounded_score'],-x['feature']));return dict(**best,feasible_partitions=len(candidates),search_penalty_nats=penalty,baseline_Q=baseline['Q'],candidate_training=[dict(feature=x['feature'],invert=x['invert'],Q=x['Q'],rounded_score=x['rounded_score']) for x in candidates])

def summaries(entries):
    out={}
    for par in prev.PARENTS:
        es=[e for e in entries if e['parent']==par and e['support_eligible']];d=dict(supported_laws=len(es),families={});out[par]=d
        for family in FAMILIES:
            d['families'][family]=dict(median_gain_per_event=float(np.median([e['gains'][family]/e['N'] for e in es])),median_minus_SHARED_per_event=float(np.median([(e['gains'][family]-e['reference_SHARED_BOTH_gain_bits'])/e['N'] for e in es])),split_docmodels=sum(m['feature']>=0 for e in es for m in e['models'][family]),band_coefficient_count=sum(2*len(m['w']) for e in es for m in e['models'][family]))
        d['TRUE_minus_controls']={f:float(np.median([(e['gains']['TRUE']-e['gains'][f])/e['N'] for e in es])) for f in FAMILIES[1:]};d['median_TRUE_minus_PRIVATE_BOTH_per_event']=float(np.median([(e['gains']['TRUE']-e['reference_PRIVATE_BOTH_gain_bits'])/e['N'] for e in es]))
    d=out['RECENT']['families']['TRUE'];a=d['median_gain_per_event']>0;b=d['median_minus_SHARED_per_event']>0;criteria=dict(TRUE_positive=bool(a),TRUE_above_SHARED=bool(b));return out,criteria,'LIMITED_ONE_PREDICATE_SHARING' if a and b else 'NO_GAIN_IN_ONE_PREDICATE_SCOPE'

def compile_states(pair_states,values):
    out=[]
    for states in pair_states:
        G=np.asarray([s['G'] for s in states],dtype=float).reshape(-1,2);H=np.asarray([s['H'] for s in states],dtype=float).reshape(-1,2);N=np.asarray([s['N'] for s in states],dtype=int).reshape(-1,2);out.append(learn(G,H,N,values))
    return out

def leaf_read(model,family,field,glyph,book,permutations,descriptors):
    glyph=np.asarray(glyph,dtype=np.int64);book=np.asarray(book,dtype=np.uint64)
    if model['feature']<0:return np.zeros(len(glyph),dtype=np.int8)
    d=descriptors[str(field)+'_'+family][model['feature']]
    if d['type']=='BIT':
        indices=glyph
        if family=='SHUFFLE':indices=np.asarray(permutations[0])[glyph//588]*588+np.asarray(permutations[1])[glyph//28%21]*28+np.asarray(permutations[2])[glyph%28]
        v=((book[indices]>>np.uint64(d['bit']))&np.uint64(1)).astype(np.int8)
    else:
        role=(glyph//(588,28,1)[d['role']])%(19,21,28)[d['role']];v=((role>>d['value'])&1).astype(np.int8) if d['type']=='JAMO_BIN' else (role==d['value']).astype(np.int8)
    return v^model['invert']

def synthetic():
    G=np.asarray([[120,120],[120,120],[-120,-120],[-120,-120]],dtype=float);H=np.full((4,2),250.);N=np.full((4,2),1000);values=np.asarray([[0,0],[0,1],[1,0],[1,1]],dtype=np.int8);positive=learn(G,H,N,values);null=learn(np.zeros_like(G),H,N,values)
    for name,model in (('POSITIVE',positive),('NULL',null)):
        scores=[]
        for group in range(4):
            leaf=0 if model['feature']<0 else int(values[group,model['feature']])^model['invert'];count=500 if name=='NULL' else 620 if group<2 else 380
            for src in range(2):
                v=model['w'][leaf][src];den=.5*math.exp(v)+.5;scores.append((count*v-1000*math.log(den))/math.log(2))
        model['held_gain_bits']=math.fsum(scores)
    assert positive['feature']==0 and positive['held_gain_bits']>0 and null['feature']==-1 and abs(null['held_gain_bits'])<1e-9;return dict(POSITIVE=positive,NULL=null)
