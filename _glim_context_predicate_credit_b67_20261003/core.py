import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import importlib.util,math
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent.parent
s=importlib.util.spec_from_file_location('b64_native',R/'_glim_one_predicate_domains_b64_20261003/core.py');old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
o=old.o;prev=old.prev;FAMILIES=old.FAMILIES;PROTOCOLS=('CROSSED','REFINED')

def features(book):
    book=np.asarray(book,dtype=np.uint64);glyph=np.arange(11172);roles=(glyph//588,glyph//28%21,glyph%28);rng=np.random.default_rng(6401);perms=[rng.permutation(n) for n in (19,21,28)];mapped=perms[0][roles[0]]*588+perms[1][roles[1]]*28+perms[2][roles[2]];out={};desc={}
    for family in FAMILIES:
        columns=[];labels=[]
        if family in ('TRUE','SHUFFLE'):
            for bit in range(58):columns.append((((book if family=='TRUE' else book[mapped])>>np.uint64(bit))&np.uint64(1)).astype(np.int8));labels.append(dict(type='BIT',bit=bit))
        else:
            for role,size in enumerate((19,21,28)):
                for value in range(5 if family=='JAMO_BIN' else size):columns.append(((roles[role]>>value)&1).astype(np.int8) if family=='JAMO_BIN' else (roles[role]==value).astype(np.int8));labels.append(dict(type=family,role=role,value=value))
        out[family]=np.stack(columns,axis=1);desc[family]=labels
    return out,desc,[p.tolist() for p in perms]

def leaf_read(model,family,glyph,book,perms,desc):
    glyph=np.asarray(glyph,dtype=np.int64)
    if model['feature']<0:return np.zeros(len(glyph),dtype=int)
    d=desc[family][model['feature']]
    if d['type']=='BIT':
        ix=glyph
        if family=='SHUFFLE':ix=np.asarray(perms[0])[glyph//588]*588+np.asarray(perms[1])[glyph//28%21]*28+np.asarray(perms[2])[glyph%28]
        v=((np.asarray(book,dtype=np.uint64)[ix]>>np.uint64(d['bit']))&np.uint64(1)).astype(np.int8)
    else:
        value=glyph//(588,28,1)[d['role']]%(19,21,28)[d['role']];v=((value>>d['value'])&1).astype(np.int8) if d['type']=='JAMO_BIN' else (value==d['value']).astype(np.int8)
    return v^model['invert']

def model(case,leaf,reachable,feature,invert):
    count=1 if feature<0 else 2;key=leaf*2+case['source'];G=np.bincount(key,weights=np.where(case['t'],case['z'],-case['b']),minlength=count*2).reshape(count,2);H=np.bincount(key,weights=case['b']*case['z'],minlength=count*2).reshape(count,2);N=np.bincount(key,minlength=count*2).reshape(count,2);w=np.clip(G/(H+.5),-1,1)
    return dict(feature=feature,invert=invert,leaf_G=G.tolist(),leaf_H=H.tolist(),leaf_N=N.tolist(),reachable=reachable.astype(int).tolist(),w=w.tolist(),Q=old.q(G,H,w))

def learn(case,values,protocol):
    source_all=(np.arange(11172)%28>0).astype(int);baseline=model(case,np.zeros(len(case['t']),dtype=int),np.ones((1,2),dtype=bool),-1,0);pool=[];seen=set();rejected_impossible=0
    for feature in range(values.shape[1]):
        invert=int(values[case['glyph'][0],feature]);whole=values[:,feature]^invert;leaf=whole[case['glyph']];signature=leaf.tobytes()
        if signature in seen:continue
        seen.add(signature);reachable=np.asarray([[bool(np.any((whole==side)&(source_all==src))) for src in range(2)] for side in (0,1)]);m=model(case,leaf,reachable,feature,invert);N=np.asarray(m['leaf_N'])
        if protocol=='CROSSED' and not reachable.all():rejected_impossible+=1
        if any(len(np.unique(case['frame'][leaf==side]))<2 or N[side].sum()<128 for side in (0,1)):continue
        if protocol=='CROSSED':
            if np.min(N)<64:continue
        else:
            assert np.all(N[~reachable]==0)
            if np.any(N[reachable]<64):continue
        pool.append(m)
    penalty=math.log(len(pool)+1);baseline.update(score=baseline['Q'],rounded_score=round(baseline['Q'],9))
    for m in pool:m.update(score=m['Q']-penalty,rounded_score=round(m['Q']-penalty,9))
    best=max([baseline]+pool,key=lambda m:(m['rounded_score'],-m['feature']))
    return dict(**best,search_penalty_nats=penalty,feasible_partitions=len(pool),rejected_structurally_impossible_crossed=rejected_impossible,baseline_Q=baseline['Q'],candidate_training=pool)

def compile_outer(cases,values,protocol):return [learn(case,values,protocol) for case in cases]

def summaries(entries):
    out={}
    for parent in prev.PARENTS:
        es=[e for e in entries if e['parent']==parent];families={};out[parent]=dict(supported_laws=len(es),families=families)
        for family in FAMILIES:
            families[family]={}
            for protocol in PROTOCOLS:
                families[family][protocol]=dict(median_gain_per_event=float(np.median([e['gains'][protocol][family]/e['N'] for e in es])),median_minus_SHARED_per_event=float(np.median([(e['gains'][protocol][family]-e['reference_SHARED'])/e['N'] for e in es])),median_minus_OUTPUT_TRUE_per_event=float(np.median([(e['gains'][protocol][family]-e['reference_OUTPUT_TRUE'])/e['N'] for e in es])),median_minus_PRIVATE_per_event=float(np.median([(e['gains'][protocol][family]-e['reference_PRIVATE'])/e['N'] for e in es])),split_docmodels=sum(m['feature']>=0 for e in es for m in e['models'][protocol][family]),stored_band_coefficient_count=sum(2*len(m['w']) for e in es for m in e['models'][protocol][family]),reachable_band_coefficient_count=sum(int(np.asarray(m['reachable']).sum()) for e in es for m in e['models'][protocol][family]))
        out[parent]['median_REFINED_TRUE_minus_CROSSED_TRUE_per_event']=float(np.median([(e['gains']['REFINED']['TRUE']-e['gains']['CROSSED']['TRUE'])/e['N'] for e in es]));out[parent]['REFINED_TRUE_minus_controls']={f:float(np.median([(e['gains']['REFINED']['TRUE']-e['gains']['REFINED'][f])/e['N'] for e in es])) for f in FAMILIES[1:]}
    d=out['RECENT']['families']['TRUE']['REFINED'];criteria=dict(REFINED_TRUE_positive=d['median_gain_per_event']>0,REFINED_TRUE_above_SHARED=d['median_minus_SHARED_per_event']>0,REFINED_TRUE_above_OUTPUT_TRUE=d['median_minus_OUTPUT_TRUE_per_event']>0)
    return out,criteria,'LIMITED_CONTEXT_PREDICATE_CREDIT' if all(criteria.values()) else 'NO_GAIN_IN_CONTEXT_PREDICATE_SCOPE'

def fixture(name):
    glyphs=(0,1,588,589) if name=='CONTEXT' else (0,1,2);frame=[];glyph=[];t=[]
    for pair in range(4):
        for g in glyphs:
            target=50 if name=='NULL' or name=='CODA_REFINEMENT' and g==0 else 80 if name=='CONTEXT' and g<588 or name=='CODA_REFINEMENT' and g==1 else 20
            frame.extend([pair]*100);glyph.extend([g]*100);t.extend([1]*target+[0]*(100-target))
    glyph=np.asarray(glyph,dtype=int);n=len(glyph);return dict(glyph=glyph,frame=np.asarray(frame,dtype=int),source=(glyph%28>0).astype(int),t=np.asarray(t),b=np.full(n,.5),z=np.full(n,.5))

def synthetic(values):
    out={}
    for name in ('CONTEXT','CODA_REFINEMENT','NULL'):
        case=fixture(name);out[name]={protocol:learn(case,values,protocol) for protocol in PROTOCOLS};held=fixture(name);held['t']=held['t'].reshape(-1,100)[:,::-1].reshape(-1);scores={}
        for protocol in PROTOCOLS:
            m=out[name][protocol];leaf=np.zeros(len(held['t']),dtype=int) if m['feature']<0 else values[held['glyph'],m['feature']]^m['invert'];v=np.asarray(m['w'])[leaf,held['source']];scores[protocol]=old.old.old.gain(held['b'],held['z'],held['t'],np.ones(len(held['t'])),v)
        out[name]['held_repeat_gain_bits']=scores
    assert all(out['CONTEXT'][p]['feature']>=0 for p in PROTOCOLS)
    assert out['CODA_REFINEMENT']['CROSSED']['feature']==-1 and out['CODA_REFINEMENT']['REFINED']['feature']>=0
    assert all(out['NULL'][p]['feature']==-1 for p in PROTOCOLS)
    assert out['CODA_REFINEMENT']['held_repeat_gain_bits']['REFINED']>0 and abs(out['CODA_REFINEMENT']['held_repeat_gain_bits']['CROSSED'])<1e-9
    return out
