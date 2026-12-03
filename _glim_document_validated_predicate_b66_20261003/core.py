import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import importlib.util,math
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent.parent
s=importlib.util.spec_from_file_location('b64_compact',R/'_glim_one_predicate_domains_b64_20261003/core.py');old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
o=old.o;prev=old.prev;FAMILIES=old.FAMILIES;MODES=('TRAIN_EXACT','DOC_CV')

def statistics(case,groups):
    docs,di=np.unique(case['doc'],return_inverse=True);src=case['source'];key=(di*groups+case['gi'])*2+src
    shape=(len(docs),groups,2)
    G=np.bincount(key,weights=np.where(case['t'],case['z'],-case['b']),minlength=np.prod(shape)).reshape(shape)
    H=np.bincount(key,weights=case['b']*case['z'],minlength=np.prod(shape)).reshape(shape)
    N=np.bincount(key,minlength=np.prod(shape)).reshape(shape)
    return docs,di,G,H,N

def loggain(case,v):
    return np.where(case['t'],v,0.)-np.log(case['z']+case['b']*np.exp(v))

def without_document(leafG,leafH):
    return np.clip((leafG.sum(axis=1)[:,None,:]-leafG)/(np.maximum(leafH.sum(axis=1)[:,None,:]-leafH,0.)+.5),-1,1)

def train(case,values):
    docs,di,dG,dH,dN=statistics(case,len(values));G=dG.sum(axis=0);H=dH.sum(axis=0);N=dN.sum(axis=0)
    qmodel=old.learn(G,H,N,values);penalty=qmodel['search_penalty_nats'];choices=[dict(feature=-1,invert=0)]+[dict(feature=x['feature'],invert=x['invert']) for x in qmodel['candidate_training']];pool=[]
    for choice in choices:
        f=choice['feature'];group_leaf=np.zeros(len(values),dtype=int) if f<0 else values[:,f]^choice['invert'];leaf=group_leaf[case['gi']];count=1 if f<0 else 2
        leafG=np.asarray([dG[:,group_leaf==a].sum(axis=1) for a in range(count)]);leafH=np.asarray([dH[:,group_leaf==a].sum(axis=1) for a in range(count)]);leafN=np.asarray([dN[:,group_leaf==a].sum(axis=1) for a in range(count)])
        g,h,n=leafG.sum(axis=1),leafH.sum(axis=1),leafN.sum(axis=1);w=np.clip(g/(h+.5),-1,1)
        all_v=w[leaf,case['source']];fit=float(loggain(case,all_v).sum())
        dw=without_document(leafG,leafH);cv_v=dw[leaf,di,case['source']];doc_scores=np.bincount(di,weights=loggain(case,cv_v),minlength=len(docs));cv=float(doc_scores.sum())
        pool.append(dict(**choice,leaf_G=g.tolist(),leaf_H=h.tolist(),leaf_N=n.tolist(),w=w.tolist(),Q=old.q(g,h,w),FIT_nats=fit,CV_nats=cv,doc_CV_nats=doc_scores.tolist()))
    selected={}
    for mode,objective in (('TRAIN_EXACT','FIT_nats'),('DOC_CV','CV_nats')):
        rank=lambda x:round(x[objective]-(penalty if x['feature']>=0 else 0.),9)
        best=max(pool,key=lambda x:(rank(x),-x['feature']));selected[mode]=dict(**best,selection_score_nats=best[objective]-(penalty if best['feature']>=0 else 0.),rounded_selection_score=rank(best),search_penalty_nats=penalty)
    return dict(doc_ids=docs.astype(int).tolist(),train_N=len(case['t']),candidates=pool,selectors=selected,Q_control=qmodel),dict(G=dG,H=dH,N=dN,doc_ids=docs)

def compile_outer(cases,values):return [train(case,values)[0] for case in cases]

def summaries(entries):
    out={}
    for parent in prev.PARENTS:
        es=[e for e in entries if e['parent']==parent];families={};out[parent]=dict(supported_laws=len(es),families=families)
        for family in FAMILIES:
            d={};families[family]=d
            for mode in MODES:
                d[mode]=dict(median_gain_per_event=float(np.median([e['gains'][mode][family]/e['N'] for e in es])),median_minus_Q_per_event=float(np.median([(e['gains'][mode][family]-e['reference_Q'][family])/e['N'] for e in es])),median_minus_PRIVATE_per_event=float(np.median([(e['gains'][mode][family]-e['reference_PRIVATE'])/e['N'] for e in es])),split_docmodels=sum(x['selectors'][mode]['feature']>=0 for e in es for x in e['models'][family]),band_coefficient_count=sum(2*len(x['selectors'][mode]['w']) for e in es for x in e['models'][family]))
            d['median_DOC_CV_minus_TRAIN_EXACT_per_event']=float(np.median([(e['gains']['DOC_CV'][family]-e['gains']['TRAIN_EXACT'][family])/e['N'] for e in es]))
        out[parent]['DOC_CV_TRUE_minus_controls']={family:float(np.median([(e['gains']['DOC_CV']['TRUE']-e['gains']['DOC_CV'][family])/e['N'] for e in es])) for family in FAMILIES[1:]}
    d=out['RECENT']['families']['TRUE']['DOC_CV'];criteria=dict(DOC_CV_positive=d['median_gain_per_event']>0,DOC_CV_above_Q=d['median_minus_Q_per_event']>0)
    return out,criteria,'LIMITED_DOCUMENT_VALIDATED_SELECTION' if all(criteria.values()) else 'NO_GAIN_IN_DOCUMENT_SELECTION_SCOPE'

def fixture(name):
    gi=[];doc=[];src=[];t=[]
    for d in range(4):
        for g in range(4):
            for source in range(2):
                count=50 if name=='NULL' or name=='SPURIOUS' and d>0 else 80 if g<2 else 20
                gi.extend([g]*100);doc.extend([d]*100);src.extend([source]*100);t.extend([1]*count+[0]*(100-count))
    n=len(t);return dict(gi=np.asarray(gi,dtype=int),doc=np.asarray(doc,dtype=int),source=np.asarray(src,dtype=int),t=np.asarray(t,dtype=int),b=np.full(n,.5),z=np.full(n,.5)),np.asarray([[0,0],[0,1],[1,0],[1,1]],dtype=np.int8)

def synthetic():
    out={}
    for name in ('POSITIVE','NULL','SPURIOUS'):
        case,values=fixture(name);out[name]=train(case,values)[0]
    assert all(out['POSITIVE']['selectors'][m]['feature']==0 for m in MODES)
    assert all(out['NULL']['selectors'][m]['feature']==-1 for m in MODES)
    assert out['SPURIOUS']['Q_control']['feature']==0 and out['SPURIOUS']['selectors']['TRAIN_EXACT']['feature']==0 and out['SPURIOUS']['selectors']['DOC_CV']['feature']==-1
    return out
