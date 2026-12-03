"""Discover disjoint shared-output groups by exact document-excluded merge gain."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,json,math,time
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent;M=11172;FIELD_MASK=(1<<23)-1;ALL=(1<<28)-1
sp=importlib.util.spec_from_file_location('b125_frozen_output_helpers',ROOT/'_glim_doc_excluded_growth_b124_20261007'/'core.py')
old=importlib.util.module_from_spec(sp);sp.loader.exec_module(old)
parent=old.parent;chain=old.chain;load=old.load;sha=old.sha;PROP=old.PROPOSE;CONF=old.CONFIRM
KINDS=['TRUE','SHUFFLE','JAMO'];NAMES=['R','FIXED','SUPPORT','SHARED','B119_JAMO','B124_GROW_TRUE']+[mode+'_'+kind for kind in KINDS for mode in ('SEPARATE','MERGE')]
PRIMARY=7;REFS=[i for i in range(len(NAMES)) if i not in (PRIMARY,11)]
def save(name,obj):
    p=H/name;assert not p.exists(),p;p.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def verify():
    for r in load(H/'LOCK.json')['files']:assert sha(r['path'])==r['sha256'],r['path']
def source(records,kind,codec,perm):
    keys=[codec['native58'][t]&FIELD_MASK for t in range(28)];assert len(set(keys))==28
    address={v:t for t,v in enumerate(keys)}
    def one(r):
        if len(r[3])<2:return -1
        n=r[3][-1]-0xac00
        if kind=='JAMO':return n%28
        if kind=='SHUFFLE':n=perm[n]
        return address[codec['native58'][n]&FIELD_MASK]
    return np.fromiter((one(r) for r in records),dtype=np.int64,count=len(records))
def data(records,src,base=None):
    idx=np.array([i for i,r in enumerate(records) if len(r[3])==2 and chain.han(r[2])],dtype=np.int64)
    y=np.array([records[i][2]-0xac00 for i in idx],dtype=np.int64);docs=sorted({r[0] for r in records});look={d:i for i,d in enumerate(docs)}
    d={'idx':idx,'y':y,'c':y//588,'cv':y//28,'src':src[idx],'doc':np.array([look[records[i][0]] for i in idx],dtype=np.int64),'docs':docs}
    if base is not None:d['base']=base[idx]
    return d
def document_tables(d):
    return np.bincount((d['doc']*28+d['src'])*M+d['y'],minlength=len(d['docs'])*28*M).reshape(len(d['docs']),28,M)
def members(mask):return [i for i in range(28) if mask>>i&1]
def mapping(groups):
    out=np.full(28,len(groups),dtype=np.int64)
    for i,m in enumerate(groups):out[members(m)]=i
    return out
def block_q(d,tab,ids):
    t=tab.sum(axis=0);dc=tab.reshape(len(tab),19,21,28).sum(axis=(2,3));dv=tab.reshape(len(tab),399,28).sum(axis=2)
    nc=dc.sum(axis=0);nv=dv.sum(axis=0);N=tab.sum();dn=tab.sum(axis=1)
    doc,c,cv,y=(d[k][ids] for k in ('doc','c','cv','y'))
    a=nc[c]-dc[doc,c];v=nv[cv]-dv[doc,cv];z=t[y]-tab[doc,y];n=N-dn[doc]
    assert np.all((a>=0)&(v>=0)&(z>=0)&(n>=0))
    r,h,rc,rcv=d['base'][ids].T
    q=(r+h*(a+64*rc/h)/(n+64)*(v+64*rcv/rc)/(a+64)*(z+64*r/rcv)/(v+64))/2
    assert np.all((q>0)&(q<=1));return q
def fit(d):
    start=time.perf_counter();tabs=document_tables(d);seen=sorted(set(map(int,d['src'])))
    blocks={1<<s:tabs[:,s,:].copy() for s in seen};del tabs
    ids={1<<s:np.flatnonzero(d['src']==s) for s in seen};logs=np.empty(len(d['y']))
    for m in blocks:logs[ids[m]]=np.log2(block_q(d,blocks[m],ids[m]))
    states=[{'groups':sorted(blocks),'doc_excluded_score':float(logs.sum())}];evaluations=[];merges=[];cache={}
    def evaluate(a,b):
        ix=np.concatenate((ids[a],ids[b]));new=block_q(d,blocks[a]+blocks[b],ix)
        gain=float((np.log2(new)-logs[ix]).sum());cache[(a,b)]=gain
        evaluations.append({'left':a,'right':b,'gain_bits':gain,'created_at_merge':len(merges),'events':len(ix)})
    keys=sorted(blocks)
    for i,a in enumerate(keys):
        for b in keys[i+1:]:evaluate(a,b)
    while cache:
        pair=min(cache,key=lambda k:(-round(cache[k],7),k));gain=cache[pair]
        if round(gain,7)<=0:break
        a,b=pair;m=a|b;ix=np.concatenate((ids[a],ids[b]));tab=blocks[a]+blocks[b]
        logs[ix]=np.log2(block_q(d,tab,ix));del blocks[a],blocks[b],ids[a],ids[b]
        blocks[m]=tab;ids[m]=ix
        cache={k:v for k,v in cache.items() if a not in k and b not in k}
        merges.append({'left':a,'right':b,'merged':m,'gain_bits':gain});states.append({'groups':sorted(blocks),'doc_excluded_score':float(logs.sum())})
        for other in sorted(blocks):
            if other!=m:evaluate(*sorted((other,m)))
    assert len(evaluations)<=729 and len(merges)<=27
    return {'states':states,'pair_evaluations':evaluations,'merges':merges,'seen_sources':seen,
        'remaining_best_gain_bits':max(cache.values()) if cache else None,'fallback_sources':[s for s in range(28) if s not in seen],'score_digits':7,
        'R_doc_excluded':False,'full_OOF':False,'seconds':time.perf_counter()-start}
def tables(d,groups):
    branch=mapping(groups)[d['src']];k=len(groups)
    tab=np.bincount(branch*M+d['y'],minlength=(k+1)*M).reshape(k+1,M)
    tab[-1]=np.bincount(d['y'],minlength=M);return tab
def joint(d,groups,tab):
    branch=mapping(groups)[d['src']];N=tab.sum(axis=1);branch=np.where(N[branch]>0,branch,len(groups))
    nc=tab.reshape(len(tab),19,21,28).sum(axis=(2,3));nv=tab.reshape(len(tab),399,28).sum(axis=2)
    a=nc[branch,d['c']];v=nv[branch,d['cv']];z=tab[branch,d['y']];r,h,rc,rcv=d['base'].T
    q=(r+h*(a+64*rc/h)/(N[branch]+64)*(v+64*rcv/rc)/(a+64)*(z+64*r/rcv)/(v+64))/2
    assert np.all((q>0)&(q<=1));return q
def description(groups):
    if not groups:return 0
    k=len(groups)+int(sum(groups)!=ALL)
    a=[1]+[0]*28
    for n in range(1,29):a=[0]+[j*a[j]+a[j-1] for j in range(1,29)]
    return 5+(a[k]-1).bit_length()
def confirm(g,c,birth):
    bank=[[]]+[s['groups'] for s in birth['states']];seen=set();bank=[x for x in bank if not (tuple(x) in seen or seen.add(tuple(x)))]
    q0=joint(c,[],tables(g,[]));records=[]
    for groups in bank:
        gm=mapping(groups);sg=np.bincount(gm[g['src']],minlength=len(groups)+1)[:-1].tolist();sc=np.bincount(gm[c['src']],minlength=len(groups)+1)[:-1].tolist()
        gain=np.log2(joint(c,groups,tables(g,groups))/q0);db=np.bincount(c['doc'],weights=gain,minlength=len(c['docs'])).tolist()
        penalty=description(groups)+math.log2(len(bank)+1)
        accepted=bool(groups and min(sg+sc)>=16 and float(gain.sum())>penalty and sum(v>0 for v in db)>=4)
        reasons=[]
        if not groups:reasons.append('NONE')
        else:
            if min(sg)<16:reasons.append('PROP_GROUP_SUPPORT')
            if min(sc)<16:reasons.append('CONF_GROUP_SUPPORT')
            if float(gain.sum())<=penalty:reasons.append('GAIN_BELOW_PENALTY')
            if sum(v>0 for v in db)<4:reasons.append('DOCUMENT_SIGN_GATE')
        records.append({'groups':groups,'support_propose':sg,'support_confirm':sc,'gain_bits':float(gain.sum()),'doc_gain_bits':db,
            'effective_partition_groups':len(groups)+int(bool(groups) and sum(groups)!=ALL),'rejection_reasons':reasons,
            'description_bits':description(groups),'penalty_bits':penalty,'accepted':accepted,'score':float(gain.sum())-penalty})
    good=[x for x in records if x['accepted']]
    return (min(good,key=lambda r:(-round(r['score'],7),r['groups']))['groups'] if good else []),records
def sparse(tab):return [[[0xac00+int(y),int(row[y])] for y in np.flatnonzero(row)] for row in tab]
def dense(hist):
    a=np.zeros((len(hist),M),dtype=np.int64)
    for i,h in enumerate(hist):
        for y,n in h:a[i,y-0xac00]=n
    return a
def probability(records,src,groups,tab,base):
    d=data(records,src,base);q=base[:,0].copy();q[d['idx']]=joint(d,groups,tab);return q
def summarize(q,records):
    loss=-np.log2(q);doc=np.array([r[0] for r in records]);ids=sorted(chain.B);db=np.array([loss[doc==x].sum(axis=0) for x in ids]);bpc=loss.sum(axis=0)/len(records)
    draw=np.random.default_rng(12501).integers(0,len(ids),(2000,len(ids)));sample=db[draw].sum(axis=1)
    ci=np.quantile((sample[:,REFS]-sample[:,PRIMARY,None]).min(axis=1),[.025,.975]).tolist()
    gate=bool(all(bpc[i]-bpc[PRIMARY]>=.002 for i in REFS) and ci[0]>0)
    return {'status':'LIMITED_DEVELOPMENT_GROUP_GAIN' if gate else 'NO_GAIN_IN_GROUP_MERGE_SCOPE','models':NAMES,'bpc':bpc.tolist(),
        'bits':loss.sum(axis=0).tolist(),'doc_bits':db.tolist(),'doc_ids':ids,'symbols':len(records),'primary':PRIMARY,'references':REFS,
        'equivalent_JAMO_reference_excluded':11,'strongest_doc_ci':ci,'quality_gate':gate,'independent_final_test':False,
        'native_exclusive_quality_proven':False,'new_parent_fits':0,'stage2_percent':83,'goal_percent':0}
def fixtures():
    out={}
    for kind in ('stable','null'):
        r=[];src=[]
        for d in range(6):
            for s in range(4):
                for i in range(64):
                    y=0xac00 if (s<2 if kind=='stable' else i%2==0) else 0xb098
                    r.append((d,len(r),y,(0xac00,0xac00),None,False));src.append(s)
        dd=data(r,np.array(src),np.tile([.9/M,.9,.9/19,.9/399],(len(r),1)));b=fit(dd);last=b['states'][-1]['groups']
        assert last==([3,12] if kind=='stable' else [15]),(kind,last)
        out[kind]={'groups':last,'merges':b['merges'],'pair_evaluations':len(b['pair_evaluations'])}
    empty=[(0,0,46,(0xac00,0xac00),None,False),(1,0,46,(0xac00,0xac00),None,False)]
    b=fit(data(empty,np.array([0,0]),np.tile([.01,.9,.9/19,.9/399],(2,1))))
    assert b['states']==[{'groups':[],'doc_excluded_score':0.}] and not b['pair_evaluations']
    out['empty']={'groups':[],'pair_evaluations':0,'eligible_events':0}
    return out
