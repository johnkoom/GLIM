"""Doc-excluded branch-count credit, packed two-frame condition reads."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,json,math,time
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent
spec=importlib.util.spec_from_file_location('b124_output_component',ROOT/'_glim_cover_learning_b121_20261007'/'core.py')
legacy=importlib.util.module_from_spec(spec);spec.loader.exec_module(legacy)
parent=legacy.parent;chain=parent.chain;OLD=legacy.OLD;M=11172
load=parent.load;sha=parent.sha;PROPOSE=parent.PROPOSE;CONFIRM=parent.CONFIRM;WIDTH=parent.WIDTH
KINDS=['TRUE','SHUFFLE','JAMO','TOKEN'];ARMS=[(mode+'_'+kind,kind,mode) for kind in KINDS for mode in ('ROOT','GROW')]
NAMES=['R','FIXED','SUPPORT','SHARED','B119_JAMO']+[a[0] for a in ARMS];PRIMARY=6;REFS=[i for i in range(13) if i!=PRIMARY]
key=legacy.key;description=legacy.description

def save(name,obj):
    p=H/name;assert not p.exists(),str(p)
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def verify():
    for row in load(H/'LOCK.json')['files']:assert sha(row['path'])==row['sha256'],row['path']

def predicate(mask,value):return {'clauses':[{'mask':mask,'value':value}]}

def data(records,xs,width,base=None):
    ids=np.array([i for i,r in enumerate(records) if len(r[3])==2 and chain.han(r[2])],dtype=np.int64)
    word=width//2;wm=(1<<word)-1;dtype=np.uint64 if word>16 else np.uint16
    x=np.column_stack([np.fromiter((xs[i]&wm for i in ids),dtype=dtype,count=len(ids)),
        np.fromiter((xs[i]>>word for i in ids),dtype=dtype,count=len(ids))])
    y=np.array([records[i][2]-0xac00 for i in ids],dtype=np.int64)
    docs=sorted({r[0] for r in records});lookup={d:i for i,d in enumerate(docs)}
    d=np.array([lookup[records[i][0]] for i in ids],dtype=np.int64)
    out={'ids':ids,'x':x,'y':y,'c':y//588,'cv':y//28,'doc':d,'doc_ids':docs,'word':word,'rows':len(records)}
    if base is not None:out['base']=base[ids]
    return out

def read(d,p):
    if p is None:return np.zeros(len(d['y']),dtype=np.int64)
    clause=p['clauses'][0];w=d['word'];wm=(1<<w)-1
    lo,hi=np.uint64(clause['mask']&wm),np.uint64(clause['mask']>>w)
    lv,hv=np.uint64(clause['value']&wm),np.uint64(clause['value']>>w)
    return (((d['x'][:,0]&lo)==lv)&((d['x'][:,1]&hi)==hv)).astype(np.int64)

def count(d,b):return np.bincount(b*M+d['y'],minlength=2*M).reshape(2,19,21,28)

def joint(d,b,tab):
    flat=tab.reshape(2,M);N=flat.sum(axis=1);nc=tab.sum(axis=(2,3));ncv=tab.sum(axis=3).reshape(2,399)
    r,h,rc,rcv=d['base'].T;a=nc[b,d['c']];v=ncv[b,d['cv']];z=flat[b,d['y']]
    q=(r+h*(a+64*rc/h)/(N[b]+64)*(v+64*rcv/rc)/(a+64)*(z+64*r/rcv)/(v+64))/2
    assert np.all((q>0)&(q<=1));return q

def credit(d,b):
    folds=len(d['doc_ids']);tabs=np.bincount((d['doc']*2+b)*M+d['y'],minlength=folds*2*M).reshape(folds,2,19,21,28)
    tab=tabs.sum(axis=0);full=joint(d,b,tab)
    nc=tab.sum(axis=(2,3));dc=tabs.sum(axis=(3,4));ncv=tab.sum(axis=3).reshape(2,399);dcv=tabs.sum(axis=4).reshape(folds,2,399)
    N=tab.sum(axis=(1,2,3));DN=tabs.sum(axis=(2,3,4));doc=d['doc'];c=d['c'];cv=d['cv'];y=d['y']
    a=nc[b,c]-dc[doc,b,c];v=ncv[b,cv]-dcv[doc,b,cv];z=tab.reshape(2,M)[b,y]-tabs.reshape(folds,2,M)[doc,b,y]
    n=N[b]-DN[doc,b];assert np.all((a>=0)&(v>=0)&(z>=0)&(n>=0))
    r,h,rc,rcv=d['base'].T
    q=(r+h*(a+64*rc/h)/(n+64)*(v+64*rcv/rc)/(a+64)*(z+64*r/rcv)/(v+64))/2
    assert np.all((q>0)&(q<=1))
    return float(np.log2(q).sum()),float(np.log2(full).sum())

def learner(records,xs,base,width):
    start=time.perf_counter();d=data(records,xs,width,base);root_loo,root_self=credit(d,read(d,None));cache={};trace=[];attempts=0
    def offer(mask,value,origin):
        nonlocal attempts
        attempts+=1;p=predicate(mask,value);b=read(d,p);support=np.bincount(b,minlength=2).tolist();k=(mask,value)
        if min(support)<16:
            trace.append({'mask':mask,'value':value,'origin':origin,'support':support,'scored':False});return
        if k in cache:
            trace.append({'mask':mask,'value':value,'origin':origin,'duplicate':True});return
        loo,full=credit(d,b);row={'mask':mask,'value':value,'origin':origin,'support':support,'scored':True,
            'doc_excluded_gain_bits':loo-root_loo,'in_sample_gain_bits':full-root_self}
        cache[k]=row;trace.append(row)
    for bit in range(width):offer(1<<bit,1<<bit,'ROOT')
    roots=[predicate(*k) for k in sorted(cache)];ordered=sorted(cache,key=lambda k:(-round(cache[k]['doc_excluded_gain_bits'],7),k))
    self_order=sorted(cache,key=lambda k:(-round(cache[k]['in_sample_gain_bits'],7),k))
    beam=[];seen=set()
    for k in ordered:
        b=read(d,predicate(*k)).astype(np.bool_);partition=min(np.packbits(b).tobytes(),np.packbits(~b).tobytes())
        if partition in seen:continue
        seen.add(partition);beam.append(k)
        if len(beam)==2:break
    root_ranks=[{'mask':k[0],'value':k[1],'doc_excluded_rank':ordered.index(k)+1,'in_sample_rank':self_order.index(k)+1,
        'doc_excluded_gain_bits':cache[k]['doc_excluded_gain_bits'],'in_sample_gain_bits':cache[k]['in_sample_gain_bits']} for k in sorted(cache)]
    for mask,_ in beam:
        for root_value in (0,1):
            for bit in range(width):
                if mask>>bit&1:continue
                for val in (0,1):offer(mask|(1<<bit),(mask if root_value else 0)|(val<<bit),'BOTH_SIDE_EXTENSION')
    grown=[predicate(*k) for k in sorted(cache)];assert attempts<=width+8*(width-1)
    meta={'width':width,'eligible_rows':len(d['y']),'attempts':attempts,'scored_conditions':len(cache),'root_candidates':len(roots),
        'grow_candidates':len(grown),'beam':[{'mask':k[0],'value':k[1]} for k in beam],'root_ranks':root_ranks,'trace':trace,
        'root_doc_excluded_score':root_loo,'root_in_sample_score':root_self,'ranking_round_digits':7,
        'doc_excluded_branch_counts_only':True,'R_doc_excluded':False,'full_OOF':False,
        'joint_score_calls_each_objective':len(cache)+1,'joint_event_terms_both_objectives':2*len(d['y'])*(len(cache)+1),
        'packed_source_dtype':str(d['x'].dtype),'packed_source_bytes':d['x'].nbytes,'seconds':time.perf_counter()-start}
    return roots,grown,meta

def confirm_banks(g,c,xg,xc,base,roots,grown,width):
    start=time.perf_counter();gd=data(g,xg,width);cd=data(c,xc,width,base);b0=read(cd,None);q0=joint(cd,b0,count(gd,read(gd,None)))
    raw={}
    for p in grown:
        bg=read(gd,p);bc=read(cd,p);q=joint(cd,bc,count(gd,bg));gain=np.log2(q/q0)
        sg=np.bincount(bg,minlength=2).tolist();sc=np.bincount(bc,minlength=2).tolist()
        db=np.bincount(cd['doc'],weights=gain,minlength=len(cd['doc_ids'])).tolist()
        raw[key(p)]={'condition':p,'support_propose':sg,'support_confirm':sc,'gain_bits':float(gain.sum()),
            'doc_gain_bits':db,'description_bits':description(p,width)}
    result={}
    for mode,bank in [('ROOT',roots),('GROW',grown)]:
        records=[]
        for p in bank:
            row=dict(raw[key(p)]);penalty=row['description_bits']+math.log2(len(bank)+1)
            accepted=min(row['support_propose']+row['support_confirm'])>=16 and row['gain_bits']>penalty and sum(v>0 for v in row['doc_gain_bits'])>=4
            row.update(penalty_bits=penalty,accepted=accepted,score=row['gain_bits']-penalty);records.append(row)
        good=[r for r in records if r['accepted']]
        selected=min(good,key=lambda r:(-round(r['score'],7),key(r['condition'])))['condition'] if good else None
        result[mode]=(selected,records)
    return result,{'seconds':time.perf_counter()-start,'unique_candidate_joint_evaluations':len(grown),
        'bank_records':len(roots)+len(grown),'confirmation_event_terms':len(cd['y'])*(len(grown)+1)}

def hist(records,xs,p,width):
    d=data(records,xs,width);return count(d,read(d,p))

def probability(records,xs,p,counts,base,width):
    d=data(records,xs,width,base);out=base[:,0].copy();out[d['ids']]=joint(d,read(d,p),counts);return out

def summarize(prob,records):
    loss=-np.log2(prob);docs=np.array([r[0] for r in records]);ids=sorted(chain.B)
    db=np.array([loss[docs==d].sum(axis=0) for d in ids]);bpc=loss.sum(axis=0)/len(records)
    rng=np.random.default_rng(12402);draw=rng.integers(0,len(ids),(2000,len(ids)));sample=db[draw].sum(axis=1)
    ci=np.quantile((sample[:,REFS]-sample[:,PRIMARY,None]).min(axis=1),[.025,.975]).tolist()
    gate=bool(all(bpc[i]-bpc[PRIMARY]>=.002 for i in REFS) and ci[0]>0)
    return {'status':'LIMITED_DEVELOPMENT_GAIN' if gate else 'NO_GAIN_IN_DOC_EXCLUDED_GROWTH_SCOPE','models':NAMES,
        'bpc':bpc.tolist(),'bits':loss.sum(axis=0).tolist(),'doc_bits':db.tolist(),'symbols':len(records),'doc_ids':ids,
        'references':REFS,'primary_index':PRIMARY,'strongest_doc_ci':ci,'quality_gate':gate,'stage2_percent':83,
        'goal_percent':0,'independent_final_test':False}

def fixture():
    # Two documents with different single observed targets; other-document conditional counts have no own target count.
    records=[(0,0,0xac00,(0xac00,0xac00),None,False),(1,0,0xac01,(0xac00,0xac00),None,False)]
    base=np.tile([.9/M,.9,.9/19,.9/399],(2,1));d=data(records,[0,0],2,base)
    loo,full=credit(d,np.zeros(2,dtype=np.int64));assert loo<full
    return {'status':'PASS_OWN_DOCUMENT_COUNT_REMOVAL','doc_excluded_score':loo,'in_sample_score':full,
        'R_uniform_not_fitted':True,'same_input_conflicting_outputs':True,'scope':'Count-credit fixture, not natural performance'}
