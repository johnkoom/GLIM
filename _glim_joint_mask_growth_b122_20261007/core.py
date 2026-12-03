"""Bounded joint-loss mask proposals, with exhaustive one-bit reference banks."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,json,math,time
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent
spec=importlib.util.spec_from_file_location('b122_inherited_output',ROOT/'_glim_cover_learning_b121_20261007'/'core.py')
legacy=importlib.util.module_from_spec(spec);spec.loader.exec_module(legacy)
parent=legacy.parent;chain=parent.chain;OLD=legacy.OLD
load=parent.load;sha=parent.sha;PROPOSE=parent.PROPOSE;CONFIRM=parent.CONFIRM;WIDTH=parent.WIDTH;M=11172
KINDS=['TRUE','SHUFFLE','JAMO','TOKEN']
ARMS=[(mode+'_'+kind,kind,mode) for kind in KINDS for mode in ('ROOT','GROW')]
NAMES=['R','FIXED','SUPPORT','SHARED','B119_JAMO']+[r[0] for r in ARMS]
PRIMARY=NAMES.index('GROW_TRUE');REFS=[i for i in range(len(NAMES)) if i!=PRIMARY]
hist=legacy.hist;probability=legacy.probability;branches=legacy.branches;description=legacy.description;key=legacy.key

def save(name,value):
    p=H/name;assert not p.exists(),str(p)
    p.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def verify():
    for row in load(H/'LOCK.json')['files']:assert sha(row['path'])==row['sha256'],row['path']

def predicate(mask,value):return {'clauses':[{'mask':mask,'value':value}]}

def eligible(records):
    ids=[i for i,r in enumerate(records) if len(r[3])==2 and chain.han(r[2])]
    return ids

def learner(records,xs,base,width):
    start=time.perf_counter();ids=eligible(records);g=[records[i] for i in ids];x=[xs[i] for i in ids];gb=base[ids]
    allrows=(1<<len(x))-1
    bits=[legacy.toset([xx>>bit&1 for xx in x]) for bit in range(width)]
    yy=np.array([r[2]-0xac00 for r in g]);cc=yy//588;cv=yy//28
    rr,hh,rc,rcv=gb.T
    def score(rows):
        b=np.fromiter((int(rows>>i&1) for i in range(len(x))),dtype=np.int64,count=len(x))
        tab=np.bincount(b*M+yy,minlength=2*M).reshape(2,19,21,28)
        flat=tab.reshape(2,M);n=flat.sum(axis=1);nc=tab.sum(axis=(2,3));ncv=tab.sum(axis=3).reshape(2,399)
        a=nc[b,cc];v=ncv[b,cv];y=flat[b,yy]
        q=(rr+hh*(a+64*rc/hh)/(n[b]+64)*(v+64*rcv/rc)/(a+64)*(y+64*rr/rcv)/(v+64))/2
        return float(np.log2(q).sum())
    root_score=score(0);cache={};trace=[];tests=0
    def offer(mask,value,rows,origin):
        nonlocal tests
        tests+=1;n=rows.bit_count();k=(mask,value)
        if min(n,len(x)-n)<16:
            trace.append({'mask':mask,'value':value,'origin':origin,'support':[len(x)-n,n],'scored':False});return
        if k in cache:
            trace.append({'mask':mask,'value':value,'origin':origin,'duplicate':True});return
        gain=score(rows)-root_score
        row={'mask':mask,'value':value,'origin':origin,'support':[len(x)-n,n],'scored':True,'gain_bits':gain}
        cache[k]=(rows,row);trace.append(row)
    for bit in range(width):offer(1<<bit,1<<bit,bits[bit],'ROOT')
    roots=[predicate(k[0],k[1]) for k in sorted(cache)]
    ordered=sorted(cache,key=lambda k:(-round(cache[k][1]['gain_bits'],9),k))
    beam=[];partitions=set()
    for k in ordered:
        rows=cache[k][0];partition=min(rows,allrows^rows)
        if partition in partitions:continue
        partitions.add(partition);beam.append(k)
        if len(beam)==2:break
    for mask,value in beam:
        rows=cache[(mask,value)][0]
        for bit in range(width):
            if mask>>bit&1:continue
            for val in (0,1):
                newrows=rows&(bits[bit] if val else allrows^bits[bit])
                offer(mask|(1<<bit),value|(val<<bit),newrows,'AND_EXTENSION')
    grown=[predicate(k[0],k[1]) for k in sorted(cache)]
    assert tests<=width+4*(width-1)
    return roots,grown,{'width':width,'eligible_rows':len(x),'root_score_log2':root_score,
        'attempts':tests,'scored_conditions':len(cache),'root_candidates':len(roots),'grow_candidates':len(grown),
        'beam':[{'mask':k[0],'value':k[1]} for k in beam],'trace':trace,'seconds':time.perf_counter()-start,
        'objective':'PROP in-sample full-character conditional-chain likelihood; not crossfit',
        'beam_alias_dedup':'PROP partition up to a single consistent complement; no CONF access',
        'ranking_round_bits':1e-9,'beam_width':2,'max_literals':2}

def confirm(g,c,xg,xc,base,candidates,width):
    root=hist(g,xg,None);q0=probability(c,xc,None,root,base)
    _,ag=parent.arrays(g);_,ac=parent.arrays(c);docs=np.array([r[0] for r in c]);records=[]
    for p in candidates:
        q=probability(c,xc,p,hist(g,xg,p),base);gain=np.log2(q/q0)
        bg=branches(xg,p);bc=branches(xc,p)
        sg=[int(np.sum(ag&(bg==b))) for b in range(2)];sc=[int(np.sum(ac&(bc==b))) for b in range(2)]
        db=[float(gain[docs==d].sum()) for d in CONFIRM];total=float(gain.sum())
        desc=description(p,width);penalty=desc+math.log2(len(candidates)+1)
        accepted=min(sg+sc)>=16 and total>penalty and sum(v>0 for v in db)>=4
        records.append({'condition':p,'support_propose':sg,'support_confirm':sc,'gain_bits':total,
            'description_bits':desc,'penalty_bits':penalty,'doc_gain_bits':db,'accepted':accepted,'score':total-penalty})
    good=[r for r in records if r['accepted']]
    selected=min(good,key=lambda r:(-round(r['score'],9),key(r['condition'])))['condition'] if good else None
    return selected,records

def summarize(prob,records):
    loss=-np.log2(prob);docs=np.array([r[0] for r in records]);ids=sorted(chain.B)
    db=np.array([loss[docs==d].sum(axis=0) for d in ids]);bpc=loss.sum(axis=0)/len(records)
    rng=np.random.default_rng(12202);draw=rng.integers(0,len(ids),(2000,len(ids)));sample=db[draw].sum(axis=1)
    ci=np.quantile((sample[:,REFS]-sample[:,PRIMARY,None]).min(axis=1),[.025,.975]).tolist()
    gate=bool(all(bpc[i]-bpc[PRIMARY]>=.002 for i in REFS) and ci[0]>0)
    return {'status':'LIMITED_DEVELOPMENT_GAIN' if gate else 'NO_GAIN_IN_JOINT_GROWTH_SCOPE',
        'models':NAMES,'bpc':bpc.tolist(),'bits':loss.sum(axis=0).tolist(),'doc_bits':db.tolist(),
        'symbols':len(records),'doc_ids':ids,'references':REFS,'primary_index':PRIMARY,'strongest_doc_ci':ci,
        'quality_gate':gate,'stage2_percent':83,'goal_percent':0,'independent_final_test':False}
