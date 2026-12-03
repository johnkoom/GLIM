"""Supervised Boolean cover proposals, separate-document joint-loss selection."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import hashlib,importlib.util,json,math,time
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent;OLD=ROOT/'_glim_witness_conditions_b119_20261007'
spec=importlib.util.spec_from_file_location('b121_parent_component',OLD/'core.py')
parent=importlib.util.module_from_spec(spec);spec.loader.exec_module(parent)
chain=parent.chain;PROPOSE=parent.PROPOSE;CONFIRM=parent.CONFIRM;WIDTH=parent.WIDTH
ARMS=[('COVER_TRUE','TRUE',False),('COVER_LABEL_SHUFFLE','TRUE',True),('COVER_SHUFFLE','SHUFFLE',False),('COVER_JAMO','JAMO',False),('COVER_TOKEN','TOKEN',False)]
NAMES=['R','FIXED','SUPPORT','SHARED','B119_JAMO']+[x[0] for x in ARMS]
REFS=[0,1,2,3,4,6,7,8,9];M=11172
load=parent.load;sha=parent.sha
def save(name,value):
    p=H/name;assert not p.exists()
    data=(json.dumps(value,ensure_ascii=False,indent=2)+'\n').encode('utf-8')
    assert len(data)<64*1024**2;p.write_bytes(data)
def verify():
    for row in load(H/'LOCK.json')['files']:assert sha(row['path'])==row['sha256'],row['path']
def key(p):return tuple((r['mask'],r['value']) for r in p['clauses'])
def targets(records,codec):
    ids=[i for i,r in enumerate(records) if len(r[3])==2 and chain.han(r[2])]
    ys=[]
    for i in ids:
        x=int(codec['native58'][records[i][2]-0xac00])
        ys.append([int((x>>18)&31!=0),int(x>>53>=8),int(((x>>33)&15)>=6),int(((x>>18)&31)>=8)])
    return ids,np.array(ys,dtype=np.int8)
def permute_labels(labels,ids,records):
    shuffled=labels.copy();rng=np.random.default_rng(12101)
    for d in PROPOSE:
        group=[i for i,j in enumerate(ids) if records[j][0]==d]
        shuffled[group]=labels[rng.permutation(group)]
    return shuffled
def toset(values):
    buf=bytearray((len(values)+7)//8)
    for i,v in enumerate(values):
        if v:buf[i//8]|=1<<(i%8)
    return int.from_bytes(buf,'little')
def learn(xs,labels,width):
    start=time.perf_counter();n=len(xs);allrows=(1<<n)-1
    features=[toset([x>>bit&1 for x in xs]) for bit in range(width)]
    candidates={};trace=[];tested=0;attempts=0
    for target in range(4):
        for polarity in (0,1):
            positive=toset(labels[:,target]==polarity);np0=positive.bit_count()
            uncovered=positive;clauses=[]
            threshold=min(19*n,20*np0+2*n);denom=20*n
            for attempt in range(8):
                available=[i for i in range(n) if uncovered>>i&1]
                if len(available)<16:break
                seed=available[len(available)//2];matched=allrows;used=[];steps=[]
                for depth in range(4):
                    p=(matched&positive).bit_count();total=matched.bit_count()
                    if used and p>=16 and p*denom>=total*threshold:break
                    best_p,best_total=p,total;best=None
                    for bit in range(width):
                        if bit in used:continue
                        value=xs[seed]>>bit&1
                        candidate=matched&(features[bit] if value else allrows^features[bit])
                        pc=(candidate&positive).bit_count();tc=candidate.bit_count();tested+=1
                        if pc<16 or pc*best_total<=best_p*tc:continue
                        best_p,best_total=pc,tc;best=(bit,value,candidate)
                    if best is None:break
                    bit,value,matched=best;used.append(bit)
                    steps.append({'bit':bit,'value':value,'positive':best_p,'total':best_total})
                p=(matched&positive).bit_count();total=matched.bit_count()
                accepted=bool(used and p>=16 and p*denom>=total*threshold)
                row={'target':target,'polarity':polarity,'attempt':attempt,'seed':seed,
                     'steps':steps,'positive':p,'total':total,'accepted':accepted}
                if accepted:
                    mask=sum(1<<bit for bit in used);value=xs[seed]&mask
                    clause={'mask':mask,'value':value};clauses.append(clause)
                    predicate={'clauses':[dict(r) for r in clauses]}
                    candidates.setdefault(key(predicate),predicate)
                    uncovered &= allrows^matched
                    row['clause']=clause
                else:uncovered &= allrows^(1<<seed)
                trace.append(row);attempts+=1
    assert len(candidates)<=64 and tested<=4*2*8*4*width
    return [candidates[k] for k in sorted(candidates)],{'seed_attempts':attempts,'single_literal_tests':tested,
        'candidates':len(candidates),'eligible_rows':n,'width':width,'trace':trace,
        'binary_target_counts':labels.sum(axis=0).tolist(),'seconds':time.perf_counter()-start,
        'pair_lookahead':False,'full_joint_loss_used_in_mask_growth':False}
def branches(xs,p):
    if p is None:return np.zeros(len(xs),dtype=np.int64)
    return np.fromiter((int(any((x&r['mask'])==r['value'] for r in p['clauses'])) for x in xs),dtype=np.int64,count=len(xs))
def hist(records,xs,p):
    y,active=parent.arrays(records);b=branches(xs,p)
    return np.bincount((b*M+y)[active],minlength=2*M).reshape(2,19,21,28)
def probability(records,xs,p,counts,base):
    y,active=parent.arrays(records);out=base[:,0].copy();idx=np.flatnonzero(active)
    if not len(idx):return out
    z=y[idx];c=z//588;cv=z//28;b=branches(xs,p)[idx]
    flat=counts.reshape(2,M);nc=counts.sum(axis=(2,3));ncv=counts.sum(axis=3).reshape(2,399);N=flat.sum(axis=1)
    r,h,rc,rcv=base[idx].T;a=nc[b,c];v=ncv[b,cv];g=flat[b,z]
    pc=(a+64*rc/h)/(N[b]+64);pv=(v+64*rcv/rc)/(a+64);pt=(g+64*r/rcv)/(v+64)
    out[idx]=(r+h*pc*pv*pt)/2
    assert np.all((out>0)&(out<=1)) and np.all(np.isfinite(out))
    return out
def description(p,width):
    return 3+sum(2+r['mask'].bit_count()*(math.ceil(math.log2(width))+1) for r in p['clauses'])
def confirm(g,c,xg,xc,base,candidates,width):
    root=hist(g,xg,None);q0=probability(c,xc,None,root,base)
    _,ag=parent.arrays(g);_,ac=parent.arrays(c);docs=np.array([r[0] for r in c]);records=[]
    for p in candidates:
        counts=hist(g,xg,p);q=probability(c,xc,p,counts,base);gain=np.log2(q/q0)
        bg=branches(xg,p);bc=branches(xc,p)
        sg=[int(np.sum(ag&(bg==b))) for b in range(2)];sc=[int(np.sum(ac&(bc==b))) for b in range(2)]
        db=[float(gain[docs==d].sum()) for d in CONFIRM];total=float(gain.sum())
        desc=description(p,width);penalty=desc+math.log2(len(candidates)+1)
        accepted=min(sg+sc)>=16 and total>penalty and sum(v>0 for v in db)>=4
        records.append({'condition':p,'support_propose':sg,'support_confirm':sc,'gain_bits':total,
                        'description_bits':desc,'penalty_bits':penalty,'doc_gain_bits':db,'accepted':accepted,'score':total-penalty})
    good=[r for r in records if r['accepted']]
    selected=min(good,key=lambda r:(-r['score'],key(r['condition'])))['condition'] if good else None
    return selected,records
def summarize(prob,records):
    loss=-np.log2(prob);docs=np.array([r[0] for r in records]);ids=sorted(chain.B)
    db=np.array([loss[docs==d].sum(axis=0) for d in ids]);bpc=loss.sum(axis=0)/len(records)
    rng=np.random.default_rng(12102);draw=rng.integers(0,len(ids),(2000,len(ids)));sample=db[draw].sum(axis=1)
    ci=np.quantile((sample[:,REFS]-sample[:,5,None]).min(axis=1),[.025,.975]).tolist()
    gate=bool(all(bpc[i]-bpc[5]>=.002 for i in REFS) and ci[0]>0)
    return {'status':'LIMITED_DEVELOPMENT_GAIN' if gate else 'NO_GAIN_IN_COVER_CONDITION_SCOPE',
        'models':NAMES,'bpc':bpc.tolist(),'bits':loss.sum(axis=0).tolist(),'doc_bits':db.tolist(),
        'symbols':len(records),'doc_ids':ids,'references':REFS,'strongest_doc_ci':ci,'quality_gate':gate,
        'stage2_percent':83,'goal_percent':0,'independent_final_test':False}
def fixture():
    xs=list(range(32))*4;yy=np.array([[x&1]*4 for x in xs],dtype=np.int8)
    ps,trace=learn(xs,yy,5)
    assert ps and any(np.array_equal(branches(xs,p),yy[:,0]) for p in ps)
    conflict=np.array([[i%2]*4 for i in range(128)],dtype=np.int8)
    none,tr=learn([0]*128,conflict,5);assert not none
    return {'single_bit_predictions_recovered':True,'same_input_conflict_no_condition':True,
            'positive_candidates':ps,'single_bit_literal_tests':trace['single_literal_tests'],
            'conflict_literal_tests':tr['single_literal_tests'],'scope':'Operator fixtures, not natural relation performance'}
