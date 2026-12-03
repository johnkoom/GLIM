"""Bounded witness proposals; confirmed conditional-count predictor.

This is generic rule search using canonical bit inputs, not a new chain rule.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import hashlib, importlib.util, json, math, time
from pathlib import Path
from collections import defaultdict
import numpy as np

H=Path(__file__).resolve().parent; ROOT=H.parent
P=ROOT/'_glim_conditional_fields_b114_20261006'
spec=importlib.util.spec_from_file_location('b119_chain',P/'core.py')
chain=importlib.util.module_from_spec(spec);spec.loader.exec_module(chain)
PROPOSE=[0,9,13,24,28,32];CONFIRM=[38,49,53,69,80,84,88]
KINDS=['TRUE','SHUFFLE','JAMO','TOKEN'];WIDTH={'TRUE':58,'SHUFFLE':58,'JAMO':15,'TOKEN':14}
ARMS=[('ERROR_TRUE','TRUE','ERROR'),('INPUT_TRUE','TRUE','INPUT'),
      ('ERROR_SHUFFLE','SHUFFLE','ERROR'),('ERROR_JAMO','JAMO','ERROR'),('ERROR_TOKEN','TOKEN','ERROR')]
NAMES=['R','FIXED','SUPPORT','SHARED']+[a[0] for a in ARMS]
REFS=[0,1,2,3,5,6,8];M=11172;MAX_WITNESS=4096;MAX_CANDIDATES=64

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(name,value):
    p=H/name;assert not p.exists(),str(p)
    b=(json.dumps(value,ensure_ascii=False,indent=2)+'\n').encode('utf-8')
    assert len(b)<=64*1024**2;p.write_bytes(b)
def verify():
    for row in load(H/'LOCK.json')['files']:assert sha(row['path'])==row['sha256'],row['path']

def rows(docs,ids):
    records=[]
    for doc in sorted(ids):
        recent=[];s=(chain.START,chain.START,(),())
        for pos,y in enumerate(docs[doc]):
            records.append((doc,pos,y,tuple(recent[-2:]),s,bool(not s[2])))
            if chain.han(y):recent.append(y);recent=recent[-2:]
            s=chain.parent.advance(s,y)
    return records

def base_prob(records,projected):
    return np.array([chain.prior(projected,row[4],row[2]) for row in records],dtype=np.float64)

def x_values(records,kind,codec,perm):
    width=WIDTH[kind]
    def atom(y):
        n=y-0xac00
        if kind=='TRUE':return int(codec['native58'][n])
        if kind=='SHUFFLE':return int(codec['native58'][perm[n]])
        if kind=='TOKEN':return n
        c,v,t=n//588,n//28%21,n%28
        return (c<<10)|(v<<5)|t
    return [(atom(r[3][0])<<width)|atom(r[3][1]) if len(r[3])==2 else 0 for r in records]

def arrays(records):
    y=np.array([r[2]-0xac00 for r in records],dtype=np.int64)
    active=np.array([len(r[3])==2 and chain.han(r[2]) for r in records])
    return y,active

def read_bit(x,condition):
    if condition is None:return 0
    return int((x&int(condition['mask'])).bit_count()%2==condition['value'])

def branches(xs,condition):return np.fromiter((read_bit(x,condition) for x in xs),dtype=np.int64,count=len(xs))

def fit_hist(records,xs,condition):
    y,active=arrays(records);b=branches(xs,condition)
    return np.bincount((b*M+y)[active],minlength=2*M).reshape(2,19,21,28)

def encode_hist(hist):
    flat=hist.reshape(2,M)
    return [[[int(i+0xac00),int(row[i])] for i in np.flatnonzero(row)] for row in flat]

def decode_hist(raw):
    hist=np.zeros((2,M),dtype=np.int64)
    for b,row in enumerate(raw):
        for y,n in row:hist[b,y-0xac00]=n
    return hist.reshape(2,19,21,28)

def probability(records,xs,condition,hist,base):
    y,active=arrays(records);out=base[:,0].copy()
    idx=np.flatnonzero(active)
    if not len(idx):return out
    z=y[idx];c=z//588;cv=z//28;b=branches(xs,condition)[idx]
    flat=hist.reshape(2,M);nc=hist.sum(axis=(2,3));ncv=hist.sum(axis=3).reshape(2,399);N=flat.sum(axis=1)
    r,h,rc,rcv=base[idx].T
    a=nc[b,c];v=ncv[b,cv];g=flat[b,z]
    pc=(a+64*rc/h)/(N[b]+64)
    pv=(v+64*rcv/rc)/(a+64)
    pt=(g+64*r/rcv)/(v+64)
    out[idx]=(r+h*pc*pv*pt)/2
    assert np.all(np.isfinite(out)) and np.all((out>0)&(out<=1))
    return out

def pick_position(mask,rotation,width):
    assert mask
    high=mask>>rotation
    return rotation+(high&-high).bit_length()-1 if high else (mask&-mask).bit_length()-1

def witness_conditions(p1,p2,n,variable,rotation,width):
    d=p1^p2;e=p1^n;out=[]
    one=(~d)&e&variable
    if one:
        i=pick_position(one,rotation,width);mask=1<<i
        out.append({'bits':[i],'mask':mask,'value':(p1&mask).bit_count()%2})
    zero=d&(~e)&variable;one=d&e&variable
    if zero and one:
        i=pick_position(zero,rotation,width);j=pick_position(one,rotation,width)
        bits=sorted([i,j]);mask=(1<<i)|(1<<j)
        out.append({'bits':bits,'mask':mask,'value':(p1&mask).bit_count()%2})
    for p in out:
        assert read_bit(p1,p)==read_bit(p2,p)==1 and read_bit(n,p)==0
    return out

def proposals(records,xs,base,kind,mode):
    start=time.perf_counter()
    eligible=[i for i,r in enumerate(records) if len(r[3])==2 and (mode=='INPUT' or chain.han(r[2]))]
    variable=0
    if eligible:
        first=xs[eligible[0]]
        for i in eligible:variable|=xs[i]^first
    width=2*WIDTH[kind];unique={};evaluated=0;trace=[]
    if mode=='ERROR':
        priority=sorted(eligible,key=lambda i:(math.log(base[i,0]),records[i][0],records[i][1]))
        groups=defaultdict(list)
        for i in priority:groups[records[i][2]].append(i)
        pairs=[]
        for ys in groups.values():
            for t in range(min(len(ys)-1,8)):
                i=ys[t]
                j=next((z for z in ys[t+1:] if records[z][0]!=records[i][0]),ys[t+1])
                if records[i][0]!=records[j][0]:pairs.append((i,j))
        pairs.sort(key=lambda pair:(math.log(base[pair[0],0])+math.log(base[pair[1],0]),pair))
    else:
        # No target or target likelihood enters this ordering or these pairs.
        priority=sorted(eligible,key=lambda i:(hashlib.sha256(str(xs[i]).encode('ascii')).digest(),records[i][0],records[i][1]))
        pairs=[(priority[t],priority[(t*17+1)%len(priority)]) for t in range(min(MAX_WITNESS,len(priority)))] if priority else []
    for t,(i,j) in enumerate(pairs):
        if evaluated>=MAX_WITNESS or len(unique)>=MAX_CANDIDATES:break
        if records[i][0]==records[j][0]:continue
        n=priority[(t*37+11)%len(priority)]
        if mode=='ERROR':
            n=next((z for z in priority[(t*37+11)%len(priority):] if records[z][2]!=records[i][2]),None)
            if n is None:continue
        evaluated+=1
        for condition in witness_conditions(xs[i],xs[j],xs[n],variable,t%width,width):
            key=(tuple(condition['bits']),condition['value'])
            if key in unique:continue
            if len(unique)>=MAX_CANDIDATES:break
            unique[key]=condition
            trace.append({'condition':condition,'rows':[i,j,n],
                          'docs':[records[z][0] for z in (i,j,n)],
                          'same_output_pair':records[i][2]==records[j][2]})
    ordered=[unique[k] for k in sorted(unique)]
    return ordered,{'mode':mode,'kind':kind,'witnesses':evaluated,'candidates':len(ordered),
                    'variable_mask':variable,'trace':trace,'seconds':time.perf_counter()-start,
                    'all_bit_pairs_enumerated':False,'input_proposer_reads_target_for_generation':False if mode=='INPUT' else True}

def confirmation(g,c,xg,xc,base,conditions,kind):
    pooled=fit_hist(g,xg,None);q0=probability(c,xc,None,pooled,base)
    docs=np.array([r[0] for r in c]);_,ag=arrays(g);_,ac=arrays(c);records=[]
    for condition in conditions:
        hist=fit_hist(g,xg,condition);q=probability(c,xc,condition,hist,base)
        gain=np.log2(q/q0);bg=branches(xg,condition);bc=branches(xc,condition)
        support_g=[int(np.sum(ag&(bg==b))) for b in range(2)]
        support_c=[int(np.sum(ac&(bc==b))) for b in range(2)]
        bits=2+len(condition['bits'])*math.ceil(math.log2(2*WIDTH[kind]));penalty=bits+math.log2(len(conditions)+1)
        docgain=[float(np.sum(gain[docs==d])) for d in CONFIRM]
        total=float(np.sum(gain));accepted=min(support_g+support_c)>=16 and total>penalty and sum(v>0 for v in docgain)>=4
        records.append({'condition':condition,'support_propose':support_g,'support_confirm':support_c,
                        'gain_bits':total,'description_bits':bits,'penalty_bits':penalty,
                        'doc_gain_bits':docgain,'accepted':accepted,'score':total-penalty})
    accepted=[r for r in records if r['accepted']]
    selected=min(accepted,key=lambda r:(-r['score'],tuple(r['condition']['bits']),r['condition']['value']))['condition'] if accepted else None
    return selected,records

def summarize(prob,records):
    loss=-np.log2(prob);docs=np.array([r[0] for r in records]);ids=sorted(chain.B)
    db=np.array([loss[docs==d].sum(axis=0) for d in ids]);bpc=loss.sum(axis=0)/len(records)
    rng=np.random.default_rng(11902);draw=rng.integers(0,len(ids),(2000,len(ids)))
    samples=db[draw].sum(axis=1);delta=samples[:,REFS]-samples[:,4,None]
    strongest=delta.min(axis=1);ci=np.quantile(strongest,[.025,.975]).tolist()
    gate=all(bpc[i]-bpc[4]>=.002 for i in REFS) and ci[0]>0
    return {'models':NAMES,'symbols':len(records),'bits':loss.sum(axis=0).tolist(),'bpc':bpc.tolist(),
            'doc_bits':db.tolist(),'doc_ids':ids,'references':REFS,'strongest_doc_ci':ci,
            'quality_gate':bool(gate),'status':'LIMITED_DEVELOPMENT_GAIN' if gate else 'NO_GAIN_IN_WITNESS_CONDITION_SCOPE',
            'independent_final_test':False,'stage2_percent':83,'goal_percent':0}

def fixture():
    # Construct actual canonical two-frame witnesses; verify the supplied parity primitive.
    g=int(chain.CODE[0]);n=int(chain.CODE[588]);p1=(g<<58)|g;p2=(n<<58)|n;negative=(g<<58)|n
    variable=p1^p2;ps=witness_conditions(p1,p2,negative,variable,0,116)
    assert any(len(p['bits'])==2 for p in ps)
    assert not witness_conditions(p1,p1,p1,variable,0,116)
    condition=next(p for p in ps if len(p['bits'])==2)
    for a in (g,n):
        for b in (g,n):
            assert read_bit((a<<58)|b,condition)==int(a==b)
    pairs=[(0xac00,0xac00),(0xae4c,0xae4c),(0xac00,0xae4c),(0xae4c,0xac00)]
    rows0=[(i,0,0xac00+(i%2)*588,pairs[i%4],None,False) for i in range(8)]
    xs0=[(p1,p2,negative,(n<<58)|g)[i%4] for i in range(8)]
    rows1=[(r[0],r[1],32 if i%2 else chain.EOS,r[3],r[4],r[5]) for i,r in enumerate(rows0)]
    first,_=proposals(rows0,xs0,np.ones((8,4)),'TRUE','INPUT')
    second,_=proposals(rows1,xs0,np.full((8,4),.001),'TRUE','INPUT')
    assert first==second
    targets=[0xac00,0xae4c,0xac1c]
    fake=[(0,i,y,(0xac00,0xac00),None,False) for i,y in enumerate(targets)]
    base=np.array([[1/M,1.,1/19,1/399]]*3)
    empty=np.zeros((2,19,21,28),dtype=np.int64)
    empty_q=probability(fake,[p1]*3,None,empty,base)
    assert np.max(np.abs(empty_q-base[:,0]))<1e-15
    sparse=empty.copy();sparse[0,0,0,0]=1
    sparse_q=probability(fake,[p1]*3,None,sparse,base)
    assert np.all(sparse_q>0)
    return {'parity_witness_conditions':ps,'same_input_conflict_generates_no_condition':True,
            'INPUT_targets_and_likelihood_changed_conditions_equal':True,
            'INPUT_fixture_conditions':first,'runtime_fallback':{'targets':targets,'empty_probability':empty_q.tolist(),'sparse_probability':sparse_q.tolist()},
            'scope':'Operator/witness checks only; not synthetic LM learnability or natural success.'}
