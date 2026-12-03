"""Causal variable binding, literal suffix transforms, and whole-word credit."""
import math
from array import array
from collections import defaultdict
import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import expit

COPY=((),())
SIZES=(19,21,28)

def discover(documents):
    evidence={}
    for identity,words in documents:
        for t,target in enumerate(words):
            for source in words[max(0,t-16):t]:
                common=0
                for a,b in zip(source,target):
                    if a!=b:break
                    common+=1
                for j in range(max(1,len(source)-3,len(target)-3),min(32,common)+1):
                    a=source[j:];b=target[j:]
                    if a==b:continue
                    key=(a,b);row=evidence.setdefault(key,{'stems':set(),'docs':set(),'count':0,'witnesses':[]})
                    row['stems'].add(source[:j]);row['docs'].add(identity);row['count']+=1
                    if len(row['witnesses'])<16:row['witnesses'].append((identity,t,j,source,target))
    eligible=[(key,row) for key,row in evidence.items() if len(row['stems'])>=3 and len(row['docs'])>=2]
    eligible.sort(key=lambda item:(-len(item[1]['stems']),-len(item[1]['docs']),-item[1]['count'],item[0]))
    selected={};by_a=defaultdict(int)
    for key,row in eligible:
        if len(selected)>=256:break
        if by_a[key[0]]>=8:continue
        by_a[key[0]]+=1
        selected[key]={'support':len(row['stems']),'documents':len(row['docs']),'observations':row['count'],'witnesses':row['witnesses']}
    return selected,{'generated':len(evidence),'eligible':len(eligible),'selected':len(selected)}

def propose(bank,catalogue,cache_only=False):
    """No current target or future argument is accepted here."""
    copies=[];transforms=[];index=defaultdict(list)
    if not cache_only:
        for (a,b),row in catalogue.items():index[a].append((b,row['support']))
    context=bank[-1] if bank else ()
    for age,source in enumerate(reversed(bank[-16:]),start=1):
        copies.append({'word':source,'stem':source,'rule':COPY,'age':age,'support':1,'context':context})
        if cache_only:continue
        for width in range(min(3,len(source)-1)+1):
            a=source[-width:] if width else ();stem=source[:-width] if width else source
            if not 1<=len(stem)<=32:continue
            for b,support in index.get(a,()):
                word=stem+b
                if not word or len(word)>64:continue
                transforms.append({'word':word,'stem':stem,'rule':(a,b),'age':age,'support':support,'context':context})
    transforms.sort(key=lambda p:(-math.log(p['support'])+math.log1p(p['age']),p['age'],p['rule'],p['word']))
    return copies+transforms[:16]

class Language:
    def __init__(self,book,kind,seed,rule_ids):
        assert kind in ('NATIVE','SHUFFLE','FREE','NO_BIT','CACHE_FREE')
        self.kind=kind;self.rule_ids=rule_ids;self.rules=len(rule_ids);self.start=self.rules+1
        self.parameters=self.start+(15123 if kind in ('FREE','CACHE_FREE') else 2595 if kind in ('NATIVE','SHUFFLE') else 0)
        self.fragments=[];self.inverse=[];rng=np.random.default_rng(seed)
        for (shift,width),indices in zip(((37,21),(23,14),(0,23)),([i*588 for i in range(19)],[i*28 for i in range(21)],range(28))):
            values=[(book['native58'][i]>>shift)&((1<<width)-1) for i in indices]
            self.fragments.append(values);self.inverse.append({v:i for i,v in enumerate(values)})
        self.permuted=[rng.permutation(v).tolist() for v in self.fragments] if kind=='SHUFFLE' else self.fragments

    def fields(self,code):
        if code is None:return SIZES
        return tuple(self.inverse[f][(code>>shift)&((1<<width)-1)] for f,(shift,width) in enumerate(((37,21),(23,14),(0,23))))

    def feature_code(self,code):
        if code is None:return 0
        if self.kind!='SHUFFLE':return code
        return sum(self.permuted[f][i]<<shift for f,(i,shift) in enumerate(zip(self.fields(code),(37,23,0))))

    def row(self,program):
        index=[self.rule_ids[program['rule']],self.rules];values=[1.,-math.log1p(program['age'])]
        if self.kind=='NO_BIT':return index,values
        context=program['context'];stem=program['stem'];b=program['rule'][1]
        target=b[0] if b else program['word'][-1]
        slots=(stem[-1],context[-1] if context else None,context[-2] if len(context)>1 else None)
        if self.kind in ('FREE','CACHE_FREE'):
            tf=self.fields(target);offset=self.start
            for slot in slots:
                sf=self.fields(slot)
                for f,n in enumerate(SIZES):
                    for g,m in enumerate(SIZES):index.append(offset+sf[f]*(m+1)+tf[g]);values.append(1.);offset+=(n+1)*(m+1)
            assert offset==self.parameters
        else:
            t=self.feature_code(target)
            for k,slot in enumerate(slots):
                source=self.feature_code(slot);difference=source^t
                while difference:
                    low=difference&-difference;index.append(self.start+863*k+low.bit_length()-1);values.append(1.);difference-=low
                for tb in range(23):
                    if not source&(1<<tb):continue
                    for cb in range(21):
                        if t&(1<<(37+cb)):index.append(self.start+863*k+58+21*tb+cb);values.append(1.)
                    for vb in range(14):
                        if t&(1<<(23+vb)):index.append(self.start+863*k+58+483+14*tb+vb);values.append(1.)
                if slot is None:index.append(self.start+2589+2*k);values.append(1.)
                if target is None:index.append(self.start+2590+2*k);values.append(1.)
        return index,values

def matrix(groups,language,total_events,constant_bits):
    columns=array('i');values=array('d');indptr=array('i',[0]);starts=[];group_ids=[];prior=[];correct=[];logbase=[];logboundary=[]
    for g,group in enumerate(groups):
        assert group['programs'];starts.append(len(prior));logbase.append(group['logbase']);logboundary.append(group['logboundary'])
        for program in group['programs']:
            ix,v=language.row(program);columns.extend(ix);values.extend(v);indptr.append(len(values))
            prior.append(math.log(program['support'])-math.log1p(program['age']));correct.append(program['word']==group['target']);group_ids.append(g)
    x=csr_matrix((np.frombuffer(values,dtype=np.float64),np.frombuffer(columns,dtype=np.int32),np.frombuffer(indptr,dtype=np.int32)),shape=(len(prior),language.parameters))
    return {'X':x,'starts':np.asarray(starts,dtype=np.int64),'groups':np.asarray(group_ids,dtype=np.int32),'prior':np.asarray(prior),'correct':np.asarray(correct,dtype=float),'logbase':np.asarray(logbase),'logboundary':np.asarray(logboundary),'events':total_events,'constant_bits':constant_bits}

def objective(theta,data,ridge):
    x=data['X'];alpha=theta[-1];lam=float(expit(alpha));residual=np.asarray(x@theta[:-1]).ravel();score=data['prior']+residual
    if x.shape[0]==0:return data['constant_bits']/data['events'],np.zeros_like(theta)
    starts=data['starts'];groups=data['groups'];maximum=np.maximum.reduceat(score,starts)
    ex=np.exp(score-maximum[groups]);z=np.add.reduceat(ex,starts);weights=ex/z[groups]
    hit=np.add.reduceat(weights*data['correct'],starts)
    lc=np.full(len(hit),-np.inf);positive=hit>0;lc[positive]=np.log(hit[positive])+data['logboundary'][positive]
    lb=data['logbase'];lm=np.logaddexp(math.log1p(-lam)+lb,math.log(lam)+lc)
    responsibility=np.exp(math.log(lam)+lc-lm)
    conditional=weights*data['correct']/np.where(hit[groups]>0,hit[groups],1.)
    dscore=responsibility[groups]*(weights-conditional)/(math.log(2)*data['events'])
    penalty=ridge*float(np.mean(residual**2));dscore+=2*ridge*residual/len(residual)
    gradient=np.r_[np.asarray(x.T@dscore).ravel(),float(np.sum(lam-responsibility))/(math.log(2)*data['events'])]
    loss=(data['constant_bits']-float(lm.sum())/math.log(2))/data['events']+penalty
    return loss,gradient

def score_programs(programs,language,theta):
    scores=[]
    for p in programs:
        ix,v=language.row(p);scores.append(math.log(p['support'])-math.log1p(p['age'])+float(np.dot(theta[ix],v)))
    scores=np.asarray(scores);e=np.exp(scores-scores.max());return e/e.sum()

def character_filter(programs,weights,base_probabilities,han_masses,observed,is_han,lam):
    """Independent sequential path posterior, including the real non-Han boundary."""
    wb=1-lam;wp=lam*np.asarray(weights,dtype=float);result=[]
    for position,(y,p0,h) in enumerate(zip(observed,base_probabilities,han_masses)):
        emissions=[]
        for program in programs:
            word=program['word']
            if position<len(word):emissions.append(float(word[position]==y))
            elif position==len(word):emissions.append(0. if is_han(y) else p0/(1-h))
            else:emissions.append(0.)
        emissions=np.asarray(emissions);q=float(wb*p0+wp@emissions)
        assert 0<q<=1+1e-10
        result.append(q);wb=wb*p0/q;wp=wp*emissions/q
        assert abs(wb+wp.sum()-1)<1e-9
    return result
