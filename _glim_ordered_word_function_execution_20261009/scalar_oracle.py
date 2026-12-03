"""Independent Unicode/parser/function/output oracle. No production imports.

No file access or fit on import. Frozen parent parameters are interpreted,
not independently fitted. Float output coefficients are never optimized here.
"""
import math
from collections import Counter
from functools import lru_cache

EOS=1114112;START=1114113
UNIFORM=1/(EOS-2048+1)
LAYERS=(('U',1),('c1',16),('c2',16),('u',32),('RECENT',32))
SIZES={'COMPOSE':4,'SOURCE':4,'CONTEXT':4,'PAIR':16,'VALID_CONST':1}
HAN=lambda y:44032<=y<=55203

def code(y,kind,book,permutation):
    width=15 if kind=='JAMO' else 58
    if not HAN(y):return 2**(width+1) if y!=EOS and chr(y).isspace() else 0
    ordinal=y-44032
    if kind=='SHUFFLE':ordinal=permutation[ordinal]
    if kind=='JAMO':
        value=(ordinal//588)*2**10+(ordinal//28%21)*2**5+ordinal%28
    else:value=book['native58'][ordinal]
    return 2**width+value

def records(document):
    previous2=previous=START;prefix='';history=[];recent=[]
    for position,row in enumerate(document):
        y=row['y'];assert row['position']==position
        state=(previous2,previous,prefix,tuple(history))
        active=HAN(y) and len(recent)==2
        eligible=active and not prefix and len(history)==2 and all(history)
        yield row,state,tuple(recent),active,eligible
        previous2,previous=previous,y
        if y==EOS:prefix=''
        elif chr(y).isspace():history=(history+[prefix])[-2:];prefix=''
        else:prefix+=chr(y)
        if HAN(y):recent=(recent+[y])[-2:]

def classes(documents,descriptor,kind,book,permutation):
    @lru_cache(maxsize=20000)
    def word(text):
        if not text or any(not HAN(ord(ch)) for ch in text):return None
        mode=descriptor['summary'];out=[0,1] if mode in ('ORDERED','LENGTH_PARITY') else [0,0]
        for ch in text:
            value=code(ord(ch),kind,book,permutation)
            glyph=[(value//2**descriptor['first'])%2,(value//2**descriptor['second'])%2]
            if mode=='ORDERED':out=[glyph[out[0]],glyph[out[1]]]
            elif mode=='LENGTH_PARITY':out=[1-out[0],1-out[1]]
            elif mode=='LAST':out=glyph
            elif mode=='OR':out=[int(bool(out[i] or glyph[i])) for i in (0,1)]
            else:out=[(out[i]+glyph[i])%2 for i in (0,1)]
        return tuple(out)
    projection=descriptor['projection'];result=[];active_mass=0;eligible_mass=0
    for document in documents:
        groups=[]
        for row,state,recent,active,eligible in records(document):
            history=state[3];older=word(history[0]) if len(history)==2 else None
            source=word(history[1]) if len(history)==2 else None
            if older is None or source is None:q=None
            else:
                a=older[0]+2*older[1];b=source[0]+2*source[1]
                if projection=='VALID_CONST':q=0
                elif projection=='SOURCE':q=b
                elif projection=='CONTEXT':q=a
                elif projection=='PAIR':q=4*a+b
                else:q=source[older[0]]+2*source[older[1]]
                if eligible:
                    eligible_mass+=1
                    if source[0]!=source[1]:active_mass+=1
            groups.append(q)
        result.append(groups)
    return result,{'strict_valid_eligible_rows':eligible_mass,
                   'nonconstant_source_eligible_rows':active_mass,
                   'source_nonconstant_fraction':active_mass/eligible_mass if eligible_mass else None}

def grouped(documents,visits,size):
    bydoc=[[[0]*19 for _ in range(size)] for _ in documents]
    for d,(document,groups) in enumerate(zip(documents,visits)):
        for row,q in zip(document,groups):
            if row['c']>=0 and q is not None:bydoc[d][q][row['c']]+=1
    total=[[sum(doc[q][c] for doc in bydoc) for c in range(19)] for q in range(size)]
    return total,bydoc

def read(row,q,model):
    if model['type']=='ROOT' or q is None or row['c']<0:return row['fixed_probability']
    if model['type']=='COUNT':
        hist=model['counts'][q];n=sum(hist)
        if not n:return row['fixed_probability']
        pc=(hist[row['c']]+64*row['prior_c'])/(n+64)
    else:
        hist=model['counts'];n=sum(hist)
        if not n:return row['fixed_probability']
        source=q%4;context=q//4;theta=model['coefficients'];logits=[]
        for c in range(19):
            value=math.log((hist[c]+64*row['prior_c_vector'][c])/(n+64))
            if c<18:
                value+=theta[c]
                if source<3:value+=theta[18+18*source+c]
                if context<3:value+=theta[72+18*context+c]
            logits.append(value)
        maximum=max(logits);weights=[math.exp(x-maximum) for x in logits]
        pc=weights[row['c']]/math.fsum(weights)
    value=.5*row['lexical_probability']+.5*row['han_mass']*pc*row['tail']
    assert 0<value<=1
    return value

def replay(model,documents,kind,book,permutation,excluded=False):
    if model['type']=='ROOT':visits=[[None]*len(d) for d in documents];diagnostic={}
    else:visits,diagnostic=classes(documents,model['descriptor'],kind,book,permutation)
    total=bydoc=None
    if model['type']=='COUNT':total,bydoc=grouped(documents,visits,SIZES[model['descriptor']['projection']])
    values=[];docbits=[]
    for d,(document,groups) in enumerate(zip(documents,visits)):
        local=model
        if excluded:
            assert model['type']=='COUNT'
            local=dict(model,counts=[[x-y for x,y in zip(hist,bydoc[d][q])] for q,hist in enumerate(total)])
        probs=[read(row,q,local) for row,q in zip(document,groups)]
        values.extend(probs);docbits.append(math.fsum(-math.log2(p) for p in probs))
    return values,docbits,visits,total,bydoc,diagnostic

def immutable(value):return tuple(immutable(x) for x in value) if isinstance(value,list) else value

def project_parent(encoded):
    projected={}
    for name,groups in encoded.items():
        table={}
        for key,entries,n in groups:
            hist=dict(entries);assert sum(hist.values())==n
            cho=Counter();cv=Counter();mass=0
            for y,count in hist.items():
                assert 0<=y<=EOS and not 55296<=y<=57343
                if HAN(y):
                    ordinal=y-44032;cho[ordinal//588]+=count;cv[ordinal//28]+=count;mass+=count
            table[immutable(key)]=(hist,n,mass,dict(cho),dict(cv))
        projected[name]=table
    assert set(projected)=={name for name,_ in LAYERS}
    return projected

def pack_word(text,book):
    return tuple(('G',book['native58'][ord(ch)-44032]) if HAN(ord(ch)) else ('U',ord(ch)) for ch in text)

def prior(projected,state,y,book):
    older,previous,prefix,history=state
    keys={'U':(),'c1':(previous,),'c2':(older,previous)}
    enabled=len(history)>=2 and len(prefix)<=4 and all(HAN(ord(ch)) for ch in prefix)
    if enabled:
        packed=pack_word(prefix,book);keys['u']=packed;keys['RECENT']=(pack_word(history[-1],book),packed)
    r=UNIFORM;h=11172*UNIFORM;cho=[588*UNIFORM]*19
    cv_index=(y-44032)//28 if HAN(y) else 0;cv=28*UNIFORM
    for name,alpha in LAYERS:
        if name not in keys:continue
        counts,n,nh,cc,vv=projected[name].get(keys[name],({},0,0,{},{}))
        r=(counts.get(y,0)+alpha*r)/(n+alpha)
        h=(nh+alpha*h)/(n+alpha)
        cho=[(cc.get(c,0)+alpha*cho[c])/(n+alpha) for c in range(19)]
        cv=(vv.get(cv_index,0)+alpha*cv)/(n+alpha)
    c=(y-44032)//588 if HAN(y) else 0
    vector=[x/h for x in cho]
    assert abs(math.fsum(vector)-1)<1e-12
    return (r,h,cho[c],cv),vector

def inherited_counts(documents):
    pool=[];source=[];words=[]
    for document in documents:
        glyph=Counter();src=[[0]*19 for _ in range(28)];word=[0]*19
        for row,state,recent,active,eligible in records(document):
            if active:
                z=row['y']-44032;glyph[z]+=1;src[(recent[-1]-44032)%28][z//588]+=1
                if eligible:word[z//588]+=1
        pool.append(glyph);source.append(src);words.append(word)
    return pool,source,words

def count_view(counts,exclude=None):
    pool,source,words=counts;glyph=Counter();src=[[0]*19 for _ in range(28)];wc=[0]*19
    for d in range(len(pool)):
        if d==exclude:continue
        glyph.update(pool[d])
        for t in range(28):
            for c in range(19):src[t][c]+=source[d][t][c]
        for c in range(19):wc[c]+=words[d][c]
    cho=Counter();cv=Counter()
    for y,n in glyph.items():cho[y//588]+=n;cv[y//28]+=n
    return glyph,cho,cv,src,wc

def root_read(row,state,recent,active,eligible,base,view):
    r,h,rc,rcv=base
    if not active:return r,None
    z=row['y']-44032;c=z//588;glyph,cho,cv,source,words=view
    nc=cho[c];nv=cv[z//28];ng=glyph[z];N=sum(glyph.values())
    tail=(nv+64*rcv/rc)/(nc+64)*(ng+64*r/rcv)/(nv+64)
    sh=source[(recent[-1]-44032)%28];sn=sum(sh)
    pc=(sh[c]+64*rc/h)/(sn+64) if sn else (nc+64*rc/h)/(N+64)
    if eligible:pc=(words[c]+64*rc/h)/(sum(words)+64)
    return .5*r+.5*h*pc*tail,tail
