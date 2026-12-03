"""Separate Unicode/Counter reconstruction, without production probability functions."""
import math
from collections import Counter,defaultdict
import numpy as np
START=0x110001;EOS=0x110000;U=1/(EOS-2048+1)
LAYERS=[('U',1),('c1',16),('c2',16),('u',32),('RECENT',32)]
NAMES=['R','FIXED_JOINT','FIXED_FIELD','JOINT_TRUE','NODE_GLOBAL','NODE_TRUE','NODE_STATIC','NODE_TOKEN','NODE_SHUF','NODE_JAMO']
KINDS=['TRUE','TRUE','STATIC','TOKEN','SHUFFLE','JAMO']
def han(y):return 0xac00<=y<=0xd7a3
def fields(y):
    a,z=divmod(y-0xac00,588);b,t=divmod(z,28);return a,b,t
def active(s):return bool(s[2]) and han(s[1])
def enabled(s):return len(s[3])>=2 and len(s[2])<=4 and all('가'<=ch<='힣' for ch in s[2])
def advance(s,y):
    p2,p,word,history=s
    if y==EOS:return p,y,'',history
    ch=chr(y)
    if ch.isspace():return p,y,'',history[-1:]+(word,)
    return p,y,word+ch,history
def key(s,n):
    if n=='U':return ()
    if n=='c1':return (s[1],)
    if n=='c2':return s[:2]
    if n=='u':return s[2]
    return s[3][-1],s[2]
def ctx(kind,last,codec,perm):
    if kind=='STATIC':return 0
    if kind=='TOKEN':return codec['native58'][last-0xac00]
    if kind=='JAMO':return (last-0xac00)%28
    if kind=='SHUFFLE':last=0xac00+perm[last-0xac00]
    return codec['jong_values'][(last-0xac00)%28]
def stats(hist):
    C=Counter();CV=Counter()
    for y,n in hist.items():a,b,t=fields(y);C[a]+=n;CV[a,b]+=n
    return dict(hist),sum(hist.values()),dict(C),dict(CV)
def reconstruct(docs,ids,codec,perm):
    raw={n:defaultdict(Counter) for n,a in LAYERS};shared={m:defaultdict(Counter) for m in ['TRUE','STATIC','TOKEN','SHUFFLE','JAMO']}
    for d in sorted(ids):
        state=(START,START,'',())
        for y in docs[d]:
            for n,a in LAYERS:
                if n in ['u','RECENT'] and not enabled(state):continue
                raw[n][key(state,n)][y]+=1
            if active(state) and han(y):
                for m in shared:shared[m][ctx(m,state[1],codec,perm)][y]+=1
            state=advance(state,y)
    projected={}
    for n,groups in raw.items():
        out={}
        for k,hist in groups.items():
            hh={y:q for y,q in hist.items() if han(y)};hg,nh,C,CV=stats(hh)
            out[k]=(dict(hist),sum(hist.values()),nh,C,CV)
        projected[n]=out
    return raw,projected,shared,{m:{k:stats(v) for k,v in groups.items()} for m,groups in shared.items()}
def prior(projected,state,y):
    a,b,t=fields(y) if han(y) else (0,0,0)
    r,h,c,cv=U,11172*U,588*U,28*U
    for n,tau in LAYERS:
        if n in ['u','RECENT'] and not enabled(state):continue
        hist,N,H,C,CV=projected[n].get(key(state,n),({},0,0,{},{}))
        r=(hist.get(y,0)+tau*r)/(N+tau);h=(H+tau*h)/(N+tau)
        c=(C.get(a,0)+tau*c)/(N+tau);cv=(CV.get((a,b),0)+tau*cv)/(N+tau)
    return r,h,c,cv
def conditional(tab,y,base):
    r,h,c,cv=base;rr=(c/h,cv/c,r/cv)
    if tab is None:return rr,rr
    glyph,N,C,CV=tab;a,b,t=fields(y);nc=C.get(a,0);ncv=CV.get((a,b),0)
    return rr,((nc+64*rr[0])/(N+64),(ncv+64*rr[1])/(nc+64),(glyph.get(y,0)+64*rr[2])/(ncv+64))
def node_mix(book,k,r,s):
    lr,ls=book.get(k,[0.,0.])[:2]
    return math.exp(float(np.logaddexp(lr+math.log(r),ls+math.log(s))-np.logaddexp(lr,ls)))
def predict(tables,projected,state,y,codec,perm,books):
    base=prior(projected,state,y);r,h,c,cv=base
    if not active(state) or not han(y):return [r]*10,[]
    context=ctx('TRUE',state[1],codec,perm);rr,ss=conditional(tables['TRUE'].get(context),y,base)
    sy=h*math.prod(ss);q=node_mix(books['JOINT_TRUE'],(context,),r,sy)
    out=[r,(r+sy)/2,h*math.prod((a+b)/2 for a,b in zip(rr,ss)),q]
    ticket=[('JOINT_TRUE',(context,),r,sy,q)]
    a,b,t=fields(y)
    for name,kind in zip(NAMES[4:],KINDS):
        context=ctx(kind,state[1],codec,perm);source=0 if name=='NODE_GLOBAL' else context
        rr,ss=conditional(tables[kind].get(context),y,base);ks=[(source,0),(source,1,a),(source,2,a,b)];pp=[]
        for k,rp,sp in zip(ks,rr,ss):
            v=node_mix(books[name],k,rp,sp);pp.append(v);ticket.append((name,k,rp,sp,v))
        out.append(h*math.prod(pp))
    return out,ticket
def observe(books,ticket):
    for name,key,r,s,q in ticket:
        a,b,loss,count=books[name].get(key,[0.,0.,0.,0])
        books[name][key]=[a+math.log(r),b+math.log(s),loss-math.log2(q),count+1]
