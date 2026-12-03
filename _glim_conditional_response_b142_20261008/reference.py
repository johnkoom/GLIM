"""Independent Unicode count algebra; no imports of production code."""
from collections import defaultdict,Counter
from pathlib import Path
import json,math
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
A={0,9,13,24,28,32,38,49,53,69,80,84,88};B={2,11,22,26,30,34,47,51,55,78,82,86,90}
EOS=0x110000;START=0x110001;U=1/(EOS-2048+1)
LAYERS=[('U',1),('c1',16),('c2',16),('u',32),('RECENT',32)]
def han(y):return 44032<=y<=55203
def fields(y):return ((y-44032)//588,((y-44032)//28)%21,(y-44032)%28)
def active(s):return bool(s[2]) and han(s[1])
def available(s):return active(s) and bool(s[3]) and bool(s[3][-1]) and han(ord(s[3][-1][-1]))
def parent_active(s):return len(s[3])>=2 and len(s[2])<=4 and all('가'<=x<='힣' for x in s[2])
def key(s,name):
    if name=='U':return ()
    if name=='c1':return (s[1],)
    if name=='c2':return s[:2]
    if name=='u':return s[2]
    return (s[3][-1],s[2])
def advance(s,y):
    if y==EOS:return (s[1],y,'',s[3])
    if chr(y).isspace():return (s[1],y,'',s[3][-1:]+(s[2],))
    return (s[1],y,s[2]+chr(y),s[3])
def documents(ids):
    with np.load(ROOT/'_glim_natural_transport_b71_20261003'/'TRAIN_ROWS.npz',allow_pickle=False) as z:
        return {d:list(map(int,z['y'][z['doc']==d])) for d in sorted(ids)}
def compile_hist(h):
    C=np.zeros(19);CV=Counter();nh=0
    for y,n in h.items():
        if han(y):a,b,t=fields(y);C[a]+=n;CV[a,b]+=n;nh+=n
    return (h,sum(h.values()),nh,C,CV)
def build():
    docs=documents(A);raw={n:defaultdict(Counter) for n,a in LAYERS};perdoc={};structure={};ss=defaultdict(Counter)
    for d in sorted(A):
        s=(START,START,'',());own={n:{} for n,a in LAYERS};sx={}
        for y in docs[d]:
            for n,a in LAYERS:
                if n in ('u','RECENT') and not parent_active(s):continue
                k=key(s,n);raw[n][k][y]+=1
                if k not in own[n]:own[n][k]=np.zeros(21)
                row=own[n][k];row[0]+=1
                if han(y):row[1]+=1;row[2+fields(y)[0]]+=1
            if active(s) and han(y):
                t=fields(s[1])[2];ss[t][y]+=1
                if t not in sx:sx[t]=np.zeros(20)
                sx[t][0]+=1;sx[t][1+fields(y)[0]]+=1
            s=advance(s,y)
        perdoc[d]=own;structure[d]=sx
    raw={n:{k:compile_hist(h) for k,h in gs.items()} for n,gs in raw.items()}
    ss={t:compile_hist(h) for t,h in ss.items()}
    return docs,raw,perdoc,ss,structure
def prior(raw,s,y):
    r=U;mh=11172*U;mc=np.full(19,588*U);mcv=28*U
    cc,vv,tt=fields(y) if han(y) else (0,0,0)
    for n,a in LAYERS:
        if n in ('u','RECENT') and not parent_active(s):continue
        h,N,nh,C,CV=raw[n].get(key(s,n),({},0,0,np.zeros(19),{}))
        r=(h.get(y,0)+a*r)/(N+a);mh=(nh+a*mh)/(N+a)
        mc=(C+a*mc)/(N+a);mcv=(CV.get((cc,vv),0)+a*mcv)/(N+a)
    return r,mh,mc,mcv
def structured(raw,ss,s,y):
    r,mh,mc,mcv=prior(raw,s,y)
    if not active(s) or not han(y):return r,r,None
    cc,vv,tt=fields(y);t=fields(s[1])[2]
    h,N,nh,C,CV=ss.get(t,({},0,0,np.zeros(19),{}))
    pc=(C+64*mc/mh)/(N+64)
    pv=(CV.get((cc,vv),0)+64*mcv/mc[cc])/(C[cc]+64)
    pt=(h.get(y,0)+64*r/mcv)/(CV.get((cc,vv),0)+64)
    return r,mh*pc[cc]*pv*pt,pc
def offsets(raw,own,ss,sx,s):
    mh=11172*U;mc=np.full(19,588*U)
    for n,a in LAYERS:
        if n in ('u','RECENT') and not parent_active(s):continue
        k=key(s,n);h,N,nh,C,CV=raw[n].get(k,({},0,0,np.zeros(19),{}));deduct=own[n].get(k,np.zeros(21))
        N-=deduct[0];nh-=deduct[1];C=C-deduct[2:]
        assert min(C)>=0 and N>=0 and nh>=0
        mc=(C+a*mc)/(N+a);mh=(nh+a*mh)/(N+a)
    t=fields(s[1])[2];h,N,nh,C,CV=ss.get(t,({},0,0,np.zeros(19),{}));deduct=sx.get(t,np.zeros(20))
    return (C-deduct[1:]+64*mc/mh)/(N-deduct[0]+64)
