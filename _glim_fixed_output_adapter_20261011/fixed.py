from collections import Counter
HAN0,HAN1,EOS=0xAC00,0xD7A4,0x110000
M=1112065
SHIFTS=((37,21),(23,14),(0,23))

class FixedRead:
    def __init__(self,book):
        self.codes=book['native58']
        self.fields=[tuple((code>>s)&((1<<w)-1) for s,w in SHIFTS) for code in self.codes]

    def counts(self,hist):
        c=Counter();cv=Counter()
        for y,n in hist.items():
            if not HAN0<=y<HAN1 or type(n)!=int or n<=0:raise ValueError('invalid histogram')
            a,b,_=self.fields[y-HAN0];c[a]+=n;cv[a,b]+=n
        return sum(hist.values()),c,cv

    def compile(self,tables,ns,state,hist):
        bg=1/M;extra={}
        for name,alpha in ns['LAYERS']:
            if name in ('u','RECENT') and not ns['state_active'](state):continue
            count,n=tables[name].get(ns['state_key'](state,name),({},0))
            factor=alpha/(n+alpha);bg*=factor
            extra={y:v*factor for y,v in extra.items()}
            for y,k in count.items():extra[y]=extra.get(y,0)+k/(n+alpha)
        c=Counter();cv=Counter();mh=11172*bg
        for y,mass in extra.items():
            if HAN0<=y<HAN1:
                a,b,_=self.fields[y-HAN0];c[a]+=mass;cv[a,b]+=mass;mh+=mass
        n,nc,ncv=self.counts(hist)
        enabled=bool(state[2]) and HAN0<=state[1]<HAN1
        def probability(y):
            if type(y)!=int or not 0<=y<=EOS or 0xD800<=y<=0xDFFF:raise ValueError('invalid output')
            r=bg+extra.get(y,0.)
            if not enabled or not HAN0<=y<HAN1 or not n:return r
            a,b,_=self.fields[y-HAN0];mc=588*bg+c.get(a,0.);mcv=28*bg+cv.get((a,b),0.)
            pc=(nc.get(a,0)+64*mc/mh)/(n+64)
            pv=(ncv.get((a,b),0)+64*mcv/mc)/(nc.get(a,0)+64)
            pt=(hist.get(y,0)+64*r/mcv)/(ncv.get((a,b),0)+64)
            return .5*r+.5*mh*pc*pv*pt
        return probability,bg,extra,mh

    def probability(self,models,tables,ns,state,y):
        key=self.codes[state[1]-HAN0]&((1<<23)-1) if HAN0<=state[1]<HAN1 else None
        hist=models.get(key,{})
        return self.compile(tables,ns,state,hist)[0](y)
