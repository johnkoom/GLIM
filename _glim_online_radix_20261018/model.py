"""Direct-code whole-character count LM; identical rules for all backends.

Unicode occurs only in input encoding and audit export, never in train/read.
The five parent layers and fixed B114-style conditional route are preserved.
"""
from collections import Counter
from array import array
from bisect import bisect_left
import math
from radix import Pool, CountMap

M = 1112065
LAYERS = (('U',1),('c1',16),('c2',16),('u',32),('RECENT',32))
ALPHAS = dict(LAYERS)

class Codec:
    def __init__(self, kind, book):
        self.kind = kind
        self.payload = 58 if kind == 'GLIM' else 21
        self.width = self.payload + 2
        self.mask = (1 << self.payload)-1
        self.eos = 3 << self.payload
        self.start = self.eos | 1
        if kind == 'GLIM':
            # Store field fragments, not a Unicode-addressed table in the model.
            codes = book['native58']
            self.fragments = (tuple(codes[i*588] >> 37 for i in range(19)),
                              tuple((codes[i*28] >> 23)&16383 for i in range(21)),
                              tuple(codes[i]&((1<<23)-1) for i in range(28)))
        elif kind not in ('PACKED','INTEGER'):
            raise ValueError('codec')

    def encode(self, text):
        out=[]
        for ch in text:
            scalar=ord(ch)
            if 0xAC00 <= scalar <= 0xD7A3:
                i=scalar-0xAC00;c,v,t=i//588,(i//28)%21,i%28
                if self.kind=='GLIM':
                    cs,vs,ts=self.fragments;value=(cs[c]<<37)|(vs[v]<<23)|ts[t]
                elif self.kind=='PACKED':value=(c<<10)|(v<<5)|t
                else:value=i
            else:
                if 0xD800<=scalar<=0xDFFF:raise ValueError('surrogate')
                value=((2 if ch.isspace() else 1)<<self.payload)|scalar
            out.append(value)
        return out+[self.eos]

    def han(self,value):return value>>self.payload==0
    def fields(self,value):
        if not self.han(value):raise ValueError('not Hangul')
        if self.kind=='GLIM':return value>>37,(value>>23)&16383,value&((1<<23)-1)
        if self.kind=='PACKED':return value>>10,(value>>5)&31,value&31
        return value//588,(value//28)%21,value%28

    def initial(self):return (self.start,self.start,(),())
    def keys(self,state):
        older,last,prefix,words=state
        result=[('U',()),('c1',(last,)),('c2',(older,last))]
        if len(words)>=2 and len(prefix)<=4 and all(self.han(v) for v in prefix):
            result += [('u',prefix),('RECENT',(words[-1],prefix))]
        return result
    def advance(self,state,value):
        older,last,prefix,words=state
        tag=value>>self.payload
        if tag==3:return (last,value,(),words)
        if tag==2:return (last,value,(),words[-1:]+(prefix,))
        return (last,value,prefix+(value,),words)

class DictMap:
    def __init__(self):self.data={};self.total=0
    def increment(self,key,amount=1):
        self.data[key]=self.data.get(key,0)+amount;self.total+=amount
    def get(self,key,default=0):return self.data.get(key,default)
    def items(self):return self.data.items()

class SortedMap:
    """Compact sorted exact integers. Training uses the same dynamic dict baseline."""
    def __init__(self,source):
        pairs=sorted(source.items());self.total=source.total
        maximum=max((k for k,v in pairs),default=0)
        self.keys=array('I' if maximum < 1<<32 else 'Q',(k for k,v in pairs))
        maximum=max((v for k,v in pairs),default=0)
        self.values=array('H' if maximum < 1<<16 else 'I' if maximum < 1<<32 else 'Q',(v for k,v in pairs))
    def get(self,key,default=0):
        i=bisect_left(self.keys,key)
        return self.values[i] if i<len(self.keys) and self.keys[i]==key else default
    def items(self):return zip(self.keys,self.values)

class LM:
    def __init__(self,codec,backend):
        self.codec=codec;self.backend=backend;self.pool=Pool(codec.width) if backend=='RADIX' else None
        self.parent={};self.routes={};self.marginals={};self.route_marginals={}
    def newmap(self):return CountMap(self.pool) if self.pool else DictMap()
    @staticmethod
    def margin_increment(margin,fields):
        margin[0]+=1;margin[1][fields[0]]+=1;margin[2][fields[:2]]+=1
    def train_document(self,values):
        state=self.codec.initial()
        for y in values:
            han=self.codec.han(y);fields=self.codec.fields(y) if han else None
            for key in self.codec.keys(state):
                if key not in self.parent:
                    self.parent[key]=self.newmap();self.marginals[key]=[0,Counter(),Counter()]
                self.parent[key].increment(y)
                if han:self.margin_increment(self.marginals[key],fields)
            if han and state[2] and self.codec.han(state[1]):
                source=self.codec.fields(state[1])[2]
                if source not in self.routes:
                    self.routes[source]=self.newmap();self.route_marginals[source]=[0,Counter(),Counter()]
                self.routes[source].increment(y);self.margin_increment(self.route_marginals[source],fields)
            state=self.codec.advance(state,y)
    def finish(self):
        if self.backend=='CSR':
            for bank in (self.parent,self.routes):
                for key in bank:bank[key]=SortedMap(bank[key])
    def probability(self,state,y):
        p=1/M;mh=11172/M;mc=588/M;mcv=28/M
        han=self.codec.han(y)
        fields=self.codec.fields(y) if han else None
        for key in self.codec.keys(state):
            row=self.parent.get(key)
            if row is None:continue
            alpha=ALPHAS[key[0]];den=row.total+alpha
            p=(row.get(y)+alpha*p)/den
            if han:
                nh,cs,cvs=self.marginals[key]
                mh=(nh+alpha*mh)/den;mc=(cs[fields[0]]+alpha*mc)/den;mcv=(cvs[fields[:2]]+alpha*mcv)/den
        if not han or not state[2] or not self.codec.han(state[1]):return p
        source=self.codec.fields(state[1])[2];row=self.routes.get(source)
        if row is None:return p
        total,cs,cvs=self.route_marginals[source];nc=cs[fields[0]];ncv=cvs[fields[:2]]
        pc=(nc+64*mc/mh)/(total+64)
        pv=(ncv+64*mcv/mc)/(nc+64)
        pt=(row.get(y)+64*p/mcv)/(ncv+64)
        return .5*p+.5*mh*pc*pv*pt
    def predict(self,documents):
        results=[];probabilities=[]
        for identity,values in documents:
            state=self.codec.initial();ps=[]
            for value in values:
                p=self.probability(state,value)
                if not 0<p<=1:raise AssertionError('probability')
                ps.append(p);state=self.codec.advance(state,value)
            results.append({'doc':identity,'events':len(values),'bits':math.fsum(-math.log2(p) for p in ps)})
            probabilities.extend(ps)
        return results,probabilities
