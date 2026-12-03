from itertools import product
from collections import Counter
import math
M=1112065
LAYERS=[('U',1),('c1',16),('c2',16),('u',32),('RECENT',32)]
SHIFTS=((37,21),(23,14),(0,23))

def field_book(book,kind):
    if kind=='JAMO':return [(i//588,i//28%21,i%28) for i in range(11172)]
    return [tuple((code>>s)&((1<<w)-1) for s,w in SHIFTS) for code in book['native58']]

class Histogram:
    def __init__(self,counts,fields):
        self.marginals=[Counter() for _ in range(8)];self.nh=0
        for y,n in counts.items():
            if type(n)!=int or n<=0:raise ValueError('invalid count')
            if not 0xAC00<=y<=0xD7A3:continue
            values=fields[y-0xAC00];self.nh+=n
            for subset in range(8):self.marginals[subset][tuple(values[f] for f in range(3) if subset>>f&1)]+=n
    def cell(self,terms):
        value=sum(coefficient*self.marginals[subset].get(key,0) for coefficient,subset,key in terms)
        if value<0:raise ValueError('negative joint count')
        return value
    def entry_count(self):return sum(map(len,self.marginals))

class Stencil:
    def __init__(self,fields,source):
        if len(source)>4 or any(not 0xAC00<=y<=0xD7A3 for y in source):raise ValueError('invalid source')
        self.fields=fields;self.lookups=[];categories=[]
        for f,card in enumerate((19,21,28)):
            seen={}
            for distance,y in enumerate(reversed(source)):
                value=fields[y-0xAC00][f];seen[value]=seen.get(value,0)|(1<<(3*distance+f))
            self.lookups.append(seen)
            cats=[(mask,[(value,1)],1) for value,mask in seen.items()]
            cats.append((0,[(None,1)]+[(value,-1) for value in seen],card-len(seen)))
            categories.append(cats)
        self.cells={}
        for combo in product(*categories):
            mask=combo[0][0]|combo[1][0]|combo[2][0];card=math.prod(c[2] for c in combo)
            terms=[]
            for choice in product(*(c[1] for c in combo)):
                subset=sum(1<<f for f,(value,_) in enumerate(choice) if value is not None)
                key=tuple(value for value,_ in choice if value is not None)
                terms.append((math.prod(sign for _,sign in choice),subset,key))
            self.cells[mask]=(card,terms)
        assert sum(c for c,_ in self.cells.values())==11172 and len(self.cells)<=125
    def signature(self,y):
        if not 0xAC00<=y<=0xD7A3:return 0
        values=self.fields[y-0xAC00];return sum(self.lookups[f].get(values[f],0) for f in range(3))

class IndexedParent:
    def __init__(self,tables,ns,book,kind='NATIVE'):
        self.tables=tables;self.ns=ns;self.fields=field_book(book,kind);self.indexes={}
    def masses(self,state,source):
        stencil=Stencil(self.fields,source)
        mass={mask:card/M for mask,(card,_) in stencil.cells.items()};tail=(M-11172)/M
        for name,alpha in LAYERS:
            if name in ('u','RECENT') and not self.ns['state_active'](state):continue
            key=self.ns['state_key'](state,name);counts,n=self.tables[name].get(key,({},0))
            if not n:continue
            identity=(name,key)
            if identity not in self.indexes:self.indexes[identity]=Histogram(counts,self.fields)
            index=self.indexes[identity];denominator=n+alpha
            mass={mask:(index.cell(terms)+alpha*mass[mask])/denominator for mask,(_,terms) in stencil.cells.items()}
            tail=(n-index.nh+alpha*tail)/denominator
        mass[0]=mass.get(0,0)+tail
        assert abs(math.fsum(mass.values())-1)<1e-12
        return mass,stencil
