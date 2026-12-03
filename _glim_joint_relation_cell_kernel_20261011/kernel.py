"""Sparse joint normalizer for typed field equality; no embedding or training."""
from itertools import product
from fractions import Fraction
import math
M=1112065
HAN=11172
EOS=0x110000
FIELDS=((37,21),(23,14),(0,23))
CARDS=(19,21,28)

class Partition:
    def __init__(self,book,source):
        self.words=book['native58']
        if len(source)>4 or any(not 0xAC00<=y<=0xD7A3 for y in source):raise ValueError('unsupported source')
        self.source=tuple(reversed(source))
        self.lookups=[];categories=[]
        for f,(shift,width) in enumerate(FIELDS):
            byvalue={}
            for d,y in enumerate(self.source):
                value=(self.words[y-0xAC00]>>shift)&((1<<width)-1)
                byvalue[value]=byvalue.get(value,0)|(1<<(3*d+f))
            self.lookups.append(byvalue)
            categories.append([(mask,1) for mask in byvalue.values()]+[(0,CARDS[f]-len(byvalue))])
        self.cardinality={}
        for combo in product(*categories):
            mask=combo[0][0]|combo[1][0]|combo[2][0]
            cardinal=math.prod(c[1] for c in combo)
            self.cardinality[mask]=self.cardinality.get(mask,0)+cardinal
        assert len(self.cardinality)<=125 and sum(self.cardinality.values())==HAN
    def signature(self,y):
        if not 0xAC00<=y<=0xD7A3:return 0
        word=self.words[y-0xAC00];mask=0
        for f,(shift,width) in enumerate(FIELDS):mask|=self.lookups[f].get((word>>shift)&((1<<width)-1),0)
        return mask
    def compile_parent(self,view):
        masses={mask:view.background*card for mask,card in self.cardinality.items()}
        tail=(M-HAN)*view.background
        for y,p in view.extra.items():
            if 0xAC00<=y<=0xD7A3:masses[self.signature(y)]+=p
            else:tail+=p
        assert tail+sum(masses.values(),Fraction(0))==1
        return JointRead(self,view,masses,tail)

class JointRead:
    def __init__(self,partition,view,masses,tail):
        self.partition=partition;self.view=view;self.masses=masses;self.tail=tail
    def evaluate(self,theta):
        if len(theta)!=12 or not all(math.isfinite(v) for v in theta):raise ValueError('invalid coefficients')
        scores={mask:math.fsum(theta[k] for k in range(12) if mask>>k&1) for mask in self.masses}
        shift=max(0.,max(scores.values()))
        scaled={mask:float(self.masses[mask])*math.exp(score-shift) for mask,score in scores.items()}
        z=math.fsum([float(self.tail)*math.exp(-shift),*scaled.values()])
        logz=shift+math.log(z)
        expectation=[math.fsum(p/z for mask,p in scaled.items() if mask>>k&1) for k in range(12)]
        return {'logZ':logz,'expectation':expectation,'scores':scores,'tail_probability':float(self.tail)*math.exp(-logz)}
    def log_probability(self,y,result):
        if not isinstance(y,int) or not 0<=y<=EOS or 0xD800<=y<=0xDFFF:raise ValueError('illegal output scalar')
        r=float(self.view.background+self.view.extra.get(y,Fraction(0)))
        score=result['scores'][self.partition.signature(y)] if 0xAC00<=y<=0xD7A3 else 0.
        return math.log(r)+score-result['logZ']
    def loss_gradient(self,y,result):
        if not isinstance(y,int) or not 0<=y<=EOS or 0xD800<=y<=0xDFFF:raise ValueError('illegal output scalar')
        mask=self.partition.signature(y)
        return [e-int(mask>>k&1) for k,e in enumerate(result['expectation'])]
