from pathlib import Path
import sys
from fractions import Fraction
from collections import Counter
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'_glim_local_case_selection_20261012'))
sys.path.insert(0,str(ROOT/'_glim_causal_relation_bank_20261011'))
from selection import CaseIndex
from boundary import local_distribution
from bank import Bank,load_alignment,untie,M
from core import Rule,learn

class LocalBank:
    def __init__(self,alphabet,no_binding=False,token=False):
        self.alpha=alphabet;self.no_binding=no_binding
        self.ns=load_alignment(ROOT/'_glim_alignment_alternatives_20261011'/'check.py',alphabet)
        if token:self.ns['learn']=lambda raw,alpha:learn(raw,alpha,token=True)
        self.index=CaseIndex();self.counts=Counter();self.total=0
        self.rules=[];self.keys=set();self.weights=[Fraction(1)]
        self.document=0;self.version=0;self.births=[];self.unsupported=0

    def predict(self):
        prefix=(self.index.current[-1] if self.index.current else '')+self.index.pending
        parent={ch:M*self.counts.get(ch,0)+1 for ch in self.alpha.chars}
        gs=[local_distribution(rule,prefix,parent) for rule in self.rules]
        return (self.version,dict(self.counts),self.total,tuple(self.weights),gs,prefix)

    @staticmethod
    def probabilities(y,prediction):
        _,counts,total,weights,gs,_=prediction
        return Bank.probabilities(y,(counts,total,weights,gs))

    def observe(self,y,prediction):
        if prediction[0]!=self.version:raise ValueError('stale prediction')
        if y is not None and (len(y)!=1 or 0xD800<=ord(y)<=0xDFFF):raise ValueError('illegal scalar')
        q,r,ps=self.probabilities(y,prediction)
        self.weights=[w*p/q for w,p in zip(self.weights,ps)]
        self.counts[y]+=1;self.total+=1
        pairs=self.index.observe(y,self.document)
        before=tuple(self.weights);new=[]
        for past,case in pairs:
            a,b=sorted((past,case),key=len);self.ns.update(a=a,b=b)
            _,paths=self.ns['dag'](self.alpha)
            for path in paths:
                try:pair=self.ns['build'](path,self.alpha)
                except (AssertionError,ValueError):self.unsupported+=1;continue
                for rule in pair:
                    pattern=untie(rule.pattern) if self.no_binding else rule.pattern
                    key=repr(pattern)
                    if key not in self.keys:
                        self.keys.add(key);new.append(Rule(pattern,self.alpha))
        if len(self.rules)+len(new)>16:raise RuntimeError('BANK_CAP')
        if new:
            mass=self.weights[0]/2;self.weights[0]-=mass
            self.weights.extend([mass/len(new)]*len(new));self.rules.extend(new)
            self.births.append({'at_version':self.version,'new_rules':len(new),
              'before':[str(x) for x in before],'after':[str(x) for x in self.weights],
              'retroactive_credit':False})
        assert sum(self.weights,Fraction(0))==1
        if y is None:self.document+=1
        self.version+=1
        return q,r,ps

    def snapshot(self):
        return {'index':self.index.snapshot(),'counts':sorted((repr(k),v) for k,v in self.counts.items()),
          'total':self.total,'weights':[str(x) for x in self.weights],
          'patterns':[r.pattern for r in self.rules],'document':self.document,
          'version':self.version,'births':self.births.copy(),'unsupported':self.unsupported}
