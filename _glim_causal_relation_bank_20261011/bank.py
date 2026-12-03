from pathlib import Path
import ast,json
from collections import Counter
from fractions import Fraction
from core import Rule,learn,U

M=1112065

def load_alignment(source,alpha):
    tree=ast.parse(Path(source).read_text(encoding='utf-8'))
    body=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in ('costs','dag','build')]
    assert len(body)==3
    ns={'Rule':Rule,'learn':learn,'a':'','b':''}
    exec(compile(ast.Module(body=body,type_ignores=[]),str(source),'exec'),ns)
    return ns

def untie(pattern):
    out=[];n=0
    for kind,data in pattern:
        if kind=='literal':out.append((kind,data));continue
        terms=[]
        for spec in data:
            if spec[0]=='variable':terms.append(('variable',n));n+=1
            else:terms.append(spec)
        out.append((kind,tuple(terms)))
    return tuple(out)

class Bank:
    def __init__(self,alpha,alignment_source,no_binding=False):
        self.alpha=alpha;self.ns=load_alignment(alignment_source,alpha)
        self.no_binding=no_binding;self.counts=Counter();self.total=0
        self.prefix='';self.history=[];self.rules=[];self.keys=set()
        self.weights=[Fraction(1)];self.pair_calls=0;self.unsupported=0;self.births=[]
    def predict(self):
        # Nothing in this API accepts the next observed symbol.
        counts=dict(self.counts);total=self.total;weights=tuple(self.weights)
        parent={ch:M*counts.get(ch,0)+1 for ch in self.alpha.chars}
        gs=[rule.distribution(self.prefix,parent) for rule in self.rules]
        assert sum(weights,Fraction(0))==1
        for g in gs:assert not g or sum(g.values(),Fraction(0))==1
        return counts,total,weights,gs
    @staticmethod
    def probabilities(y,prediction):
        counts,total,weights,gs=prediction
        r=Fraction(M*counts.get(y,0)+1,M*(total+1))
        ps=[r]+[(r+g.get(y,Fraction(0)))/2 if g else r for g in gs]
        q=sum((w*p for w,p in zip(weights,ps)),Fraction(0))
        assert q>0
        return q,r,ps
    def observe(self,y,prediction):
        if y is not None and (len(y)!=1 or 0xD800<=ord(y)<=0xDFFF):raise ValueError('illegal raw scalar')
        assert prediction[0]==dict(self.counts) and prediction[1]==self.total and prediction[2]==tuple(self.weights)
        q,r,ps=self.probabilities(y,prediction)
        self.weights=[w*p/q for w,p in zip(self.weights,ps)]
        self.counts[y]+=1;self.total+=1
        if y is not None:self.prefix+=y
        else:
            self.finish(self.prefix);self.prefix=''
        return q,r,ps
    def finish(self,doc):
        if len(self.history)>=4:raise RuntimeError('RESERVOIR_CAP')
        new=[]
        for past in self.history:
            self.pair_calls+=1
            if self.pair_calls>6:raise RuntimeError('PAIR_CAP')
            a,b=sorted((past,doc),key=len)
            self.ns.update(a=a,b=b)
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
        before=tuple(self.weights)
        if new:
            mass=self.weights[0]/2;self.weights[0]-=mass
            self.weights.extend([mass/len(new)]*len(new));self.rules.extend(new)
            assert self.weights[1:len(before)]==list(before[1:])
            assert all(w==mass/len(new) for w in self.weights[len(before):])
        self.history.append(doc)
        self.births.append({'completed_documents':len(self.history),'pair_calls':self.pair_calls,'new_rules':len(new),'bank_size':len(self.rules),'prior_before':[str(v) for v in before],'prior_after':[str(v) for v in self.weights],'retroactive_credit':False})
    def snapshot(self):
        return {'history':self.history.copy(),'counts':sorted((repr(k),v) for k,v in self.counts.items()),'weights':[str(w) for w in self.weights],'patterns':[rule.pattern for rule in self.rules],'pair_calls':self.pair_calls,'unsupported':self.unsupported}
