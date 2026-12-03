import ast
from pathlib import Path
from fractions import Fraction
from functools import lru_cache
from bank import Bank
M=1112065
EOS=0x110000
START=0x110001
LAYERS=[('U',1),('c1',16),('c2',16),('u',32),('RECENT',32)]

class EncoderLookup:
    def __init__(self,book):self.words=book['native58']
    def encode_syllable(self,ch):return format(self.words[ord(ch)-0xAC00],'058b')

def load_parent_functions(source,book):
    tree=ast.parse(Path(source).read_text(encoding='utf-8'))
    names={'immutable','word','state_active','state_key','advance','parent_unjson','scalar'}
    body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert len(body)==len(names)
    ns={'enc':EncoderLookup(book),'lru_cache':lru_cache,'EOS':EOS,'START':START,'UNIFORM':1/M,'LAYERS':LAYERS}
    exec(compile(ast.Module(body=body,type_ignores=[]),str(source),'exec'),ns)
    return ns

class View:
    def __init__(self,background,extra):self.background=background;self.extra=extra
    def prob(self,ch):return self.background+self.extra.get(EOS if ch is None else ord(ch),Fraction(0))
    def total_mass(self):return M*self.background+sum(self.extra.values(),Fraction(0))
    def han(self):return {chr(y):self.background+self.extra.get(y,Fraction(0)) for y in range(0xAC00,0xD7A4)}

class FrozenR:
    def __init__(self,payload,book,source):
        self.ns=load_parent_functions(source,book)
        self.tables=self.ns['parent_unjson'](payload)
        for groups in self.tables.values():
            for counts,n in groups.values():assert n==sum(counts.values()) and all(v>0 for v in counts.values())
    def initial(self):return (START,START,(),())
    def advance(self,state,y):return self.ns['advance'](state,EOS if y is None else ord(y))
    def view(self,state):
        background=Fraction(1,M);extra={};active=self.ns['state_active'](state)
        for name,alpha in LAYERS:
            if name in ('u','RECENT') and not active:continue
            counts,n=self.tables[name].get(self.ns['state_key'](state,name),({},0))
            factor=Fraction(alpha,n+alpha)
            background*=factor;extra={y:v*factor for y,v in extra.items()}
            for y,value in counts.items():extra[y]=extra.get(y,Fraction(0))+Fraction(value,n+alpha)
        out=View(background,extra);assert out.total_mass()==1
        return out
    def original_scalar(self,state,y):return self.ns['scalar'](self.tables,state,EOS if y is None else ord(y))

class FrozenParentBank(Bank):
    def __init__(self,alpha,alignment_source,parent):
        super().__init__(alpha,alignment_source)
        self.parent=parent;self.state=parent.initial()
    def predict(self):
        view=self.parent.view(self.state);han=view.han()
        gs=[rule.distribution(self.prefix,han) for rule in self.rules]
        weights=tuple(self.weights)
        assert sum(weights,Fraction(0))==1
        for g in gs:assert not g or sum(g.values(),Fraction(0))==1
        return view,weights,gs,self.state,self.prefix
    @staticmethod
    def probabilities(y,prediction):
        view,weights,gs,_,_=prediction;r=view.prob(y)
        ps=[r]+[(r+g.get(y,Fraction(0)))/2 if g else r for g in gs]
        q=sum((w*p for w,p in zip(weights,ps)),Fraction(0));assert q>0
        return q,r,ps
    def observe(self,y,prediction):
        if y is not None and (len(y)!=1 or 0xD800<=ord(y)<=0xDFFF):raise ValueError('illegal scalar')
        assert prediction[1]==tuple(self.weights) and prediction[3:]==(self.state,self.prefix)
        q,r,ps=self.probabilities(y,prediction)
        self.weights=[w*p/q for w,p in zip(self.weights,ps)]
        self.state=self.parent.advance(self.state,y)
        if y is not None:self.prefix+=y
        else:
            self.finish(self.prefix);self.prefix='';self.state=self.parent.initial()
        return q,r,ps
    def snapshot(self):
        out=super().snapshot();out['lexical_state']=self.state;out['parent_counts_frozen']=True
        return out
