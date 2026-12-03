"""Restricted raw alignment learner; exact joint conditioning, no embeddings."""
from fractions import Fraction

FIELDS=((37,58),(23,37),(0,23))
EOS=None
U=Fraction(1,1112065)

class Alphabet:
    def __init__(self,book,native=True):
        self.chars=tuple(chr(0xAC00+i) for i in range(11172))
        if native:
            self.values={ch:tuple((book['native58'][i]>>lo)&((1<<(hi-lo))-1) for lo,hi in FIELDS) for i,ch in enumerate(self.chars)}
        else:
            self.values={ch:(i//588,i//28%21,i%28) for i,ch in enumerate(self.chars)}

def learn(raw,alphabet,token=False):
    if len(raw)!=2 or len(raw[0])!=len(raw[1]):
        raise ValueError('unsupported raw alignment')
    bank={};pattern=[]
    for col in zip(*raw):
        if col[0]==col[1]:
            pattern.append(('literal',col[0]));continue
        if not all(ch in alphabet.values for ch in col):
            raise ValueError('unsupported non-Han variation')
        columns=[tuple(col)] if token else [tuple(alphabet.values[ch][f] for ch in col) for f in range(3)]
        terms=[]
        for f,signature in enumerate(columns):
            if signature[0]==signature[1]:terms.append(('constant',signature[0]))
            else:
                key=(f,signature)
                if key not in bank:bank[key]=len(bank)
                terms.append(('variable',bank[key]))
        pattern.append(('token' if token else 'fields',tuple(terms)))
    return tuple(pattern)

class Rule:
    def __init__(self,pattern,alphabet):self.pattern=pattern;self.alphabet=alphabet
    def compatible(self,term,ch,bindings):
        kind,data=term
        if kind=='literal':return ch==data
        if ch not in self.alphabet.values:return False
        vals=(ch,) if kind=='token' else self.alphabet.values[ch]
        return all(value==spec[1] if spec[0]=='constant' else spec[1] not in bindings or value==bindings[spec[1]] for spec,value in zip(data,vals))
    def observe(self,term,ch,bindings):
        if term[0]=='literal':return
        vals=(ch,) if term[0]=='token' else self.alphabet.values[ch]
        for spec,value in zip(term[1],vals):
            if spec[0]=='variable':bindings[spec[1]]=value
    def distribution(self,prefix,parent):
        if len(prefix)>len(self.pattern):return {}
        bindings={}
        for term,ch in zip(self.pattern,prefix):
            if not self.compatible(term,ch,bindings):return {}
            self.observe(term,ch,bindings)
        if len(prefix)==len(self.pattern):return {EOS:Fraction(1)}
        term=self.pattern[len(prefix)]
        if term[0]=='literal':return {term[1]:Fraction(1)}
        mass={ch:value for ch,value in parent.items() if value and self.compatible(term,ch,bindings)}
        z=sum(mass.values(),Fraction(0))
        if not z:
            mass={ch:Fraction(1) for ch in self.alphabet.chars if self.compatible(term,ch,bindings)}
            z=sum(mass.values(),Fraction(0))
        assert z>0
        return {ch:value/z for ch,value in mass.items()}

def prequential(rule,text,parent):
    weights=[Fraction(1,2),Fraction(1,2)];prefix='';trace=[]
    for y in list(text)+[EOS]:
        g=rule.distribution(prefix,parent).get(y,Fraction(0))
        q=weights[0]*g+weights[1]*U
        assert q>0
        weights=[weights[0]*g/q,weights[1]*U/q]
        trace.append({'prefix':prefix,'observed':y,'probability':str(q),'rule_probability':str(g),'weights_after':[str(x) for x in weights]})
        if y is not EOS:prefix+=y
    return trace
