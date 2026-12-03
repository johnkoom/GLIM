"""Exact count evidence for causal finite-program mixture, full Unicode word support."""
import hashlib, importlib.util, json, math
from functools import lru_cache
from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=H.parent;EOS=0x110000
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
sp=importlib.util.spec_from_file_location('b140_encoder',ROOT/'glim_encoder.py')
enc=importlib.util.module_from_spec(sp);sp.loader.exec_module(enc)
@lru_cache(None)
def key(w):
    parts=[]
    for c in w:
        native=0xac00<=ord(c)<=0xd7a3
        value=int(enc.encode_syllable(c),2) if native else ord(c)
        parts.append(bytes([int(native)])+value.to_bytes(8,'little'))
    return b''.join(parts).hex()
def save(name,v):
    p=H/name;assert not p.exists(),p
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def verify():
    for e in load(H/'LOCK.json')['files']:assert sha(e['path'])==e['sha256'],e['path']
def lse(a):
    m=max(a);return m+math.log(sum(math.exp(x-m) for x in a))
def normalized(a):
    z=lse(a);return [math.exp(x-z) for x in a]
class Predictor:
    def __init__(self,m):
        self.m=m;self.S=m['literal_words'];self.eta=.25
        self.GS=[math.exp(self.logG(w)) for w in self.S]
        self.K=.75+.25*sum(self.GS)
        self.context={x['key']:x['class'] for x in m['contexts']}
        self.family=[(b,r) for b in m['grid'] for r in range(3)]
        self.prior=[.5/len(self.family)]*len(self.family)+[.5]
        self.p={}
        for ctx in range(3):
            values=[]
            for b,r in self.family:
                p=(.75*b+.25*self.GS[0])/self.K
                delta=0 if r==0 or ctx==2 else m['theta'][2*(r-1)+ctx]
                values.append(1/(1+math.exp(-math.log(p/(1-p))-delta)))
            self.p[ctx]=values
    def cp(self,c):
        assert not c.isspace() and not 0xd800<=ord(c)<=0xdfff
        return (self.m['chars'].get(key(c),0)+1/self.m['U'])/(self.m['char_total']+1)
    def logG(self,w):
        return math.log(self.m['stop'])+sum(math.log1p(-self.m['stop'])+math.log(self.cp(c)) for c in w)
    def logB(self,d):
        assert d==EOS or chr(d).isspace()
        return math.log((self.m['boundary_counts'].get(str(d),0)+1)/(self.m['chunks']+self.m['boundary_size']))
    def logword(self,p,w,d):
        z=math.log(self.K)+math.log(p if w==self.S[0] else 1-p) if w in self.S else math.log(self.eta)+self.logG(w)
        return z+self.logB(d)
    def logprefix(self,p,u):
        match=[i for i,w in enumerate(self.S) if w.startswith(u)]
        if not match:return math.log(self.eta)+self.logG(u)-math.log(self.m['stop'])
        g=math.exp(self.logG(u))/self.m['stop']
        mass=self.eta*(g-sum(self.GS[i] for i in match))+self.K*sum(p if i==0 else 1-p for i in match)
        assert mass>0;return math.log(mass)
    def totals(self,n):return sum(n[::2]),sum(n[1::2])
    def kt(self,n):
        a,b=self.totals(n);return (a+.5)/(a+b+1)
    def evidence(self,n):
        logs=[]
        for i in range(len(self.family)):
            logs.append(math.log(self.prior[i])+sum(n[2*c]*math.log(self.p[c][i])+n[2*c+1]*math.log1p(-self.p[c][i]) for c in range(3)))
        a,b=self.totals(n)
        logs.append(math.log(.5)+math.lgamma(a+.5)+math.lgamma(b+.5)-math.lgamma(a+b+1)-2*math.lgamma(.5))
        return normalized(logs)
    def project(self,w):
        F=sum(w[:-1]);rows=[sum(w[3*j:3*j+3]) for j in range(len(self.m['grid']))]
        cols=[sum(w[3*j+r] for j in range(len(rows))) for r in range(3)]
        if F<=1e-300:return list(w)
        return [rows[j]*cols[r]/F for j in range(len(rows)) for r in range(3)]+[w[-1]]
    def ticket(self,n,ctx,factor,global_counts):
        ps=self.p[ctx]+[self.kt(n)];joint=self.evidence(n)
        t=[sum(w*p for w,p in zip(joint,ps)),sum(w*p for w,p in zip(factor,ps)),ps[max(range(len(joint)),key=lambda i:joint[i])],
           sum(w*p for w,p in zip(self.prior,ps)),ps[-1],(n[2*ctx]+.5)/(n[2*ctx]+n[2*ctx+1]+1),
           (global_counts[0]+.5)/(sum(global_counts)+1)]
        return t,ps,joint
    def observe_factor(self,factor,ps,y):
        w=[a*(p if y==0 else 1-p) for a,p in zip(factor,ps)]
        z=sum(w);return self.project([a/z for a in w])
NAMES=['JOINT','FACTOR_UPDATE','MAP_READ','PRIOR_READ','SOURCE_KT','SOURCE_CONTEXT_KT','GLOBAL_KT']
