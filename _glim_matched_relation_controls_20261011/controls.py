from pathlib import Path
import sys,random,math
from collections import Counter
from fractions import Fraction
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'_glim_relation_stream_driver_20261011'))
from driver import *
from kernel import JointRead
KINDS=('NATIVE','JAMO','SHUFFLE','LAST','HAN')

class JamoPartition:
    def __init__(self,source):
        fields=lambda y:((y-0xAC00)//588,(y-0xAC00)//28%21,(y-0xAC00)%28)
        self.sources=[fields(y) for y in reversed(source)]
        self.masks=[]
        for y in range(0xAC00,0xD7A4):
            target=fields(y)
            self.masks.append(sum(1<<(3*d+f) for d,s in enumerate(self.sources) for f in range(3) if s[f]==target[f]))
        self.cardinality=dict(Counter(self.masks))
    def signature(self,y):return self.masks[y-0xAC00] if 0xAC00<=y<=0xD7A3 else 0
    def compile_parent(self,view):
        masses={k:view.background*n for k,n in self.cardinality.items()};tail=(M-11172)*view.background
        for y,mass in view.extra.items():
            if 0xAC00<=y<=0xD7A3:masses[self.signature(y)]+=mass
            else:tail+=mass
        assert sum(masses.values(),tail)==1
        return JointRead(self,view,masses,tail)

class HanPartition(JamoPartition):
    def __init__(self,source):
        self.value=int(bool(source));self.cardinality={self.value:11172}
    def signature(self,y):return self.value if 0xAC00<=y<=0xD7A3 else 0

def partition(kind,book,shuffled,source):
    if kind=='NATIVE':return Partition(book,source)
    if kind=='LAST':return Partition(book,source[-1:])
    if kind=='JAMO':return JamoPartition(source)
    if kind=='HAN':return HanPartition(source)
    if kind=='SHUFFLE':return Partition(shuffled,source)
    raise ValueError('unknown control')

def bundle_fit(documents,book,ns,record,checkpoint):
    permutation=list(range(11172));random.Random(20261011).shuffle(permutation)
    shuffled={'native58':[book['native58'][i] for i in permutation]}
    full=count_documents(documents,ns);rows=[]
    for doc,ys in documents:
        parent=subtract(full,count_documents([(doc,ys)],ns))
        for _,pos,state,source,y in stream([(doc,ys)],ns):rows.append((parent,state,source,y))
    fitted={}
    for kind in KINDS:
        groups=[]
        for parent,state,source,y in rows:
            view=View(parent,ns,state);p=partition(kind,book,shuffled,source);read=p.compile_parent(view)
            mass={k:float(v) for k,v in read.masses.items() if v};mass[0]=mass.get(0,0)+float(read.tail)
            groups.append({'mass':mass,'observations':{y:1},'observed_mask':{y:p.signature(y)},'r_probability':{y:view.prob(y)}})
        solution=CertifiedObjective(groups).solve(lambda state:record(kind,state))
        checkpoint(kind,solution);fitted[kind]=solution
    base={'theta':fitted['NATIVE']['theta'],'solution':fitted['NATIVE'],'parent':full,'fixed':fit_fixed(documents,book,ns)}
    return {'base':dump(base),'fits':fitted,'permutation':permutation,'seed':20261011,'fit_events':len(rows)},rows

def bundle_score(documents,book,ns,bundle):
    model=restore(bundle['base']);shuffled={'native58':[book['native58'][i] for i in bundle['permutation']]}
    fixed=FixedRead(book);rows=[]
    for doc,pos,state,source,y in stream(documents,ns):
        view=View(model['parent'],ns,state)
        bits={'R':-math.log2(view.prob(y)),'FIXED':-math.log2(fixed.probability(model['fixed'],model['parent'],ns,state,y))}
        for kind in KINDS:
            read=partition(kind,book,shuffled,source).compile_parent(view)
            bits[kind]=-read.log_probability(y,read.evaluate(bundle['fits'][kind]['theta']))/math.log(2)
        rows.append({'doc':doc,'position':pos,'y':y,'bits':bits})
    totals={kind:math.fsum(row['bits'][kind] for row in rows) for kind in ('R','FIXED',*KINDS)}
    return {'events':len(rows),'rows':rows,'bits':totals,'bpc':{k:v/len(rows) for k,v in totals.items()}}
