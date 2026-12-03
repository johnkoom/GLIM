from pathlib import Path
import sys,math,json
from fractions import Fraction
from collections import Counter,defaultdict
ROOT=Path(__file__).resolve().parent.parent
for directory in ['_glim_document_excluded_parent_20261011','_glim_fixed_output_adapter_roundoff_20261011','_glim_joint_relation_cell_kernel_20261011','_glim_joint_relation_certified_solver_20261011','_glim_joint_relation_learning_core_20261011']:
    sys.path.insert(0,str(ROOT/directory))
from excluded import definitions,count_documents,subtract,validate,LAYERS,START,EOS,M
from fixed import FixedRead
from kernel import Partition
from solver import CertifiedObjective

class View:
    def __init__(self,tables,ns,state):
        self.background=Fraction(1,M);self.extra={}
        for name,alpha in LAYERS:
            if name in ('u','RECENT') and not ns['state_active'](state):continue
            counts,n=tables[name].get(ns['state_key'](state,name),({},0))
            factor=Fraction(alpha,n+alpha);self.background*=factor
            self.extra={y:v*factor for y,v in self.extra.items()}
            for y,c in counts.items():self.extra[y]=self.extra.get(y,Fraction(0))+Fraction(c,n+alpha)
        assert self.background*M+sum(self.extra.values(),Fraction(0))==1
    def prob(self,y):return float(self.background+self.extra.get(y,Fraction(0)))

def stream(documents,ns):
    seen=set()
    for doc,ys in documents:
        if doc in seen:raise ValueError('duplicate document')
        seen.add(doc);validate(ys);state=(START,START,(),())
        for pos,y in enumerate(ys):
            prefix=state[2]
            source=[ord(c) for c in prefix[-4:]] if all('가'<=c<='힣' for c in prefix) else []
            yield doc,pos,state,source,y
            state=ns['advance'](state,y)

def group(book,tables,ns,state,source,y):
    view=View(tables,ns,state);read=Partition(book,source).compile_parent(view)
    masses={mask:float(mass) for mask,mass in read.masses.items() if mass}
    masses[0]=masses.get(0,0.)+float(read.tail)
    return {'mass':masses,'observations':{y:1},'observed_mask':{y:read.partition.signature(y)},'r_probability':{y:view.prob(y)}},read

def fit_fixed(documents,book,ns):
    tables=defaultdict(Counter);mask=(1<<23)-1
    for _,_,state,_,y in stream(documents,ns):
        if state[2] and 0xAC00<=state[1]<=0xD7A3 and 0xAC00<=y<=0xD7A3:
            key=book['native58'][state[1]-0xAC00]&mask;tables[key][y]+=1
    return {key:dict(hist) for key,hist in tables.items()}

def fit(documents,book,ns,callback):
    full=count_documents(documents,ns);groups=[];trace=[]
    for doc,ys in documents:
        parent=subtract(full,count_documents([(doc,ys)],ns))
        for _,pos,state,source,y in stream([(doc,ys)],ns):
            g,_=group(book,parent,ns,state,source,y);groups.append(g)
            trace.append((doc,pos,state,source,y,parent))
    solution=CertifiedObjective(groups).solve(callback)
    return {'theta':solution['theta'],'parent':full,'fixed':fit_fixed(documents,book,ns),'solution':solution},trace

def dump(model):
    return {'theta':model['theta'],'solution':model['solution'],
            'parent':{name:[[key,[[y,n] for y,n in sorted(c.items())],total] for key,(c,total) in groups.items()] for name,groups in model['parent'].items()},
            'fixed':[[key,[[y,n] for y,n in hist.items()]] for key,hist in model['fixed'].items()]}

def restore(payload):
    immutable=lambda x:tuple(immutable(v) for v in x) if isinstance(x,list) else x
    return {'theta':payload['theta'],'solution':payload['solution'],
            'parent':{name:{immutable(key):(dict(count),total) for key,count,total in groups} for name,groups in payload['parent'].items()},
            'fixed':{key:dict(hist) for key,hist in payload['fixed']}}

def score(documents,book,ns,model):
    fixed=FixedRead(book);rows=[]
    for doc,pos,state,source,y in stream(documents,ns):
        _,read=group(book,model['parent'],ns,state,source,y)
        result=read.evaluate(model['theta'])
        rows.append({'doc':doc,'position':pos,'y':y,'bits_R':-math.log2(read.view.prob(y)),
                     'bits_TRUE':-read.log_probability(y,result)/math.log(2),
                     'bits_FIXED':-math.log2(fixed.probability(model['fixed'],model['parent'],ns,state,y))})
    totals={name:math.fsum(row['bits_'+name] for row in rows) for name in ['R','TRUE','FIXED']}
    return {'events':len(rows),'bits':totals,'bpc':{name:value/len(rows) for name,value in totals.items()},'rows':rows}
