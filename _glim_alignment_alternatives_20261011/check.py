from pathlib import Path
import sys,json,hashlib,time
from fractions import Fraction
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'_glim_raw_field_constraints_20261011'))
from core import Alphabet,Rule,learn
start=json.loads((H/'START.json').read_text())
for name,digest in start['files'].items():assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest
t=time.perf_counter()
book=json.loads((H.parent/'_glim_conditional_fields_b114_20261006'/'CODEC.json').read_text(encoding='utf-8-sig'))
native=Alphabet(book);jamo=Alphabet(book,False)
a,b='가 나.','기 니니.'
def costs(alpha,token=False):
    gap=1 if token else 3
    def sub(x,y):
        if x==y:return 0
        if token:return 1
        if x in alpha.values and y in alpha.values:return sum(u!=v for u,v in zip(alpha.values[x],alpha.values[y]))
        return 3
    return gap,sub
def dag(alpha,token=False):
    gap,sub=costs(alpha,token);n=len(a);m=len(b)
    d=[[0]*(m+1) for _ in range(n+1)]
    for i in range(n+1):d[i][0]=i*gap
    for j in range(m+1):d[0][j]=j*gap
    for i in range(1,n+1):
        for j in range(1,m+1):d[i][j]=min(d[i-1][j]+gap,d[i][j-1]+gap,d[i-1][j-1]+sub(a[i-1],b[j-1]))
    def back(i,j):
        if not i and not j:return [()]
        out=[]
        if i and j and d[i][j]==d[i-1][j-1]+sub(a[i-1],b[j-1]):out += [path+((i-1,j-1),) for path in back(i-1,j-1)]
        if i and d[i][j]==d[i-1][j]+gap:out += [path+((i-1,None),) for path in back(i-1,j)]
        if j and d[i][j]==d[i][j-1]+gap:out += [path+((None,j-1),) for path in back(i,j-1)]
        if len(out)>64:raise RuntimeError('INCONCLUSIVE_SEARCH_CAP')
        return out
    return d[n][m],back(n,m)
def exhaustive():
    count=0;best=None;paths=[]
    def walk(i,j,cost,path):
        nonlocal count,best,paths
        if i==len(a) and j==len(b):
            count+=1;assert count<=10000
            if best is None or cost<best:best=cost;paths=[path]
            elif cost==best:paths.append(path)
            return
        if i<len(a) and j<len(b):
            x=ord(a[i])-0xAC00;y=ord(b[j])-0xAC00
            if a[i]==b[j]:s=0
            elif 0<=x<11172 and 0<=y<11172:s=(x//588!=y//588)+(x//28%21!=y//28%21)+(x%28!=y%28)
            else:s=3
            walk(i+1,j+1,cost+s,path+((i,j),))
        if i<len(a):walk(i+1,j,cost+3,path+((i,None),))
        if j<len(b):walk(i,j+1,cost+3,path+((None,j),))
    walk(0,0,0,())
    return best,paths,count
score,paths=dag(native);js,jp=dag(jamo);es,ep,ec=exhaustive();ts,tp=dag(native,True)
assert score==js==es and set(paths)==set(jp)==set(ep)
assert len(paths)==2
def build(path,alpha):
    pairs=[(i,j) for i,j in path if i is not None and j is not None]
    assert len(pairs)==len(a) and all(i is None or j is not None for i,j in path)
    short=learn([''.join(a[i] for i,j in pairs),''.join(b[j] for i,j in pairs)],alpha)
    long=[];k=0
    for i,j in path:
        if i is None:long.append(('literal',b[j]))
        else:long.append(short[k]);k+=1
    return Rule(short,alpha),Rule(tuple(long),alpha)
models=[build(path,native) for path in paths];jmodels=[build(path,jamo) for path in paths]
with (H/'MODEL_FREEZE.json').open('x',encoding='utf-8') as f:json.dump({'raw':[a,b],'paths':paths,'patterns':[[r.pattern for r in model] for model in models]},f,ensure_ascii=False,indent=2)
parent={ch:Fraction(1,11172) for ch in native.chars}
def likelihood(rule,text):
    p=Fraction(1);prefix=''
    for ch in list(text)+[None]:
        p*=rule.distribution(prefix,parent).get(ch,Fraction(0))
        if not p:return p
        if ch is not None:prefix+=ch
    return p
def model_likelihood(model,text):return sum((likelihood(rule,text) for rule in model),Fraction(0))/2
train=[[str(model_likelihood(model,doc)) for doc in [a,b]] for model in models]
assert train==[['1/42','1/42']]*2
probes=['구 누.','구 누니.','구 니누.']
preds=[[model_likelihood(model,doc) for doc in probes] for model in models]
assert {tuple(row) for row in preds}=={(Fraction(1,42),Fraction(1,42),Fraction(0)),(Fraction(1,42),Fraction(0),Fraction(1,42))}
assert preds==[[model_likelihood(model,doc) for doc in probes] for model in jmodels]
mix=[sum(row[k] for row in preds)/len(models) for k in range(3)]
assert mix==[Fraction(1,42),Fraction(1,84),Fraction(1,84)]
nexts=[]
for model in models:
    dist={}
    for rule in model:
        for ch,p in rule.distribution('구 ',parent).items():dist[ch]=dist.get(ch,Fraction(0))+p/2
    assert sum(dist.values(),Fraction(0))==1
    nexts.append(dist)
average={ch:sum(dist.get(ch,Fraction(0)) for dist in nexts)/2 for ch in set().union(*nexts)}
assert average=={'누':Fraction(3,4),'니':Fraction(1,4)}
result={'verdict':'PASS_ALIGNMENT_ALTERNATIVES_WITH_UNIDENTIFIED_LONG_FORM','minimum_field_cost':score,'optimal_alignments':len(paths),'minimum_token_cost':ts,'optimal_token_alignments':len(tp),'all_paths_independently_enumerated':ec,'training_document_probabilities':train,'probe_documents':probes,'per_alignment_probe_probabilities':[[str(v) for v in row] for row in preds],'equal_prior_probe_probabilities':[str(v) for v in mix],'prefix_next_equal_prior_distribution':{k:str(v) for k,v in average.items()},'native_jamo_equal':True,'future_correct_form_observed':False,'natural_quality_measured':False,'seconds_child':time.perf_counter()-t}
with (H/'RESULT.json').open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
print(json.dumps(result,ensure_ascii=False))
