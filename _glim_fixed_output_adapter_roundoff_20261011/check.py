from pathlib import Path
import ast,hashlib,json,sys,types,math
from collections import Counter
from fixed import FixedRead
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'_glim_document_excluded_parent_20261011'))
from excluded import *
start=json.loads((H/'START.json').read_text(encoding='utf-8-sig'))
for p,d in start['files'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==d
old=H.parent/'_glim_conditional_fields_b114_20261006'
book=json.loads((old/'CODEC.json').read_text());saved=json.loads((old/'MODEL.json').read_text())
ns=definitions(H.parent/'_glim_bounded_partition_b111_20261006'/'core.py',book)
fields=book['legal_fields'];models=[dict(hist) for _,hist in saved['TRUE'][:2]]+[{}]
tree=ast.parse((old/'core.py').read_text(encoding='utf-8'))
names={'han','compile_hist','prepare_parent','prior','structured','active','context','predict'}
body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names];assert len(body)==len(names)
ref={'FIELDS':fields,'CODE':book['native58'],'MASK':(1<<23)-1,'TAU':64.,'GATE':.5,'Counter':Counter,
     'MODELS':['R','STATIC','TOKEN','TRUE','JAMO','SHUFFLE','DIRECT'],
     'parent':types.SimpleNamespace(**ns)}
exec(compile(ast.Module(body=body,type_ignores=[]),str(old/'core.py'),'exec'),ref)
docs=[(i,[*(ord(c) for c in s),EOS]) for i,s in enumerate(['가 나 가 나.','기 니 기 니니.','구 누 구 누니.'])]
tables=count_documents(docs,ns);projected=ref['prepare_parent'](tables);reader=FixedRead(book)
cases=[];maximum=0.;queries=0
for hist in models:
    state=(START,START,(),())
    for ch in '가 나 가':state=ns['advance'](state,ord(ch))
    prob,bg,extra,mh=reader.compile(tables,ns,state,hist);compiled=ref['compile_hist'](hist)
    qs=[]
    for y in range(0xAC00,0xD7A4):
        base=ref['prior'](projected,state,y)
        expected=.5*base[0]+.5*ref['structured'](compiled,y,base)
        actual=prob(y);maximum=max(maximum,abs(actual-expected));assert abs(actual-expected)<1e-14
        qs.append(actual);queries+=1
    hm=math.fsum(qs);tail=(M-11172)*bg+math.fsum(v for y,v in extra.items() if not 0xAC00<=y<0xD7A4)
    assert abs(hm-mh)<1e-13 and abs(hm+tail-1)<1e-13
    for y in [EOS,32,65,0x1F600]:assert abs(prob(y)-ns['scalar'](tables,state,y))<1e-15;queries+=1
    # Public lookup must select the same frozen last-T histogram.
    key=book['native58'][state[1]-0xAC00]&((1<<23)-1)
    for y in [0xAC00,0xD7A3,32,EOS]:assert reader.probability({key:hist},tables,ns,state,y)==prob(y)
    cases.append({'count':sum(hist.values()),'han_mass':hm,'mass_error':abs(hm+tail-1)})
inactive=(START,START,(),())
inactive_differences=[]
for y in [0xAC00,EOS,65]:
    a=reader.probability({},tables,ns,inactive,y);b=ns['scalar'](tables,inactive,y)
    inactive_differences.append({'y':y,'adapter':a,'reference':b,'difference':abs(a-b)})
with (H/'DIAGNOSTICS.json').open('x') as f:json.dump({'cases':cases,'queries':queries,'maximum_difference':maximum,'inactive':inactive_differences},f,indent=2)
assert all(row['difference']<1e-15 for row in inactive_differences)
result={'verdict':'PASS_FIXED_OUTPUT_ADAPTER_COMPONENT','cases':cases,'probability_queries':queries,
        'maximum_difference':maximum,'inactive_differences':inactive_differences,'natural_raw_read':False,'natural_parent_read':False,
        'frozen_natural_TRUE_histograms_read':2,'parameter_fits':0,'natural_quality_measured':False}
with (H/'RESULT.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps(result))
