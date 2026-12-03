from pathlib import Path
import sys,json,hashlib,time,random,math
H=Path(__file__).resolve().parent;ROOT=H.parent
sys.path.insert(0,str(ROOT/'_glim_matched_relation_controls_20261011'))
from controls import *
from indexed import IndexedParent
start=json.loads((H/'START.json').read_text(encoding='utf-8-sig'))
for p,d in start['files'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==d
book=json.loads((ROOT/'_glim_conditional_fields_b114_20261006'/'CODEC.json').read_text())
ns=definitions(ROOT/'_glim_bounded_partition_b111_20261006'/'core.py',book)
docs=[(i,[*(ord(c) for c in text),EOS]) for i,text in enumerate(['가 나 가 나.','기 니 기 니니.','구 누 구 누니.'])]
tables=count_documents(docs,ns)
permutation=list(range(11172));random.Random(20261011).shuffle(permutation)
shuffled={'native58':[book['native58'][i] for i in permutation]}
maximum=0.;mask_checks=0;cases=0
sources=[[],[0xAC00],[0xAC00+j*617 for j in range(4)],[0xAC00]*4]
states=[(START,START,(),())]
state=states[0]
for ch in '가 나 가':state=ns['advance'](state,ord(ch))
states.append(state)
for kind in ['NATIVE','JAMO','SHUFFLE']:
    representation=shuffled if kind=='SHUFFLE' else book
    indexed=IndexedParent(tables,ns,representation,kind)
    for state in states:
        for source in sources:
            mass,stencil=indexed.masses(state,source)
            view=View(tables,ns,state);read=partition(kind,book,shuffled,source).compile_parent(view)
            expected={k:float(v) for k,v in read.masses.items()};expected[0]=expected.get(0,0)+float(read.tail)
            assert set(mass)==set(expected)
            maximum=max(maximum,max(abs(mass[k]-expected[k]) for k in mass))
            for y in [0xAC00,0xD7A3,32,EOS]:
                assert stencil.signature(y)==read.partition.signature(y);mask_checks+=1
                assert abs(ns['scalar'](tables,state,y)-view.prob(y))<1e-12
            cases+=1
# Fixed mathematical support, not corpus-derived natural counts.
uniform={name:{} for name,_ in LAYERS};uniform['U'][()]=({y:1 for y in range(0xAC00,0xD7A4)},11172)
state=(START,START,(),());source=sources[2]
t=time.perf_counter();indexed=IndexedParent(uniform,ns,book);first,_=indexed.masses(state,source);prepare=time.perf_counter()-t
t=time.perf_counter()
for _ in range(20):fast,_=indexed.masses(state,source)
fast_seconds=time.perf_counter()-t
t=time.perf_counter()
for _ in range(20):
    read=Partition(book,source).compile_parent(View(uniform,ns,state))
    slow={k:float(v) for k,v in read.masses.items()};slow[0]=slow.get(0,0)+float(read.tail)
slow_seconds=time.perf_counter()-t
maximum=max(maximum,max(abs(fast[k]-slow[k]) for k in fast))
entries=sum(v.entry_count() for v in indexed.indexes.values())
result={'verdict':'PASS_INDEXED_JOINT_PARENT_CELL_PREPARATION_COMPONENT','cases':cases,'mask_checks':mask_checks,'maximum_mass_difference':maximum,'benchmark':{'queries':20,'index_prepare_seconds':prepare,'indexed_query_seconds':fast_seconds,'fraction_view_query_seconds':slow_seconds,'index_entries':entries,'integer_count_payload_bytes_lower_bound':entries*8},'parameter_fits':0,'natural_data_read':False,'whole_LM_cost_advantage':False}
with (H/'RESULT.json').open('x') as f:json.dump(result,f,indent=2)
assert maximum<1e-12
print(json.dumps(result))
