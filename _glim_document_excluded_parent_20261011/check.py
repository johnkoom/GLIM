from pathlib import Path
from collections import Counter,defaultdict
import hashlib,json
from excluded import *
H=Path(__file__).resolve().parent
start=json.loads((H/'START.json').read_text())
for name,digest in start['files'].items():assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest
book=json.loads((H.parent/'_glim_conditional_fields_b114_20261006'/'CODEC.json').read_text())
ns=definitions(H.parent/'_glim_bounded_partition_b111_20261006'/'core.py',book)
docs=[(i,[*(ord(ch) for ch in text),EOS]) for i,text in enumerate(['가 나 가 나.','기 니 기 니니.','구 누 구 누니.'])]

def oracle(documents):
    # Independent replay: no production state/key/advance functions.
    tables={name:defaultdict(Counter) for name,_ in LAYERS}
    encode=lambda chars:tuple(('G',book['native58'][ord(c)-0xAC00]) if '가'<=c<='힣' else ('U',ord(c)) for c in chars)
    for _,ys in documents:
        p2=p=START;prefix='';history=[]
        for y in ys:
            keys={'U':(),'c1':(p,),'c2':(p2,p)}
            if len(history)>=2 and len(prefix)<=4 and all('가'<=c<='힣' for c in prefix):
                keys['u']=encode(prefix);keys['RECENT']=(encode(history[-1]),encode(prefix))
            for name,key in keys.items():tables[name][key][y]+=1
            if y!=EOS:
                ch=chr(y)
                if ch.isspace():history=(history+[prefix])[-2:];prefix=''
                else:prefix+=ch
            p2,p=p,y
    return {name:{key:(dict(c),sum(c.values())) for key,c in groups.items()} for name,groups in tables.items()}

full=count_documents(docs,ns);assert full==oracle(docs)
assert all(full[name] for name,_ in LAYERS)
query_count=0;max_error=0.;held_absence=0
for doc,ys in docs:
    held=count_documents([(doc,ys)],ns)
    reduced=subtract(full,held)
    independent=oracle([(i,z) for i,z in docs if i!=doc])
    assert reduced==independent
    held_absence+=int(reduced!=full)
    state=(START,START,(),())
    for y in ys:
        for target in [y,EOS,ord(' '),ord('힣'),ord('A')]:
            a=ns['scalar'](reduced,state,target);b=ns['scalar'](independent,state,target)
            max_error=max(max_error,abs(a-b));assert a==b and a>0;query_count+=1
        state=ns['advance'](state,y)
assert subtract(full,full)=={name:{} for name,_ in LAYERS}
negative_checks=0
for fn in [lambda:count_documents([docs[0],docs[0]],ns),
           lambda:count_documents([(0,[0xD800,EOS])],ns),
           lambda:count_documents([(0,[EOS,65,EOS])],ns),
           lambda:subtract(count_documents([docs[0]],ns),full)]:
    try:fn()
    except ValueError:negative_checks+=1
assert negative_checks==4
result={'verdict':'PASS_SYNTHETIC_DOCUMENT_EXCLUSION_COMPONENT','documents':3,
        'events':sum(len(ys) for _,ys in docs),'excluded_replay_matches':3,
        'held_changes_parent':held_absence,'probability_queries':query_count,
        'max_probability_difference':max_error,'negative_checks':negative_checks,
        'natural_data_read':False,'parameter_fits':0,'strong_FIXED_connected':False}
with (H/'RESULT.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps(result))
