"""Separate column-span test and explicit GF(2) impossibility certificate."""
import hashlib,json,time
from pathlib import Path
from functools import reduce
H=Path(__file__).resolve().parent
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
for row in load(H/'POSTHOC_LANGUAGE_AUDIT_LOCK.json')['files']:
    assert hashlib.sha256(Path(row['path']).read_bytes()).hexdigest()==row['sha256']
start=time.perf_counter();codec=load(H/'CODEC.json');result=load(H/'LANGUAGE_DIAG.json')
codes=[int(codec['native58'][t]) for t in range(28)];labels=[(t//2)%2 for t in range(28)]
cols=[sum(((c>>j)&1)<<t for t,c in enumerate(codes)) for j in range(58)]+[(1<<28)-1]
basis={}
for c in cols:
    while c:
        pivot=c.bit_length()-1
        if pivot in basis:c^=basis[pivot]
        else:basis[pivot]=c;break
target=sum(v<<i for i,v in enumerate(labels));residual=target
while residual:
    pivot=residual.bit_length()-1
    if pivot not in basis:break
    residual^=basis[pivot]
assert residual!=0 and result['affine_parity_representable'] is False
# Track a combination of original rows while eliminating the lowest input bit.
equations={};certificate=None
for t,c in enumerate(codes):
    row=c|(1<<58);y=labels[t];w=1<<t
    while row:
        pivot=(row&-row).bit_length()-1
        if pivot not in equations:equations[pivot]=(row,y,w);break
        br,by,bw=equations[pivot];row^=br;y^=by;w^=bw
    if not row and y:
        certificate=[i for i in range(28) if w>>i&1];break
assert certificate is not None
native_xor=reduce(lambda a,b:a^b,(codes[i] for i in certificate),0)
target_xor=reduce(lambda a,b:a^b,(labels[i] for i in certificate),0)
assert native_xor==0 and len(certificate)%2==0 and target_xor==1
out={'status':'PASS','scope':'Independent codec-only subset rank and explicit affine contradiction; no natural fit/repair',
     'fixed_CHO_JUNG':[0,0],'coda_indices':certificate,'unicode_codepoints':[0xac00+i for i in certificate],
     'native58_xor':native_xor,'affine_constant_xor':len(certificate)%2,'target_label_xor':target_xor,
     'feature_column_rank':len(basis),'feature_plus_target_rank':len(basis)+1,
     'full_legal_set_impossibility_follows_from_subset':True,'seconds_internal':time.perf_counter()-start}
p=H/'LANGUAGE_AUDIT.json';assert not p.exists();p.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(out,ensure_ascii=False))
