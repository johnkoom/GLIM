"""Posthoc codec expressivity check. No natural data or refitting."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import hashlib,json,math,time
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
for r in load(H/'POSTHOC_LANGUAGE_LOCK.json')['files']:
    assert hashlib.sha256(Path(r['path']).read_bytes()).hexdigest()==r['sha256']
started=time.perf_counter();codec=load(H/'CODEC.json');codes=np.array(codec['native58'],dtype=np.uint64)
target=(np.arange(11172)%28>>1)&1
columns=[((codes>>i)&1).astype(np.int8) for i in range(58)]
matches=[];closest=None
for i in range(58):
    for j in range(i,58):
        v=columns[i] if i==j else columns[i]^columns[j]
        errors=int(np.count_nonzero(v!=target));score=min(errors,11172-errors)
        row={'bits':[i] if i==j else [i,j],'complement':errors>11172-errors,'mismatches':score}
        if score==0:matches.append(row)
        if closest is None or (score,len(row['bits']),row['bits'])<(closest['mismatches'],len(closest['bits']),closest['bits']):closest=row
# Gaussian elimination over GF(2), including an affine constant column.
basis={};inconsistent=False;variable_mask=(1<<59)-1
for code,y in zip(codes,target):
    row=int(code)|(1<<58)|(int(y)<<59)
    while row&variable_mask:
        pivot=(row&variable_mask).bit_length()-1
        if pivot in basis:row^=basis[pivot]
        else:basis[pivot]=row;break
    if not row&variable_mask and row>>59&1:inconsistent=True;break
solution=None
if not inconsistent:
    solution=0
    for p in sorted(basis):
        row=basis[p];value=(row>>59&1)^((row&solution&variable_mask).bit_count()%2)
        if value:solution|=1<<p
    assert all(((int(c)&(solution&((1<<58)-1))).bit_count()+(solution>>58&1))%2==int(y) for c,y in zip(codes,target))
# Independent category-level verification: source target is coda ordinal bit1.
assert all(int(target[n])==((n%28)//2)%2 for n in range(11172))
result={'status':'PASS','scope':'Posthoc full-codec expressivity, not natural predictions or a learned repair',
        'legal_glyphs':11172,'selected_JAMO_TOKEN_partition':'latest Han coda ordinal bit1',
        'exact_one_or_two_native_bit_parity_matches':matches,'closest_parity':closest,
        'affine_parity_representable':not inconsistent,'affine_solution_mask':solution,
        'new_natural_fits':0,'model_changed':False,'seconds_internal':time.perf_counter()-started}
p=H/'LANGUAGE_DIAG.json';assert not p.exists();p.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(result,ensure_ascii=False))
