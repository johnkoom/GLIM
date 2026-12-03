"""Codec linear-span and frozen controller audit; no corpus or LM execution."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import hashlib,json
from fractions import Fraction
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent

def rank(matrix):
    a=[[v if isinstance(v,Fraction) else Fraction(v) for v in row] for row in matrix]
    columns=len(a[0]);pivot_row=0
    for c in range(columns):
        pivot=next((r for r in range(pivot_row,len(a)) if a[r][c]),None)
        if pivot is None:continue
        a[pivot_row],a[pivot]=a[pivot],a[pivot_row]
        value=a[pivot_row][c];a[pivot_row]=[v/value for v in a[pivot_row]]
        for r in range(pivot_row+1,len(a)):
            factor=a[r][c]
            if factor:a[r]=[v-factor*w for v,w in zip(a[r],a[pivot_row])]
        pivot_row+=1
        if pivot_row==len(a):break
    return pivot_row

def main():
    references=json.loads((HERE/'REFERENCE.json').read_text(encoding='utf-8'))
    for name,h in references.items():
        if hashlib.sha256((HERE/name).read_bytes()).hexdigest()!=h:raise ValueError('INPUT_HASH_CHANGED')
    codes=json.loads((HERE/'CODEC_INPUT.json').read_text(encoding='utf-8'))['native58']
    model=json.loads((HERE/'JAMO.json').read_text(encoding='utf-8'))
    theta=model['theta']
    assert len(codes)==11172 and len(set(codes))==11172 and len(theta)==367
    fields={};ranks={};matrices={}
    config=(('CHO',19,37,21,0),('JUNG',21,23,14,19),('JONG',28,0,23,40))
    for field,size,shift,width,offset in config:
        mapping={}
        for i,code in enumerate(codes):
            category=i//588 if field=='CHO' else (i//28)%21 if field=='JUNG' else i%28
            pattern=(code>>shift)&((1<<width)-1)
            if category in mapping:assert mapping[category]==pattern
            else:mapping[category]=pattern
        assert len(mapping)==size and len(set(mapping.values()))==size
        matrix=[[1]+[(mapping[c]>>bit)&1 for bit in range(width)] for c in range(size)]
        r=rank(matrix);matrices[field]=matrix;ranks[field]=r
        fields[field]={'categories':size,'raw_field_bits':width,'exact_affine_rank':r,
                       'arbitrary_category_effect_dimension':size,'missing_linear_dimensions':size-r}
    roles=(('Read_last',1),('Read_older',74),('Write_current',148),('Write_last',221),('Write_older',294))
    frozen=[]
    for role,base in roles:
        for field,size,shift,width,offset in config:
            vector=[theta[base+offset+c] for c in range(size)]
            augmented=[row+[Fraction.from_float(float(v))] for row,v in zip(matrices[field],vector)]
            augmented_rank=rank(augmented)
            coefficients=np.linalg.lstsq(np.asarray(matrices[field],dtype=float),np.asarray(vector),rcond=None)[0]
            residual=np.asarray(vector)-np.asarray(matrices[field])@coefficients
            frozen.append({'role':role,'field':field,'affine_rank':ranks[field],
                           'augmented_exact_rank':augmented_rank,
                           'exactly_representable_by_linear_raw_bits':augmented_rank==ranks[field],
                           'least_squares_logit_residual_max':float(np.max(np.abs(residual))),
                           'least_squares_logit_residual_l2':float(np.linalg.norm(residual))})
    native_dimension=1+sum(r-1 for r in ranks.values())
    jamo_dimension=1+sum(size-1 for _,size,_,_,_ in config)
    result={'verdict':'PASS_EXACT_CODEC_LINEAR_SPAN_AUDIT','fields':fields,
            'one_han_position_native_additive_dimension':native_dimension,
            'one_han_position_jamo_additive_dimension':jamo_dimension,
            'frozen_jamo_role_field_effects':frozen,
            'nonrepresentable_role_field_effects':sum(not v['exactly_representable_by_linear_raw_bits'] for v in frozen),
            'lm_parameter_updates':0,'corpus_reads':0,'lm_scores':0,
            'causal_explanation_of_BPC_gap_proven':False,'nonlinear_bit_model_impossibility':False}
    (HERE/'RESULT.json').write_text(json.dumps(result,indent=2),encoding='utf-8')

if __name__=='__main__':main()
