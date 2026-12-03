"""Exact frozen coefficient transformation; not an optimizer or LM fit."""
from fractions import Fraction
from algebra import solve

SLOTS=((1,1),(74,71),(148,142),(221,212),(294,282))

def transform(codes,basis,jamo_theta):
    if len(jamo_theta)!=367:raise ValueError('JAMO_PARAMETERS')
    theta=[Fraction(0)]*352;theta[0]=Fraction.from_float(jamo_theta[0]);theta[141]=Fraction.from_float(jamo_theta[147])
    fields=(('CHO',19,37,21,0,0),('JUNG',21,23,14,19,18),('JONG',28,0,23,40,38))
    for name,size,shift,width,old_offset,new_offset in fields:
        patterns={}
        for i,code in enumerate(codes):
            category=i//588 if name=='CHO' else (i//28)%21 if name=='JUNG' else i%28
            value=(code>>shift)&((1<<width)-1)
            if category in patterns and patterns[category]!=value:raise ValueError('FIELD_MAPPING')
            patterns[category]=value
        masks=basis[name]['selected_field_masks']
        if len(masks)!=size:raise ValueError('INCOMPLETE_BASIS')
        matrix=[[int(patterns[c]&mask==mask) for mask in masks] for c in range(size)]
        vectors=[[jamo_theta[old_base+old_offset+c] for c in range(size)] for old_base,_ in SLOTS]
        coefficients=solve(matrix,vectors)
        for (_,new_base),weights in zip(SLOTS,coefficients):
            for k,w in enumerate(weights[1:]):theta[new_base+new_offset+k]=w
            theta[new_base+66]+=weights[0]
    for old_base,new_base in SLOTS:
        for category in range(5):theta[new_base+65+category]+=Fraction.from_float(jamo_theta[old_base+68+category])
    return theta
