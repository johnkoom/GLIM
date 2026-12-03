"""Exact field basis completion by degree-two bit conjunctions; no LM fit."""
import json,hashlib
from fractions import Fraction
from itertools import combinations
from pathlib import Path

HERE=Path(__file__).resolve().parent

class Basis:
    def __init__(self):self.rows={}
    def add(self,vector):
        value=[Fraction(v) for v in vector]
        for pivot,row in sorted(self.rows.items()):
            factor=value[pivot]
            if factor:value=[a-factor*b for a,b in zip(value,row)]
        pivot=next((i for i,v in enumerate(value) if v),None)
        if pivot is None:return False
        factor=value[pivot];self.rows[pivot]=[v/factor for v in value]
        return True

def solve(matrix,vectors):
    n=len(matrix);k=len(vectors)
    a=[[Fraction(v) for v in row]+[Fraction.from_float(float(vector[r])) for vector in vectors] for r,row in enumerate(matrix)]
    for c in range(n):
        pivot=next(r for r in range(c,n) if a[r][c])
        a[c],a[pivot]=a[pivot],a[c]
        scale=a[c][c];a[c]=[v/scale for v in a[c]]
        for r in range(n):
            if r!=c:
                scale=a[r][c]
                if scale:a[r]=[v-scale*w for v,w in zip(a[r],a[c])]
    coefficients=[[a[c][n+i] for c in range(n)] for i in range(k)]
    for vector,weights in zip(vectors,coefficients):
        assert all(sum(Fraction(v)*w for v,w in zip(row,weights))==Fraction.from_float(float(y)) for row,y in zip(matrix,vector))
    return coefficients

def main():
    reference=json.loads((HERE/'REFERENCE.json').read_text(encoding='utf-8'))
    for name,h in reference.items():
        assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==h
    codes=json.loads((HERE/'CODEC_INPUT.json').read_text(encoding='utf-8'))['native58']
    theta=json.loads((HERE/'JAMO.json').read_text(encoding='utf-8'))['theta']
    fields={};reconstructed=0
    for name,size,shift,width,offset in (('CHO',19,37,21,0),('JUNG',21,23,14,19),('JONG',28,0,23,40)):
        mapping={}
        for i,code in enumerate(codes):
            category=i//588 if name=='CHO' else (i//28)%21 if name=='JUNG' else i%28
            pattern=(code>>shift)&((1<<width)-1)
            if category in mapping:assert mapping[category]==pattern
            else:mapping[category]=pattern
        patterns=[mapping[c] for c in range(size)];basis=Basis();masks=[]
        basis.add([1]*size);masks.append(0)
        for bit in range(width):
            mask=1<<bit
            if basis.add([int(value&mask==mask) for value in patterns]):masks.append(mask)
        linear_rank=len(masks);tested=0;accepted_pairs=[]
        for a,b in combinations(range(width),2):
            if len(masks)==size:break
            tested+=1;mask=(1<<a)|(1<<b)
            if basis.add([int(value&mask==mask) for value in patterns]):
                masks.append(mask);accepted_pairs.append([a+shift,b+shift])
        full=len(masks)==size
        matrix=[[int(value&mask==mask) for mask in masks] for value in patterns]
        maximum_coefficient=None
        if full:
            vectors=[[theta[base+offset+c] for c in range(size)] for base in (1,74,148,221,294)]
            weights=solve(matrix,vectors);reconstructed+=len(weights)
            maximum_coefficient=max(abs(float(w)) for row in weights for w in row)
        fields[name]={'categories':size,'linear_rank':linear_rank,'rank_after_degree_two':len(masks),
                      'additional_pair_conditions':len(accepted_pairs),'candidate_pairs_examined':tested,
                      'candidate_pair_cap':width*(width-1)//2,'selected_field_masks':masks,
                      'selected_absolute_bit_pairs':accepted_pairs,'full_category_effect_span':full,
                      'frozen_jamo_exact_reconstruction':full,'maximum_transformed_coefficient':maximum_coefficient}
    result={'verdict':'PASS_DEGREE_TWO_FIELD_SPAN_AUDIT','fields':fields,
            'additive_han_dimension':1+sum(v['rank_after_degree_two']-1 for v in fields.values()),
            'jamo_additive_han_dimension':66,'exactly_reconstructed_frozen_effects':reconstructed,
            'coefficient_transform_is_lm_fit':False,'nonlinear_bit_quality_gain_proven':False,
            'exceeds_jamo_function_class':False,'natural_reads':0,'lm_scores':0,'lm_parameter_updates':0}
    (HERE/'RESULT.json').write_text(json.dumps(result,indent=2),encoding='utf-8')

if __name__=='__main__':main()
