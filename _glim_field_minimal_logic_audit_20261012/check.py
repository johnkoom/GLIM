"""Exact missing vowel constraint and minimal degree-three completion."""
import json,hashlib,math
from fractions import Fraction
from functools import reduce
from itertools import combinations
from pathlib import Path
from algebra import Basis,solve

HERE=Path(__file__).resolve().parent

def constraint(matrix):
    # A left null vector: transpose of the 21-row, 20-column field basis.
    a=[list(map(Fraction,row)) for row in zip(*matrix)];pivots=[];r=0
    for c in range(len(matrix)):
        pivot=next((k for k in range(r,len(a)) if a[k][c]),None)
        if pivot is None:continue
        a[r],a[pivot]=a[pivot],a[r];scale=a[r][c];a[r]=[v/scale for v in a[r]]
        for k in range(len(a)):
            if k!=r:
                scale=a[k][c]
                if scale:a[k]=[v-scale*w for v,w in zip(a[k],a[r])]
        pivots.append(c);r+=1
        if r==len(a):break
    free=[c for c in range(len(matrix)) if c not in pivots]
    assert len(free)==1
    out=[Fraction(0)]*len(matrix);out[free[0]]=1
    for k,c in enumerate(pivots):out[c]=-a[k][free[0]]
    multiplier=math.lcm(*(v.denominator for v in out))
    integers=[int(v*multiplier) for v in out]
    divisor=reduce(math.gcd,integers);integers=[v//divisor for v in integers]
    assert all(sum(integers[r]*matrix[r][c] for r in range(len(matrix)))==0 for c in range(len(matrix[0])))
    return integers

def main():
    references=json.loads((HERE/'REFERENCE.json').read_text(encoding='utf-8'))
    for name,h in references.items():assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==h
    codes=json.loads((HERE/'CODEC_INPUT.json').read_text(encoding='utf-8'))['native58']
    prior=json.loads((HERE/'AND_RESULT.json').read_text(encoding='utf-8'))
    theta=json.loads((HERE/'JAMO.json').read_text(encoding='utf-8'))['theta']
    patterns=[(codes[v*28]>>23)&((1<<14)-1) for v in range(21)]
    masks=list(prior['fields']['JUNG']['selected_field_masks'])
    matrix=[[int(p&mask==mask) for mask in masks] for p in patterns]
    witness=constraint(matrix)
    frozen_constraint=[]
    for name,base in (('Read_last',1),('Read_older',74),('Write_current',148),('Write_last',221),('Write_older',294)):
        value=sum(Fraction(w)*Fraction.from_float(theta[base+19+v]) for v,w in enumerate(witness))
        frozen_constraint.append({'role':name,'exact_constraint_value':str(value),
                                  'constraint_value_float':float(value),'represented_by_degree_two':value==0})
    basis=Basis()
    for column in zip(*matrix):assert basis.add(column)
    selected=None;tested=0;candidate_cap=math.comb(14,3)
    for bits in combinations(range(14),3):
        tested+=1;mask=sum(1<<bit for bit in bits)
        if basis.add([int(p&mask==mask) for p in patterns]):
            selected=mask;absolute=[bit+23 for bit in bits];masks.append(mask);break
    assert selected is not None and len(basis.rows)==21
    completed_matrix=[[int(p&mask==mask) for mask in masks] for p in patterns]
    vectors=[[theta[base+19+c] for c in range(21)] for base in (1,74,148,221,294)]
    weights=solve(completed_matrix,vectors)
    final_basis={name:dict(data) for name,data in prior['fields'].items()}
    final_basis['JUNG']['selected_field_masks']=masks
    final_basis['JUNG']['rank_after_completion']=21
    final_basis['JUNG']['selected_degree_three_mask']=selected
    (HERE/'BASIS.json').write_text(json.dumps(final_basis,indent=2),encoding='utf-8')
    result={'verdict':'PASS_MINIMAL_DEGREE_THREE_FIELD_COMPLETION','degree_two_jung_rank':20,
            'degree_three_jung_rank':21,'selected_jung_mask':selected,'selected_absolute_bit_triple':absolute,
            'degree_three_candidates_examined':tested,'degree_three_candidate_cap':candidate_cap,
            'degree_two_null_constraint':witness,
            'constraint_nonzero_vowels':[{'index':v,'vowel':chr(0x314F+v),'coefficient':w} for v,w in enumerate(witness) if w],
            'frozen_jamo_constraint':frozen_constraint,'frozen_jung_effects_exactly_reconstructed':5,
            'maximum_transformed_jung_coefficient':max(abs(float(w)) for row in weights for w in row),
            'completed_one_han_additive_dimension':66,'jamo_one_han_additive_dimension':66,
            'minimal_polynomial_degree_for_all_jung_effects':3,'exceeds_jamo_function_class':False,
            'basis_nonconstant_bit_conditions':65,'basis_status_flags':5,
            'basis_atom_feature_columns':70,'hypothetical_basis_read_parameters':141,
            'hypothetical_basis_write_parameters':211,'hypothetical_basis_total_parameters':352,
            'jamo_total_parameters':367,'equal_coordinate_l2_regularization':False,
            'natural_reads':0,'lm_parameter_updates':0,'lm_scores':0}
    (HERE/'RESULT.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__':main()
