"""Exact observation-language algebra and stored cost accounting; no scoring."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import json, math, hashlib, time
from pathlib import Path
import numpy as np
import sympy as sp
from sympy.polys.matrices import DomainMatrix

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
CAMPAIGN=ROOT/'_glim_scale_campaign_prepared_20261014'
OLD=ROOT/'_glim_field_compiled_natural_prepared_20261012'
OUT=HERE/'output'
def read(path): return json.loads(path.read_text(encoding='utf-8-sig'))
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def save(name,value):
    with (OUT/name).open('x',encoding='utf-8') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
def exact_rank(array):
    return DomainMatrix.from_Matrix(sp.Matrix(array.tolist())).convert_to(sp.QQ).rank()

def main():
    started=time.perf_counter()
    contract=read(HERE/'CONTRACT.json')
    for path,digest in contract['inputs'].items():
        assert sha(Path(path))==digest,'INPUT_CHANGED'
    codes=read(OLD/'CODEC_INPUT.json')['native58']
    # 58 shape bits and five semantic flags versus C19/V21/T28 and five flags.
    t=np.zeros((73,63),dtype=np.int64)
    for c in range(19):
        code=codes[c*588]
        for bit in range(37,58):t[c,bit]=(code>>bit)&1
    for v in range(21):
        code=codes[v*28]
        for bit in range(23,37):t[19+v,bit]=(code>>bit)&1
    for final in range(28):
        for bit in range(23):t[40+final,bit]=(codes[final]>>bit)&1
    for category in range(5):t[68+category,58+category]=1
    native=np.zeros((11176,63),dtype=np.int64)
    jamo=np.zeros((11176,73),dtype=np.int64)
    for i,code in enumerate(codes):
        for bit in range(58):native[i,bit]=(code>>bit)&1
        native[i,59]=1
        jamo[i,[i//588,19+(i//28)%21,40+i%28,69]]=1
    for row,category in enumerate((0,2,3,4),11172):
        native[row,58+category]=1;jamo[row,68+category]=1
    assert np.array_equal(jamo@t,native),'LEGAL_PRODUCT_OR_LINEAR_MAP_FAILURE'
    # Every legal C,V,T row is base plus one difference for each field.
    # Four other flags complete the feature span; verified on all observations.
    representative=[0]+[i*588 for i in range(1,19)]+[i*28 for i in range(1,21)]+list(range(1,28))+list(range(11172,11176))
    n=np.column_stack((np.ones(len(representative),dtype=np.int64),native[representative]))
    j=np.column_stack((np.ones(len(representative),dtype=np.int64),jamo[representative]))
    nr,jr=exact_rank(n),exact_rank(j)
    # Basis span is an algebraic product claim, independently verify its row formula.
    for i in range(11172):
        expected=native[(i//588)*588]+native[((i//28)%21)*28]+native[i%28]-2*native[0]
        assert np.array_equal(expected,native[i])
    witness=None
    ns=sp.Matrix(n.tolist()).T.nullspace()
    for column in range(1,69):
        target=sp.Matrix(j[:,column].tolist())
        for vector in ns:
            value=(vector.T*target)[0]
            if value:
                scale=sp.ilcm(*[x.q for x in vector]);integers=[int(x*scale) for x in vector]
                divisor=math.gcd(*integers);integers=[x//divisor for x in integers]
                assert all(v==0 for v in (sp.Matrix([integers])*sp.Matrix(n.tolist())))
                dot=int((sp.Matrix([integers])*target)[0]);assert dot!=0
                witness={'jamo_column_with_bias':column,
                         'category':'C' if column<=19 else 'V' if column<=40 else 'T',
                         'category_ordinal':column-1 if column<=19 else column-20 if column<=40 else column-41,
                         'observations':[{'unicode_ordinal':representative[k], 'weight':v} for k,v in enumerate(integers) if v],
                         'annihilates_native_affine_features_exactly':True,
                         'jamo_indicator_dot':dot}
                break
        if witness:break
    assert witness is not None and nr<jr,'STRICT_INCLUSION_NOT_ESTABLISHED'
    # For each saved Native model, map each Read/Write observation block exactly.
    mapped=[]
    for size in (16,48,128):
        payload=read(CAMPAIGN/'output'/f'stage_{size}'/'NATIVE.json')
        theta=np.asarray(payload['theta']);assert len(theta)==317
        blocks=[theta[1:64],theta[64:127],theta[128:191],theta[191:254],theta[254:317]]
        mapped_blocks=[t@b for b in blocks]
        errors=[float(np.max(np.abs(native@b-jamo@mb))) for b,mb in zip(blocks,mapped_blocks)]
        transformed=np.concatenate(([theta[0]],mapped_blocks[0],mapped_blocks[1],[theta[127]],mapped_blocks[2],mapped_blocks[3],mapped_blocks[4]))
        assert len(transformed)==367 and max(errors)<1e-12
        mapped.append({'stage':size,'read_logit_triangle_error_bound':sum(errors[:2]),
                       'write_logit_triangle_error_bound':sum(errors[2:]),
                       'native_theta_squared_norm':float(theta@theta),
                       'canonical_mapped_jamo_theta_squared_norm':float(transformed@transformed),
                       'minimum_norm_mapping_solved':False,'natural_predictions_recomputed':False})
    language={'status':'PASS_EXACT_STRICT_FUNCTION_INCLUSION',
              'observations':11176,'rank_basis_rows':len(representative),
              'native_affine_observation_rank_over_rationals':nr,
              'jamo_affine_observation_rank_over_rationals':jr,
              'jamo_to_native_feature_map_integer_exact':True,
              'native_affine_function_family_is_strict_subset_of_jamo':True,
              'witness':witness,'frozen_controller_mappings':mapped,
              'scope':'observation features and additive Read/Write controller language; not full end-to-end hypothesis class or optimizer convergence',
              'full_loss_gap_cause_proven':False,'L2_functional_minimum_norm_equivalence_proven':False,
              'new_fits':0,'natural_predictions':0,'external_network':False}
    save('LANGUAGE_RESULT.json',language)
    result=read(CAMPAIGN/'output'/'RESULT.json')
    watch=read(CAMPAIGN/'output'/'WATCH.json')
    guard=read(CAMPAIGN/'output'/'RECURSIVE_OUTPUT_GUARD.json')
    costs=[]
    for size in (16,48,128):
        fits=[f for f in result['fits'] if f['stage']==size]
        preparation={f['shared_training_preparation_seconds'] for f in fits};assert len(preparation)==1
        common={'shared_prepare_wall_seconds':next(iter(preparation)),
                'shared_counts_json_bytes':(CAMPAIGN/'output'/f'stage_{size}'/'COUNTS.json').stat().st_size,
                'codec_json_bytes':(OLD/'CODEC_INPUT.json').stat().st_size,
                'shared_counts_independent_representation_deployment':False}
        family_costs=[]
        for f in fits:
            family=f['family'];evaluation=result['stages'][str(size)]
            family_costs.append({'family':family,'train_compile_wall_seconds':f['compile_seconds'],
             'fit_wall_seconds':f['fit']['seconds'],'fit_cpu_seconds':f['fit']['cpu_seconds'],
             'fit_accepted_updates':f['fit']['accepted_updates'],'fit_termination':f['fit']['termination'],
             'model_file_including_fit_log_bytes':(CAMPAIGN/'output'/f'stage_{size}'/(family+'.json')).stat().st_size,
             'evaluation':{split:evaluation[split]['costs'][family] for split in ('DEV','CONF')}})
        costs.append({'stage':size,'common':common,'families':family_costs})
    fitted_wall=sum(f['compile_seconds']+f['fit']['seconds'] for f in result['fits'])
    common_prepare=sum(c['common']['shared_prepare_wall_seconds'] for c in costs)
    score_compile=sum(v['compile_seconds']+v['score_seconds'] for stage in result['stages'].values() for partition in stage.values() for v in partition['costs'].values())
    accounting={'status':'RECORDED_COSTS_RECONSTRUCTED_WITH_EXPLICIT_GAPS',
     'campaign_result_sha256':sha(CAMPAIGN/'output'/'RESULT.json'), 'stages':costs,
     'supervisor_wall_seconds':watch['wall_seconds'],
     'recorded_campaign_cpu_plus_guard':watch['sampled_cpu_including_supervisor']+guard['cpu_seconds'],
     'campaign_child_wall_seconds':result['wall'],
     'measured_fit_compile_wall_sum':fitted_wall,'measured_shared_train_prepare_wall_sum':common_prepare,
     'measured_main_arm_dev_conf_compile_score_wall_sum':score_compile,
     'campaign_child_other_wall_unallocated':result['wall']-fitted_wall-common_prepare-score_compile,
     'unallocated_wall_includes':['count serialization/reload','input/codebook/asset initialization','DEV/CONF Parent and route preparation','fixed-baseline score','exact backend diagnostics','bootstrap','gc','freeze/hash/output'],
     'unallocated_is_not_independent_IO_time':True,
     'main_sampled_peak_rss_bytes':watch['sampled_aggregate_peak_rss'],
     'guard_rss_not_measured':True,
     'missing':['representation-specific full ledger build/save/load/index costs','independent deployment peak memory per family','per-family complete fit CPU including compile and shared costs','energy'],
     'whole_goal_complete':False,'extra_benchmark':False}
    assert accounting['campaign_child_other_wall_unallocated']>=0
    save('COST_LEDGER.json',accounting)
    for path,digest in contract['inputs'].items():assert sha(Path(path))==digest,'POST_INPUT_CHANGED'
    save('RESULT.json',{'status':'AUDIT_COMPLETE','language_status':language['status'],
                        'cost_status':accounting['status'],'new_fits':0,'new_predictions':0,
                        'wall_seconds':time.perf_counter()-started,'whole_goal_complete':False})

if __name__=='__main__':main()
