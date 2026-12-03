"""Stored predicate/confirmation metadata only; never reads corpus or predictions."""
import hashlib,json,math,time
from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=H.parent;OLD=ROOT/'_glim_witness_conditions_b119_20261007'
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
for row in load(H/'POSTHOC_KNOWN_LOCK.json')['files']:
    assert hashlib.sha256(Path(row['path']).read_bytes()).hexdigest()==row['sha256']
start=time.perf_counter();checks=load(H/'CONFIRMATION.json');oldchecks=load(OLD/'CONFIRMATION.json')
old=next(r for r in oldchecks['ERROR_JAMO'] if r['accepted'])
assert old['condition']=={'bits':[1],'mask':2,'value':0}
known={'clauses':[{'mask':2,'value':0}]}
exact_generated=any(r['condition']==known for r in checks['COVER_JAMO'])
new_description=3+2+1*(math.ceil(math.log2(30))+1)
new_penalty=new_description+math.log2(len(checks['COVER_JAMO'])+1)
would_accept=min(old['support_propose']+old['support_confirm'])>=16 and old['gain_bits']>new_penalty and sum(v>0 for v in old['doc_gain_bits'])>=4
native=load(ROOT/'_glim_boolean_read_b120_20261007'/'NATIVE_CIRCUIT.json')['clauses']
assert not exact_generated and would_accept
assert len(native)<=8 and all(r['mask'].bit_count()<=4 for r in native)
max_generated_raw=max(r['gain_bits'] for r in checks['COVER_JAMO'])
assert max_generated_raw<0<old['gain_bits']
out={'status':'PASS','scope':'Posthoc stored known-condition language/proposer distinction; no natural learning or reselect',
    'known_JAMO_predicate':known,'known_JAMO_fits_single_clause_single_literal_language':True,
    'syntactically_identical_JAMO_candidate_generated':exact_generated,
    'B119_same_PROP_CONF_parent_output_confirmation_gain_bits':old['gain_bits'],
    'B121_description_bits_for_known_JAMO':new_description,'B121_penalty_bits_for_known_JAMO':new_penalty,
    'known_JAMO_would_pass_registered_confirmation_using_stored_gain':would_accept,
    'maximum_generated_JAMO_raw_gain_bits':max_generated_raw,
    'any_generated_partition_equal_or_complement_on_both_PROP_CONF_possible':False,
    'partition_equivalence_argument':'Same counts/prior/joint estimator gives identical gain for equal or complemented grouping; generated gains negative versus known positive',
    'known_native_B120_partition_fits_B121_8clause_4literal_language':True,
    'known_native_grammar_uses_clauses':len(native),
    'known_native_B121_description_bits':3+sum(2+r['mask'].bit_count()*(math.ceil(math.log2(116))+1) for r in native),
    'known_native_actual_new_gain_not_scored':True,
    'conditional_statement_not_newly_adopted_model':True,
    'new_natural_fits':0,'new_natural_scores':0,'B121_models_changed':False,
    'seconds_internal':time.perf_counter()-start}
p=H/'KNOWN_CONDITION_DIAG.json';assert not p.exists();p.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(out))
