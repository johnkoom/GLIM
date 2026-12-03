"""Post-hoc interpretation of a frozen predicate; no corpus or predictions read."""
import hashlib,importlib.util,itertools,json,struct,time
from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=H.parent
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
start=time.perf_counter()
for row in load(H/'STRUCTURE_LOCK.json')['files']:assert sha(row['path'])==row['sha256'],row['path']
sp=importlib.util.spec_from_file_location('b124_posthoc_encoder',ROOT/'glim_encoder.py')
enc=importlib.util.module_from_spec(sp);sp.loader.exec_module(enc)
model=load(H/'MODEL.json');p=model['GROW_TRUE']['condition'];clauses=p['clauses'];assert len(clauses)==1
mask,value=clauses[0]['mask'],clauses[0]['value'];assert mask==value==294912
codec=load(ROOT/'_glim_witness_conditions_b119_20261007'/'CODEC.json')['native58']
flags=[]
for n,code in enumerate(codec):
    assert int(enc.encode_syllable(chr(0xac00+n)),2)==code
    flags.append((code&mask)==value)
assert len(flags)==11172
by_t=[set(flags[t::28]) for t in range(28)];assert all(len(s)==1 for s in by_t)
targets={t for t,s in enumerate(by_t) if True in s}
assert targets=={6,15,27}
assert [enc.JONGSUNG_LIST[t] for t in sorted(targets)]==['ㄶ','ㅀ','ㅎ']
truth=[t in targets for t in range(28)];exact=[];complements=[];total=0
for states in itertools.product((-1,0,1),repeat=5):
    m=sum(1<<i for i,s in enumerate(states) if s!=-1)
    v=sum(1<<i for i,s in enumerate(states) if s==1)
    a=[(t&m)==v for t in range(28)];total+=1
    if a==truth:exact.append({'mask':m,'value':v})
    if a==[not x for x in truth]:complements.append({'mask':m,'value':v})
assert total==243 and not exact and not complements
bitset=sum(1<<t for t in targets)
for n,f in enumerate(flags):assert bool((bitset>>(n%28))&1)==f
raw=(ROOT/'_glim_joint_mask_growth_b122_20261007'/'GROW_TRUE_PREDICATE.bin').read_bytes()
magic,width,count=struct.unpack('<4sHH',raw[:8]);assert magic==b'B122' and width==116 and count==1 and len(raw)==40
oldmask=int.from_bytes(raw[8:24],'little');oldvalue=int.from_bytes(raw[24:40],'little')
birth=load(H/'TRUE_BIRTH.json')
beam_ranks=[r for r in birth['root_ranks'] if {'mask':r['mask'],'value':r['value']} in birth['beam']]
row=next(r for r in load(H/'TRUE_CONFIRMATION.json')['GROW'] if r['condition']==p)
out={'status':'PASS_FROZEN_STRUCTURE_INTERPRETATION','post_hoc':True,'corpus_read':False,'natural_rescore':False,
    'legal_codes_checked':len(flags),'native_mask':mask,'native_value':value,'native_bit_positions':[i for i in range(116) if mask>>i&1],
    'selected_legal_syllables':sum(flags),'coda_ordinals':sorted(targets),'coda_labels':[enc.JONGSUNG_LIST[t] for t in sorted(targets)],
    'independent_of_initial_and_vowel':True,'uses_older_frame':bool(mask>>58),
    'jamo_coda_single_cubes_checked':total,'jamo_single_cube_exact':exact,'jamo_single_cube_complement':complements,
    'generic_coda_membership_bitset':bitset,'generic_membership_payload_bytes':4,'generic_membership_truth_verified':True,
    'membership_conversion_or_cost_measured':False,'native_exclusive_quality_proven':False,
    'B122_partial_condition_same':(mask,value)==(oldmask,oldvalue),'B122_quality_restored':False,
    'beam_root_ranks':beam_ranks,'frozen_selected_confirmation':row,'seconds_internal':time.perf_counter()-start}
assert not (H/'STRUCTURE.json').exists()
(H/'STRUCTURE.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(out,ensure_ascii=False))
