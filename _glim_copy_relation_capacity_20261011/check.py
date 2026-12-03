from pathlib import Path
from collections import Counter
import hashlib,importlib.util,json,time
H=Path(__file__).resolve().parent;R=H.parent;t=time.perf_counter()
read=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
start=read(H/'START.json')
for name,digest in start['files'].items():assert sha(Path(name))==digest
spec=importlib.util.spec_from_file_location('frozen_transport',R/'_glim_field_transport_kernel_20261011'/'transport.py')
transport=importlib.util.module_from_spec(spec);spec.loader.exec_module(transport)
codec=transport.Codec(read(R/'_glim_conditional_fields_b114_20261006'/'CODEC.json'))
train=read(R/'_glim_word_clock_learning_diagnostic_20261009'/'TRAIN_ROWS.json')
parent=read(R/'_glim_word_clock_learning_diagnostic_20261009'/'FROZEN_MODELS.json')['RECURRENT']
evaldata=read(R/'_glim_cross_local_response_learning_20261011'/'POSITIVE_ROWS.json')
assert len(train)==4 and sum(map(len,train))==1796

def completed_anchors(doc):
    completed=[];pending=[];rows=[]
    for row in doc:
        rows.append(completed[-2:])
        y=row['y']
        if y==0x110000:pending=[]
        elif y==32:
            completed.append(pending[-1] if pending and all(44032<=v<=55203 for v in pending) else None)
            pending=[]
        else:pending.append(y)
    return rows

training_targets=0;training_anchors=Counter()
for doc in train:
    for row,anchors in zip(doc,completed_anchors(doc)):
        if row['c'] in (1,2):
            assert len(anchors)==2 and all(v is not None and (v-44032)//588==0 for v in anchors)
            training_targets+=1;training_anchors.update(anchors)
evaluation_targets=0;eval_anchors=Counter()
for doc,offsets in zip(evaldata['documents'],evaldata['target_offsets']):
    anchors=completed_anchors(doc)
    for offset in offsets:
        assert doc[offset]['c'] in (1,2)
        values=anchors[offset]
        assert len(values)==2 and all(v is not None and (v-44032)//588==0 for v in values)
        evaluation_targets+=1;eval_anchors.update(values)
assert evaluation_targets==240

def integer_mass(counts,subset,anchor_index,target):
    # Independent scalar preimages, not native mask/query functions.
    out=0
    for donor in range(11172):
        fields=[donor//588,donor//28%21,donor%28]
        anchor=[anchor_index//588,anchor_index//28%21,anchor_index%28]
        for f in range(3):
            if subset>>f&1:fields[f]=anchor[f]
        if fields[0]*588+fields[1]*28+fields[2]==target:out+=19*counts[donor//588]+64
    return out

all_anchors=sorted(set(training_anchors)|set(eval_anchors));comparisons=[]
for l,counts in enumerate(parent['counts']):
    assert counts[1]==counts[2]
    mass=[19*counts[i//588]+64 for i in range(11172)]
    for anchor_y in all_anchors:
        anchor_index=anchor_y-44032;assert anchor_index//588==0
        for subset in range(8):
            program=codec.program(subset,codec.words[anchor_index]);index=codec.index(mass,program)
            targets=(588,1176)
            native=[codec.query(codec.words[y],program,index) for y in targets]
            scalar=[integer_mass(counts,subset,anchor_index,y) for y in targets]
            assert native==scalar and native[0]==native[1]
            assert mass[588]+native[0]==mass[1176]+native[1]
            comparisons.append({'local':l,'anchor_ordinal':anchor_index,'subset':subset,'target_C1_mass':native[0],'target_C2_mass':native[1]})
result={'verdict':'NO_TARGET_RELATION_DISCRIMINATION_IN_FIXED_COPY_SCOPE',
        'training_C1_C2_rows':training_targets,'frozen_target_rows':evaluation_targets,
        'observed_anchor_ordinals':sorted(y-44032 for y in all_anchors),'comparisons':comparisons,
        'any_subset_anchor_convex_mixture_preserves_target_odds_one':True,
        'even_with_parity_conditioned_selection':True,'learning_fit_calls':0,
        'not_global_impossibility':True,'not_new_natural_permission':True,'seconds_child':time.perf_counter()-t}
with (H/'RESULT.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps({k:v for k,v in result.items() if k!='comparisons'}))
