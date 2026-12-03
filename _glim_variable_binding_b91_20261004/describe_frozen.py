"""Read-only saved TRAIN diagnostics. No new inference, fit, or evaluation."""
import json,math
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent
def load(p):return json.loads(Path(p).read_text(encoding='utf8'))
records=load(ROOT/'_glim_binding_partition_b77_20261004/TRAIN_RECORDS.json');programs=load(H/'PROGRAMS.json');discovery=load(H/'DISCOVERY.json')
with np.load(H/'TRAIN_CACHE.npz') as z:data={k:z[k] for k in ('row','entry','feature','word','match','noncopy','generated')}
ignored=set();content=set();feature_hits=0
for e,f in zip(data['entry'],data['feature']):
    if not 8<=int(f)<8+len(programs['TRUE']) or not data['match'][e]:continue
    row=int(data['row'][e])
    if not data['noncopy'][row]:continue
    feature_hits+=1;prog=programs['TRUE'][int(f)-8]
    if prog[0]=='FIELD' and prog[-1]==7 and len(records[row]['sources'][prog[1]])==1:ignored.add(row)
    else:content.add(row)
out={'program_families':{arm:{'FIELD':sum(p[0]=='FIELD' for p in rules),'partial_FIELD':sum(p[0]=='FIELD' and p[-1]!=7 for p in rules),'SPLICE':sum(p[0]=='SPLICE' for p in rules)} for arm,rules in programs.items()},'grammar_support':{arm:{k:discovery[arm][k] for k in ('grammar_candidates','raw_observed_candidates','eligible_candidates')} for arm in programs},'TRAIN_distinct_generated_noncopy_events':int(data['generated'].sum()),'TRUE_generated_noncopy_feature_hits':feature_hits,'template_content_ignored_distinct_events':len(ignored),'content_both_sources_distinct_events':len(content),'content_both_sources_without_ignored_alternative':len(content-ignored),'same_template_multiple_output_groups_by_arm':{arm:sum(row['same_template_multiple_output_groups'] for row in discovery[arm]['selected']) for arm in programs},'natural_EVAL_predictions':False}
with np.load(H/'TRAIN_PREDICTIONS.npz') as z:out['in_sample_TRAIN_gain_vs_REF_bits']={name:float(((z[name]-z['REF'])/math.log(2)).sum()) for name in z.files}
(H/'FROZEN_DESCRIPTION.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf8');print(json.dumps(out,ensure_ascii=False),flush=True)
