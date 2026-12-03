"""Post-result failure decomposition; no parameter updates or gate changes."""
import core_v2 as k
import numpy as np
import math
from collections import Counter

k.verify()
locked = k.read(k.H/'DIAGNOSTIC_LOCK.json')
for name, digest in locked['files'].items():
    assert k.sha(k.H/name) == digest
model = k.read(k.H/'MODEL.json')
split = k.read(k.H/'FIT_SPLIT.json')
records = k.read(k.B77/'TRAIN_RECORDS.json')
fit = [records[i] for i in split['FIT_indices']]
pred_fit, eligible_fit = k.predict(model, fit)  # frozen FIT likelihood only
fit_gains = {arm: float(((pred_fit[arm]-pred_fit['GLOBAL'])/math.log(2)).sum()) for arm in k.NAMES}
fit_supported = {arm: float(((pred_fit[arm]-pred_fit['GLOBAL'])[eligible_fit]/math.log(2)).sum()) for arm in k.NAMES}
parts = {}
with np.load(k.H/'LOG_PROBABILITIES.npz') as scores, np.load(k.H/'ELIGIBILITY.npz') as elig:
    for name in ('HIDDEN', 'EVAL'):
        valid = elig[name]
        joint = scores[name+'_JOINT_LEARNED']
        parts[name] = {}
        for arm in k.NAMES[1:]:
            delta = (joint-scores[name+'_'+arm])/math.log(2)
            parts[name][arm] = dict(all_rows=float(delta.sum()),
                                   same_joint_eligible_rows=float(delta[valid].sum()),
                                   joint_fallback_rows=float(delta[~valid].sum()))
source_counts = Counter()
context_counts = Counter()
source_set, context_set = set(model['source']), set(model['context'])
for r in fit:
    a,b = k.args(r)
    if a in context_set and b in source_set:
        source_counts[b] += 1
        context_counts[a] += 1
joint_w = np.asarray(model['joint'])
global_w = np.asarray(model['global_weights'])
output = dict(status='POSTHOC_DIAGNOSTIC', no_refit=True, original_RESULT_unchanged=True,
    FIT_wholeword_gain_vs_GLOBAL=fit_gains, FIT_joint_eligible_gain_vs_GLOBAL=fit_supported,
    FIT_joint_eligible_events=int(eligible_fit.sum()),
    joint_vs_control_by_coverage_bits=parts,
    source_membership_class_sizes={str(x):model['z'].count(x) for x in range(4)},
    context_membership_class_sizes={str(x):model['c'].count(x) for x in range(4)},
    membership_changes=[{x:t[x] for x in ('epoch','changed_source','changed_context')} for t in model['class_trace'] if 'changed_source' in t],
    class_certificate_max_gap_nats=max(t['certificate']['gap_nats'] for t in model['class_trace'] if 'certificate' in t),
    joint_template_float64_bytes=int(joint_w.nbytes),
    source_plus_context_template_float64_bytes=int(np.asarray(model['source_class']).nbytes+np.asarray(model['context_class']).nbytes),
    learned_membership_dictionary_entries=len(model['z'])+len(model['c']),
    dictionary_string_utf8_bytes=sum(len(x.encode('utf8')) for x in model['source']+model['context']),
    dictionary_GLIM_tag_uint64_bytes=sum(len(k.pack(x)) for x in model['source']+model['context']),
    note='Posthoc decomposition only; no independent causal proof of sparse-data or optimizer explanation; byte components are not a total-cost comparison.')
for name, digest in locked['files'].items():
    assert k.sha(k.H/name) == digest
k.write('DIAGNOSTICS.json',output)
print('DIAGNOSTICS PASS')
