# B49 input support: learning context direction across unseen prefix values

2026-10-01 before execution. LM chain: canonical current-prefix structure → learn source-effect direction → reuse one rule across differing prefix values → fewer duplicate coefficients → later whole-LM quality and total-cost. This verifies stage② label/support prerequisite only, not natural predictor success.

Only frozen B45 PROFILE_TRUE/cells and its RESULT/AUDIT plus B47 PREFIXES/RESULT/AUDIT. No raw corpus evaluation, CAL/DEV/HOLDOUT, learned model, GPU, external model or seal reopening. Existing B45 labels are FIT-derived diagnostics; SELECT columns must not select pairs or labels. Old model/results immutable.

Limit source to the six actual B/A FIRST/LAST/INNER2 bit fields; exclude LA/LB. Each cell must satisfy original FIT support: each source group >=32 in each document half; d0*d1>0 and abs(d0),abs(d1)>=.05+1e-8; dFIT agrees with both. Prefix IDs refer to original B47 text. Each (sourcefeature,Fork,prefix) unique. Label y=1 for positive FITtheta1−FITtheta0, otherwise0. Independently check dFIT from stored FITtheta1−theta0. Read only FIT columns 0..9,14..15 and never use SELECT signs/gains to filter.

Prefix-value fold fixed as int.from_bytes(SHA256(prefix.encode('utf8')).digest()[:8],'big') % 3. Fold0/1→gateFIT, fold2→gatevalidation. Same prefix across all source/Forks always assigned the same fold. Eligibility per source/Fork: minimum18 distinct prefix values; gateFIT label0>=4,label1>=4; gatevalidation label0>=2,label1>=2. No relaxation to rescue a sample. Record all groups and counts. Exposed original FIT diagnostics are not independent LM labels; no bootstrap over overlapping groups.

If no group eligible: INCONCLUSIVE_SAMPLE, do not train B49 gate; identify which support is lacking. If groups eligible: INPUT_SUPPORT_READY, freeze list for a separate gate-learning contract; no learning/adoption in this bundle. Raw support doesn't establish structure advantage. Query TRUE/SHUFFLE/TOKEN/JAMO matched labels planned only after support.

Main2s + independent audit3s, cumulative10s failincluded, CPUthread1/256MiB. Hash freeze code/input/contract/watch. Audit does not import main; Counter aggregation, independent text-hash fold, direct half-theta/labels, separate gates and full traces. No extra search or seed.

Stages ①100%,②83%,③~⑥0%waiting,target0%,goalactive.
