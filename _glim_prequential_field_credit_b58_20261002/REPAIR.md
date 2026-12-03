# B58 independent audit reference repair

The first audit ended after 1.480005500s with AttributeError before chronological replay: the independent B26 reference module does not export RADIX. The audit had attempted to reuse that constant. Define the already specified query packing base locally as RADIX=1<<21 and use it for query construction/unpacking. No learning/data/result/contract/cost/tolerance changes or main rerun.

Preserve audit_01_failed.py, LOCK_01_before_audit_repair.json, WATCH_02_audit{,_START}.json and stdout/stderr. Original main consumed21.075544900s, failed audit1.480005500s; both remain in the same150s cumulative allowance. Repaired audit still has90s per-attempt cap bounded by the remaining total. Repaired LOCK adds original evidence and freezes main RESULT/PROBABILITIES too.
