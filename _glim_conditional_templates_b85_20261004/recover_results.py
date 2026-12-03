"""Recover the unchanged reporting tail from frozen prediction arrays; never fit/predict."""
import ast
import hashlib
import json
import math
import os
import time
from pathlib import Path
for thread_var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[thread_var] = '1'
import numpy as np
import core_v2 as k

start = time.perf_counter()
k.verify()
lock = k.read(k.H / 'RECOVERY_LOCK.json')
for name, digest in lock['files'].items():
    assert k.sha(k.H / name) == digest, name
assert not (k.H / 'RESULT.json').exists()
freeze = k.read(k.H / 'TRAIN_FREEZE.json')
for name, digest in freeze['files'].items():
    assert k.sha(k.H / name) == digest
model = k.read(k.H / 'MODEL.json')
split_indices = k.read(k.H / 'FIT_SPLIT.json')
records = k.read(k.B77 / 'TRAIN_RECORDS.json')
hide = np.zeros(len(records), dtype=bool)
hide[split_indices['HIDDEN_indices']] = True
assert np.flatnonzero(~hide).tolist() == split_indices['FIT_indices']
fit = [records[i] for i in split_indices['FIT_indices']]
frozen = freeze['files']
with np.load(k.H / 'LOG_PROBABILITIES.npz') as archive:
    saved_pred = {name: archive[name].copy() for name in archive.files}
with np.load(k.H / 'ELIGIBILITY.npz') as archive:
    saved_eligible = {name: archive[name].copy() for name in archive.files}

# Execute the ORIGINAL metric definitions and fixed bootstrap seeds.
# Change only prediction source, serialization scalar conversion, redundant npz
# writes, and the unavailable in-process timer. Code and arrays are prelocked.
source = (k.H / 'run_v2.py').read_text(encoding='utf8')
tail = source[source.index('summaries={};'):]
old = 'pred,valid=k.predict(model,rows)'
assert tail.count(old) == 1
tail = tail.replace(old, "pred={n:saved_pred[split+'_'+n] for n in k.NAMES};valid=saved_eligible[split]")
assert tail.count('docs=sorted(set(doc))') == 1
tail = tail.replace('docs=sorted(set(doc))', 'docs=[int(d) for d in sorted(set(doc))]')
old_save = ";np.savez_compressed(k.H/'LOG_PROBABILITIES.npz',**scoresaved);np.savez_compressed(k.H/'ELIGIBILITY.npz',**eligsaved)"
assert tail.count(old_save) == 1
tail = tail.replace(old_save, '')
assert tail.count('runtime_seconds=time.perf_counter()-start') == 1
tail = tail.replace('runtime_seconds=time.perf_counter()-start', 'runtime_seconds=None')
tree = ast.parse(tail)
for node in ast.walk(tree):
    if isinstance(node, ast.Call):
        assert ast.unparse(node.func) not in ('k.predict', 'k.fitting', 'k.fit_weights', 'np.savez_compressed')
tail_hash = hashlib.sha256(tail.encode('utf8')).hexdigest()
assert tail_hash == lock['report_tail_sha256']
exec(compile(tree, 'frozen_original_reporting_tail', 'exec'), globals())
for name, digest in lock['files'].items():
    assert k.sha(k.H / name) == digest, name
result_hash = k.sha(k.H / 'RESULT.json')
k.write('RECOVERY.json', dict(
    status='PASS', original_failure='NumPy int64 document ids not JSON serializable',
    result_sha256=result_hash, original_metrics_and_bootstrap_seeds=True,
    reports_from_saved_probability_arrays=True, natural_refit=False,
    natural_prediction_rerun=False, original_inprocess_runtime_unavailable=True,
    original_watch_wall_seconds=k.read(k.H / 'WATCH_04_run_v2.json')['seconds'],
    recovery_wall_seconds=time.perf_counter()-start, report_tail_sha256=tail_hash))
print('REPORT RECOVERY PASS')
