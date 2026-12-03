"""Lock recovery artifacts and exact original reporting code before execution."""
import ast
import hashlib
import json
from pathlib import Path

h = Path(__file__).resolve().parent
assert not (h/'RECOVERY_LOCK.json').exists()
tail = (h/'run_v2.py').read_text(encoding='utf8').split('summaries={};', 1)[1]
tail = 'summaries={};' + tail
changes = [
    ('pred,valid=k.predict(model,rows)', "pred={n:saved_pred[split+'_'+n] for n in k.NAMES};valid=saved_eligible[split]"),
    ('docs=sorted(set(doc))', 'docs=[int(d) for d in sorted(set(doc))]'),
    (";np.savez_compressed(k.H/'LOG_PROBABILITIES.npz',**scoresaved);np.savez_compressed(k.H/'ELIGIBILITY.npz',**eligsaved)", ''),
    ('runtime_seconds=time.perf_counter()-start', 'runtime_seconds=None')]
for old, new in changes:
    assert tail.count(old) == 1
    tail = tail.replace(old, new)
ast.parse(tail)
names = ['run_v2.py', 'MODEL.json', 'FIT_SPLIT.json', 'TRAIN_FREEZE.json',
         'LOG_PROBABILITIES.npz', 'ELIGIBILITY.npz', 'recover_results.py',
         'REPORT_FIX_CONTRACT.md', 'WATCH_04_run_v2.json', 'lock_recovery.py']
data = dict(files={n:hashlib.sha256((h/n).read_bytes()).hexdigest() for n in names},
            report_tail_sha256=hashlib.sha256(tail.encode('utf8')).hexdigest(),
            changes=changes, predictions_and_model_immutable=True)
(h/'RECOVERY_LOCK.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
print('RECOVERY LOCK WRITTEN')
