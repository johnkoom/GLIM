import json,hashlib
from pathlib import Path
h=Path(__file__).resolve().parent;r=h.parent;b=r/'_glim_relative_rules_b86_20261004';p=r/'_glim_conditional_templates_b85_20261004';c=r/'_glim_binding_partition_b77_20261004'
assert not (h/'REPAIR_LOCK.json').exists()
paths=[h/n for n in ('CONTRACT.md','core.py','numerical_smoke.py','run.py','audit.py','watch.py','setup_repair_lock.py','REPRODUCTION.json','ORIGINAL_NONE_MASS_ATTEMPT.json')]
paths += [b/'core.py',b/'CONTRACT.md',b/'SMOKE.json',b/'CLOSURE.json',p/'MODEL.json',p/'FIT_SPLIT.json',c/'TRAIN_RECORDS.json',c/'EVAL_RECORDS.json',r/'GLIM_DEFAULT_GOAL.md',r/'glim_encoder.py']
(h/'REPAIR_LOCK.json').write_text(json.dumps(dict(files=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths]),ensure_ascii=False,indent=2),encoding='utf8')
print('REPAIR LOCK WRITTEN')
