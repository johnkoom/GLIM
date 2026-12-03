import json,hashlib
from pathlib import Path
h=Path(__file__).resolve().parent;r=h.parent;p=r/'_glim_conditional_templates_b85_20261004';b=r/'_glim_relative_rules_b86r_20261004';c=r/'_glim_binding_partition_b77_20261004'
assert not (h/'LOCK.json').exists()
paths=[h/n for n in ('CONTRACT.md','core.py','smoke.py','run.py','audit.py','watch.py','setup_lock.py')]
paths += [r/'GLIM_DEFAULT_GOAL.md',r/'glim_encoder.py',p/'core.py',p/'MODEL.json',p/'FIT_SPLIT.json',b/'CLOSURE.json',r/'_glim_relative_rules_b86_20261004'/'core.py',c/'TRAIN_RECORDS.json',c/'EVAL_RECORDS.json']
(h/'LOCK.json').write_text(json.dumps(dict(files=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths],seconds_cap=120,threads=1,memory_mib=512),ensure_ascii=False,indent=2),encoding='utf8')
print('B87 LOCK WRITTEN')
