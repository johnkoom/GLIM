import json,hashlib
from pathlib import Path
h=Path(__file__).resolve().parent;r=h.parent;b=r/'_glim_conditional_templates_b85_20261004';p=r/'_glim_binding_partition_b77_20261004'
assert not (h/'LOCK.json').exists()
paths=[r/'GLIM_DEFAULT_GOAL.md',r/'glim_encoder.py',b/'core.py',b/'MODEL.json',b/'FIT_SPLIT.json',b/'CLOSURE.json',p/'TRAIN_RECORDS.json',p/'EVAL_RECORDS.json']
paths += [h/n for n in ('CONTRACT.md','core.py','smoke.py','run.py','audit.py','watch.py','setup_lock.py')]
data=dict(files=[dict(path=str(x),sha256=hashlib.sha256(x.read_bytes()).hexdigest()) for x in paths],seconds_cap=120,memory_mib=512,threads=1)
(h/'LOCK.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
print('B86 LOCK WRITTEN')
