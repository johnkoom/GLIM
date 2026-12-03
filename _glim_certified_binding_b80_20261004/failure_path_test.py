"""Execute the real AST gate block with controlled certificate states.

No fitting or natural EVAL is performed; the recorded B80 run stays immutable.
"""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import ast
import hashlib
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np

H = Path(__file__).resolve().parent
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
patch_lock = json.loads((H/'PATCH_LOCK.json').read_text(encoding='utf8'))
for name, digest in patch_lock['files'].items():
    assert sha(H/name) == digest

def gate_script(name):
    tree = ast.parse((H/name).read_text(encoding='utf8'))
    start = next(i for i,n in enumerate(tree.body)
                 if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='certified' for t in n.targets))
    stop = next(i for i,n in enumerate(tree.body)
                if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='ev' for t in n.targets))
    assert start < stop
    # The sentinel marks reaching the actual first EVAL-read boundary.
    sentinel = ast.parse("EVAL_reached = True").body
    return compile(ast.fix_missing_locations(ast.Module(body=tree.body[start:stop]+sentinel,type_ignores=[])),name,'exec')

def execute(name, certified, equal):
    with tempfile.TemporaryDirectory(prefix='b80_gate_') as tmp:
        folder=Path(tmp)
        for n in ['TRAIN_CERTIFICATES.json','MODELS.npz','TRAIN_GROUPS.npz','NEWTON_TRACE.jsonl']:
            (folder/n).write_bytes(b'controlled regression fixture')
        saved={}
        o=SimpleNamespace(H=folder,sha=sha,save=lambda n,v:saved.__setitem__(n,v))
        ns=dict(o=o,np=np,certs={'TRUE':{'certified':True},'JAMO':{'certified':certified}},
                models={'TRUE':np.array([.6,.4]),'JAMO':np.array([.6,.4] if equal else [.5,.5])},EVAL_reached=False)
        outcome='RETURNED'
        try: exec(gate_script(name),ns)
        except SystemExit as e:
            assert e.code==0
            outcome='EXIT_ZERO'
        except AssertionError: outcome='ASSERTION'
        return outcome,ns['EVAL_reached'],saved

# Reproduce the real archived bug, rather than testing a rewritten toy gate.
outcome,reached,saved=execute('run.py',False,False)
assert outcome=='ASSERTION' and not reached and 'RESULT.json' not in saved
outcome,reached,saved=execute('run_v2.py',False,False)
assert outcome=='EXIT_ZERO' and not reached
assert saved['RESULT.json']['status']=='INCONCLUSIVE_OPTIMIZATION'
assert saved['RESULT.json']['EVAL_not_read'] is True
assert saved['TRAIN_FREEZE.json']['all_models_certified'] is False
outcome,reached,saved=execute('run_v2.py',True,True)
assert outcome=='RETURNED' and reached and 'RESULT.json' not in saved
outcome,reached,saved=execute('run_v2.py',True,False)
assert outcome=='ASSERTION' and not reached
result=dict(status='PASS',scope='actual source AST gate only; no fitting or natural EVAL',
            archived_bug_reproduced=True,uncertified_unequal_stops_before_EVAL=True,
            certified_equal_reaches_EVAL_boundary=True,certified_unequal_rejected=True,
            source_hashes={n:sha(H/n) for n in ['run.py','run_v2.py','failure_path_test.py']})
(H/'FAILURE_PATH_TEST.json').write_text(json.dumps(result,indent=2),encoding='utf8')
print(json.dumps(result))
