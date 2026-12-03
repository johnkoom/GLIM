"""Parse/compile corrected sources without import, fitting, or evaluation."""
import ast,json,hashlib,time
from pathlib import Path
H=Path(__file__).resolve().parent;start=time.perf_counter()
assert not (H/'STATIC_BUILD_REPAIR.json').exists()
old=json.loads((H/'STATIC_BUILD.json').read_text(encoding='utf-8'))
files={}
for n in ('learner.py','features.py'):
    source=(H/n).read_text(encoding='utf-8');tree=ast.parse(source,n);compile(tree,n,'exec')
    assert not any(isinstance(node,ast.Expr) and isinstance(node.value,ast.Call) for node in tree.body)
    files[n]=hashlib.sha256(source.encode('utf-8')).hexdigest()
elapsed=time.perf_counter()-start;assert old['seconds']+elapsed<10
out={'scope':'STATIC_ONE_STEP_COMPARISON_REPAIR','current_source_sha256':files,
 'source_correction':'ONE_STEP new emission state uses a dummy outgoing tree, not unexecuted cloned guards',
 'seconds':elapsed,'cumulative_static_seconds':old['seconds']+elapsed,
 'learner_imported':False,'fits':0,'scored_symbols':0,'runtime_validated':False,'ready_for_execution':False}
(H/'STATIC_BUILD_REPAIR.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(out,ensure_ascii=False))
