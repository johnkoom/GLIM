"""Syntax and source-structure checks only. Never import the prepared learner."""
import ast,json,hashlib,time
from pathlib import Path
H=Path(__file__).resolve().parent;start=time.perf_counter()
assert not (H/'STATIC_BUILD.json').exists()
modules={}
for n in ('learner.py','features.py'):
    source=(H/n).read_text(encoding='utf-8');tree=ast.parse(source,filename=n)
    compile(tree,n,'exec')
    # No top-level call expression: importing source does not execute a learner.
    assert not any(isinstance(node,ast.Expr) and isinstance(node.value,ast.Call) for node in tree.body)
    modules[n]={'functions':[node.name for node in tree.body if isinstance(node,ast.FunctionDef)],
      'classes':[node.name for node in tree.body if isinstance(node,ast.ClassDef)],
      'sha256':hashlib.sha256(source.encode('utf-8')).hexdigest()}
elapsed=time.perf_counter()-start;assert elapsed<10
out={'scope':'AST_AND_COMPILE_ONLY','modules':modules,'learner_imported':False,'fits':0,
 'runtime_rollouts':0,'scored_symbols':0,'numerical_tests':0,'seconds':elapsed,
 'unverified':['transition edit runtime','count ownership','ONE_STEP behavior','full parent adapter',
 'legal output integration','natural transfer','cost or speed advantage'],'ready_for_execution':False}
(H/'STATIC_BUILD.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(out,ensure_ascii=False))
