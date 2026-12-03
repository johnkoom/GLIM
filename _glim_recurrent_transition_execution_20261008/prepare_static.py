"""Preparation only: parse/compile source bytes and hash dependencies; no imports/fits/NPZ reads."""
import ast,json,hashlib,time,sys
from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=H.parent;start=time.perf_counter()
files=set(H.glob('*.py'));todo=list(files);parsed=[];references=set();missing=[]
def path_value(node,home,env=None):
    env=env or {}
    if isinstance(node,ast.Name):return env.get(node.id,ROOT if node.id=='ROOT' else home if node.id=='H' else None)
    if isinstance(node,ast.Attribute) and node.attr=='ROOT':return ROOT
    if isinstance(node,ast.Constant) and isinstance(node.value,str):return node.value
    if isinstance(node,ast.BinOp) and isinstance(node.op,ast.Div):
        a,b=path_value(node.left,home,env),path_value(node.right,home,env)
        if isinstance(a,Path) and isinstance(b,str):return a/b
    return None
while todo:
    p=todo.pop();source=p.read_text(encoding='utf-8-sig');tree=ast.parse(source,filename=str(p));compile(tree,str(p),'exec')
    parsed.append(str(p))
    env={}
    for statement in tree.body:
        if isinstance(statement,ast.Assign):
            v=path_value(statement.value,p.parent,env)
            if v is not None:
                for target in statement.targets:
                    if isinstance(target,ast.Name):env[target.id]=v
    for node in ast.walk(tree):
        if not isinstance(node,ast.BinOp):continue
        val=path_value(node,p.parent,env)
        if not isinstance(val,Path) or not val.is_file():continue
        references.add(val)
        if val.suffix=='.py' and val not in files:files.add(val);todo.append(val)
# Some imported modules set a directory alias before loading files. Seal whole
# immediate dependency directories' existing source/metadata, plus named raw inputs.
for parent in {p.parent for p in files if p.parent not in (H,ROOT)}:
    for p in parent.iterdir():
        if p.is_file() and p.suffix in ('.py','.json'):references.add(p)
for rel in ('GLIM_DEFAULT_GOAL.md','_glim_natural_transport_b71_20261003/TRAIN_ROWS.npz',
 '_glim_parent_excluded_credit_b128_20261007/CREDIT_PRIORS.npz',
 '_glim_joint_role_stage_b135_20261007/PREDICTIONS.npz',
 '_glim_conditional_fields_b114_20261006/PARENT.json',
 'GLIM4_P_CONTINUOUS_SEARCH_CYCLE15_PROGRAM_SEARCH_REDUCTION_2026-08-29.md'):
    p=ROOT/rel;assert p.is_file(),p;references.add(p)
references.add(H/'CONTRACT.md')
entries=[{'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size}
 for p in sorted(files|references)]
output={'verdict':'STATIC_SOURCE_BUILD_ONLY','dynamic_imports':0,'learner_executions':0,'corpus_parses':0,
 'parsed_sources':parsed,'dependency_capture':'Literal ROOT/H paths recursively; immediate dependency source/JSON overcapture',
 'files':entries,'seconds':time.perf_counter()-start}
target=H/(sys.argv[1] if len(sys.argv)>1 else 'STATIC_BUILD.json');assert not target.exists();target.write_text(json.dumps(output,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'sources':len(parsed),'hashed_files':len(entries),'seconds':output['seconds']}))
