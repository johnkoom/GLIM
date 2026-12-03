import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import sys,importlib.util,json,math,pickle,time,hashlib
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent;B91=ROOT/'_glim_variable_binding_b91_20261004'
spec=importlib.util.spec_from_file_location('b92_frozen',B91/'core.py');old=importlib.util.module_from_spec(spec);sys.modules[spec.name]=old;spec.loader.exec_module(old)
B90=old.B90;B89=old.B89;B77=old.B77;B71=old.B71;p=old.p
def load(path):return json.loads(Path(path).read_text(encoding='utf8'))
def save(name,value):(H/name).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf8')
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def verify(second=False):
    lock=load(H/'LOCK.json');assert sha(H/'CONTRACT.md')==lock['contract_sha256']
    for e in lock['inputs']:assert sha(e['path'])==e['sha256'],e['path']
    for name,d in lock['code'].items():assert sha(H/name)==d,name
    for directory in (B91,B90,B89):
        for e in load(directory/'CLOSURE.json')['artifacts']:assert sha(e['path'])==e['sha256'],e['path']
    if second:
        for e in load(H/'COMPILER_LOCK.json')['files']:assert sha(e['path'])==e['sha256'],e['path']
def records():return load(B77/'TRAIN_RECORDS.json')
def jobs():
    programs=load(B91/'PROGRAMS.json')
    return [(prog,kind=='SWAPPED_VALUE') for kind in ('TRUE','TOKEN_PROGRAM','SWAPPED_VALUE') for prog in programs['TRUE' if kind=='SWAPPED_VALUE' else kind]]
def original(source,program_jobs):
    out=[source[j] if j<len(source) else None for j in range(8)]
    out.extend(old.execute(source,prog,swap) for prog,swap in program_jobs)
    return out
def parents():
    with (B89/'PARENTS.pkl').open('rb') as f:raw=pickle.load(f)
    parent=old.b.AggregateParent(raw,sorted(old.p.boundary_distribution()));reg=load(B71/'REGISTRY.json');fold={d:i for i,docs in enumerate(reg['parent_docs']) for d in docs};ctx,symbols=old.b.contexts('TRAIN')
    return parent,fold,ctx
def cost_parent(parent,state,mode,outputs,record,model_name='TRUE'):
    # Same frozen R and theta. The result is the actual joint target logprob,
    # normalized against all dynamic word marginals, not a selected-only score.
    model,lookup=old.b.models();D=p.boundary_distribution();none,copies=old.b.weight_parts(model,lookup,state)
    words=sorted({word for word in outputs if word is not None});base=parent.query(state,words,mode)
    masses={w:float(np.logaddexp(math.log(none)+base[w],math.log(copies[w]) if copies.get(w,0)>0 else -math.inf)) for w in words}
    rest=none*math.fsum([1.,*[-math.exp(base[w]) for w in words]])+math.fsum(v for w,v in copies.items() if w not in base)
    theta=load(B91/'MODEL.json')[model_name];score={w:0. for w in words}
    for value,f in zip(theta['theta'],theta['columns']):
        if outputs[f] is not None:score[outputs[f]]+=value
    terms=[math.log(rest)]+[masses[w]+score[w] for w in words];top=max(terms);z=top+math.log(math.fsum(math.exp(v-top) for v in terms))
    copyhit=copies.get(record['w'],0.);ref=float(np.logaddexp(math.log(none)+record['lp'],math.log(copyhit)+math.log(D[int(record['d'])]) if copyhit else -math.inf))
    return {'R_word_logmass':masses,'rest':rest,'logZ':z,'target_logprob':ref+score.get(record['w'],0)-z}
