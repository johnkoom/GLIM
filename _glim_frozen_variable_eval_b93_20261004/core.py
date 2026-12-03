import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import sys,json,math,hashlib,pickle,time
from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=H.parent;B92=ROOT/'_glim_program_compile_b92_20261004'
sys.path.insert(0,str(B92))
import base_v2 as frozen
import compiler
import numpy as np
from threadpoolctl import threadpool_info
old=frozen.old;B91=frozen.B91;B90=frozen.B90;B89=frozen.B89;B77=frozen.B77;B71=frozen.B71;p=frozen.p
def load(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def save(name,value):(H/name).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf8')
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def verify():
    lock=load(H/'LOCK.json');assert sha(H/'CONTRACT.md')==lock['contract_sha256']
    for e in lock['inputs']:assert sha(e['path'])==e['sha256'],e['path']
    for name,d in lock['code'].items():assert sha(H/name)==d,name
    for folder in (B91,B92):
        for e in load(folder/'CLOSURE.json')['artifacts']:assert sha(e['path'])==e['sha256'],e['path']
    for name,d in load(B91/'TRAIN_FREEZE.json')['files'].items():assert sha(B91/name)==d,name
    assert all(t['num_threads']==1 for t in threadpool_info()),threadpool_info()
def parts():
    programs=load(B91/'PROGRAMS.json');models=load(B91/'MODEL.json');discovery=load(B91/'DISCOVERY.json')
    words=load(B91/'PAIR_WORDS.json');ids={w:i+1 for i,w in enumerate(words)}
    with np.load(B91/'PAIR_CODES.npz') as f:radix=int(f['radix']);pairs=set(map(int,f['codes']))
    known=set(load(B77/'TRAIN_WORDS.json'))
    return programs,models,discovery,ids,radix,pairs,known
class Adapter:
    def __init__(self):
        jobs=frozen.jobs();self.engine=compiler.Engine('NATIVE',jobs)
        self.offset={(tuple(prog),swap):i+8 for i,(prog,swap) in enumerate(jobs)}
        self.previous=None;self.outputs=None;self.batch_generations=0;self.calls=0
    def __call__(self,sources,prog,swap=False):
        key=tuple(sources);self.calls+=1
        if key!=self.previous:
            self.outputs=self.engine.execute(sources);self.previous=key;self.batch_generations+=1
        return self.outputs[self.offset[(tuple(prog),swap)]]
