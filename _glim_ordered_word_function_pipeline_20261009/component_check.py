"""One registered offline component check. No corpus I/O or learner fits."""
import json
import hashlib
import time
from pathlib import Path
from independent_core_checks import checks
from independent_output_checks import check
from phase_guard import Guard
from provenance import enforce
from types import SimpleNamespace

H=Path(__file__).resolve().parent

class MemoryIO:
    def __init__(self):self.files={}
    def save(self,name,value):
        assert name not in self.files
        self.files[name]=json.dumps(value,sort_keys=True).encode('utf-8')
    def sha(self,name):return hashlib.sha256(self.files[name]).hexdigest()
    def freeze(self,name,names):
        self.save(name,{'files':{n:self.sha(n) for n in names}})
    def verify_freeze(self,name):
        for n,digest in json.loads(self.files[name])['files'].items():assert self.sha(n)==digest

def rejects(action):
    try:action()
    except AssertionError:return True
    raise AssertionError('INVALID_TRANSITION_WAS_ACCEPTED')

def lifecycle_check():
    io=MemoryIO();guard=Guard(io);rejected=0
    rejected+=rejects(lambda:guard.open('B'))
    guard.open('PROP');guard.permit_documents('PROP');io.save('proposal',{'frozen':1})
    guard.freeze('PROPOSAL',['proposal'])
    rejected+=rejects(lambda:guard.open('A'))
    guard.open('CONF');io.save('confirm',{'accepted':False});guard.freeze('CONFIRMATION',['confirm'])
    guard.open('A');io.save('model',{'coefficients_frozen':True});guard.freeze('MODEL',['model'])
    original=io.files['proposal'];io.files['proposal']=b'changed after freeze'
    rejected+=rejects(lambda:guard.open('B'))
    # Restoring the fixture is an in-memory negative-control reset, no training.
    io.files['proposal']=original;guard.open('B');guard.permit_documents('B');guard.finish()
    prop=(0,9,13,24,28,32);conf=(38,49,53,69,80,84,88);all_a=tuple(sorted(prop+conf))
    context=SimpleNamespace(chain=SimpleNamespace(B={101,102}))
    for train,target,phase in ((prop,prop,'PROP'),(prop,conf,'CONF'),(all_a,all_a,'A'),(all_a,(101,102),'B')):
        enforce(train,target,phase,context)
    rejected+=rejects(lambda:enforce(all_a,conf,'CONF',context))
    rejected+=rejects(lambda:enforce(prop,(101,102),'B',context))
    rejected+=rejects(lambda:enforce(prop,conf[:-1],'CONF',context))
    return {'normal_lifecycle':guard.phase,'rejected_misuse_cases':rejected,
            'frozen_artifact_mutation_rejected':True,'natural_text_read':False,
            'arbitrary_code_security_boundary':False}

def main():
    start=time.perf_counter();core=checks();output=check();lifecycle=lifecycle_check()
    value={'verdict':'PASS_OFFLINE_COMPONENT_ALGEBRA_AND_PHASE_GUARDS',
        'core':core,'output':output,'lifecycle':lifecycle,'seconds_child_internal':time.perf_counter()-start,
        'learner_fits':0,'optimizer_fits':0,'corpus_parses':0,'parent_parameter_parses':0,
        'natural_quality_proved':False,'whole_goal_achieved':False}
    path=H/'COMPONENT_RESULT.json';assert not path.exists()
    encoded=(json.dumps(value,indent=2)+'\n').encode('utf-8');assert len(encoded)<=32768
    path.write_bytes(encoded)
    print(json.dumps(value))

if __name__=='__main__':main()
