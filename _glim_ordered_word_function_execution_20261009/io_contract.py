"""Prepared single natural-run I/O. No authorization is issued by this file."""
import hashlib
import json
from pathlib import Path

H=Path(__file__).resolve().parent;ROOT=H.parent
SCOPE='ONE_ORDERED_WORD_FUNCTION_DEVELOPMENT_RUN'
FOLDER_CAP=64*1024**2
WRITER_CAP=FOLDER_CAP-65536  # Reserve terminal watchdog/decision-report space.
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def folder_bytes():return sum(p.stat().st_size for p in H.iterdir() if p.is_file())

def verify():
    auth=H/'AUTHORIZATION.json';lock=H/'LOCK.json'
    assert auth.is_file() and lock.is_file(),'NEW_NATURAL_AUTHORIZATION_AND_LOCK_REQUIRED'
    grant=load(auth)
    assert grant['scope']==SCOPE and grant['one_attempt'] is True
    assert grant['contract_sha256']==sha(H/'CONTRACT.json')
    assert grant['lock_sha256']==sha(lock)
    assert sha(ROOT/'GLIM_DEFAULT_GOAL.md')=='827ac251b17928ec14df16370f4fb75c34bd30ac83432fe45ca8def35499c221'
    for entry in load(lock)['files']:
        assert sha(entry['path'])==entry['sha256'],entry['path']

def claim_phase(phase):
    assert phase in ('run','audit')
    # Exclusive write: even a direct invocation cannot silently repeat a phase.
    save(phase.upper()+'_CHILD_START.json',{'phase':phase,'attempt':1,'scope':SCOPE})

def save(name,value):
    path=H/name;assert path.parent==H and not path.exists(),str(path)
    data=(json.dumps(value,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n').encode('utf-8')
    cap=FOLDER_CAP if name in ('WATCH.json','FINAL_STATUS.json') else WRITER_CAP
    assert folder_bytes()+len(data)<=cap,'FOLDER_BYTE_CAP'
    path.write_bytes(data)

def save_npz(name,**arrays):
    import numpy as np
    path=H/name;assert path.parent==H and not path.exists(),str(path)
    # Uncompressed payload is an upper bound for the compressed bulk arrays;
    # reserve another MiB for the NPZ header/container overhead.
    estimate=sum(a.nbytes for a in arrays.values())+1024**2
    assert folder_bytes()+estimate<=WRITER_CAP,'FOLDER_BYTE_CAP'
    with path.open('xb') as file:np.savez_compressed(file,**arrays)
    assert folder_bytes()<=WRITER_CAP,'FOLDER_BYTE_CAP'

def freeze(name,names):
    save(name,{'files':{n:sha(H/n) for n in names}})

def verify_freeze(name):
    for artifact,digest in load(H/name)['files'].items():
        assert sha(H/artifact)==digest,'FROZEN_ARTIFACT_CHANGED: '+artifact
