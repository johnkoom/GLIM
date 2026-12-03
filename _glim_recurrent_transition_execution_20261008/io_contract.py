"""Frozen-source and single-run I/O. No training or corpus access on import."""
import json,hashlib
from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=H.parent
SCOPE='ONE_RECURRENT_TRANSITION_DEVELOPMENT_RUN_270S_512MIB'
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def folder_bytes():return sum(p.stat().st_size for p in H.iterdir() if p.is_file())
def save(n,v):
    p=H/n;assert not p.exists(),str(p)
    data=(json.dumps(v,ensure_ascii=False,separators=(',',':'))+'\n').encode('utf-8')
    assert len(data)+folder_bytes()<=64*1024**2,'FOLDER_BYTE_CAP'
    p.write_bytes(data)
def verify():
    assert (H/'AUTHORIZATION.json').exists(),'No authorization for this new run'
    assert load(H/'AUTHORIZATION.json')['scope']==SCOPE
    for e in load(H/'LOCK.json')['files']:assert sha(e['path'])==e['sha256'],e['path']
def freeze(name,names):save(name,{'files':{n:sha(H/n) for n in names}})
def verify_freeze(name):
    for n,s in load(H/name)['files'].items():assert sha(H/n)==s,n
