"""Authorization-gated one-shot Windows resource supervisor."""
import ctypes
import ctypes.wintypes as w
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
FILES=('learner.py', 'routes.py', 'fixed_read.py', 'training.py', 'natural_inputs.py', 'structure_controls.py', 'jamo_reference.py', 'excluded.py', 'parent_source.py', 'check.py', 'watch.py', 'CONTRACT.md', 'CODEC_INPUT.json')
class Memory(ctypes.Structure):
    _fields_=[('cb',w.DWORD),('faults',w.DWORD)]+[(name,ctypes.c_size_t) for name in
        ('peak','working','pool_peak','pool','nonpool_peak','nonpool','pagefile','peak_pagefile')]

def main():
    authorization=json.loads((HERE/'AUTHORIZATION.json').read_text(encoding='utf-8'))
    if authorization.get('scope')!='ONE_FIELD_INPUT_STRUCTURE_10S_128MIB' or authorization.get('authorized') is not True:
        raise RuntimeError('NOT_AUTHORIZED')
    for name in FILES:
        actual=hashlib.sha256((HERE/name).read_bytes()).hexdigest()
        if authorization['sha256'].get(name)!=actual: raise RuntimeError('HASH_MISMATCH')
    if (HERE/'START.json').exists(): raise RuntimeError('ONE_SHOT_CONSUMED')
    start=time.monotonic();peak=0;status='COMPLETED'
    (HERE/'START.json').write_text(json.dumps(authorization,indent=2),encoding='utf-8')
    query=ctypes.WinDLL('psapi').GetProcessMemoryInfo
    query.argtypes=[w.HANDLE,ctypes.POINTER(Memory),w.DWORD];query.restype=w.BOOL
    with (HERE/'stdout.txt').open('w',encoding='utf-8') as out,(HERE/'stderr.txt').open('w',encoding='utf-8') as err:
        child=subprocess.Popen([sys.executable,str(HERE/'check.py')],stdout=out,stderr=err)
        try:
            while child.poll() is None:
                mem=Memory();mem.cb=ctypes.sizeof(mem)
                if query(w.HANDLE(int(child._handle)),ctypes.byref(mem),mem.cb): peak=max(peak,mem.peak,mem.peak_pagefile)
                else: status='MEMORY_MONITOR_ERROR'
                if peak>128*1024**2: status='MEMORY_LIMIT'
                if time.monotonic()-start>=10: status='TIME_LIMIT'
                if sum(p.stat().st_size for p in HERE.iterdir() if p.is_file())>1024**2: status='ARTIFACT_LIMIT'
                if status!='COMPLETED': break
                time.sleep(0.02)
        finally:
            if child.poll() is None: child.kill()
            code=child.wait()
        if time.monotonic()-start>=10: status='TIME_LIMIT'
        mem=Memory();mem.cb=ctypes.sizeof(mem)
        if query(w.HANDLE(int(child._handle)),ctypes.byref(mem),mem.cb):
            peak=max(peak,mem.peak,mem.peak_pagefile)
        if peak>128*1024**2: status='MEMORY_LIMIT'
        if sum(p.stat().st_size for p in HERE.iterdir() if p.is_file())>1024**2: status='ARTIFACT_LIMIT'
    if code and status=='COMPLETED': status='ERROR'
    if status=='COMPLETED' and not (HERE/'RESULT.json').exists(): status='RESULT_MISSING'
    hashes_unchanged=all(hashlib.sha256((HERE/n).read_bytes()).hexdigest()==authorization['sha256'][n] for n in FILES)
    if not hashes_unchanged: status='HASH_MISMATCH'
    report={'status':status,'exit_code':code,'wall_seconds':time.monotonic()-start,'peak_measured_bytes':peak,
            'source_hashes_unchanged':hashes_unchanged,'automatic_retry':False}
    (HERE/'WATCH.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report))

if __name__=='__main__': main()
