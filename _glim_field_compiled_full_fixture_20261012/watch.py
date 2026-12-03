"""One-shot Windows supervisor: CPU, elapsed time, memory and artifact caps."""
import ctypes
import ctypes.wintypes as w
import hashlib,json,subprocess,sys,time
from pathlib import Path

HERE=Path(__file__).resolve().parent
SCOPE='ONE_COMPILED_FULL_RUNNER_FIXTURE_30S_128MIB'
SECONDS=30.;MEMORY_BYTES=128*1024**2;FIT_SECONDS=10.;ARTIFACT_BYTES=16*1024**2
CHILD_ARGS=[]
FILES=('CODEC_INPUT.json', 'CONTRACT.md', 'REFERENCE.json', 'check.py', 'compiled_credit.py', 'excluded.py', 'fast_fit.py', 'fixed_fast.py', 'fixed_read.py', 'jamo_fast.py', 'jamo_reference.py', 'jamo_training.py', 'learner.py', 'natural_inputs.py', 'parent_source.py', 'routes.py', 'run.py', 'structure_controls.py', 'training.py', 'watch.py')

class Memory(ctypes.Structure):
    _fields_=[('cb',w.DWORD),('faults',w.DWORD)]+[(n,ctypes.c_size_t) for n in
        ('peak','working','pool_peak','pool','nonpool_peak','nonpool','pagefile','peak_pagefile')]

def cpu_seconds(handle,query):
    values=[w.FILETIME() for _ in range(4)]
    if not query(handle,*(ctypes.byref(v) for v in values)):raise RuntimeError('CPU_MONITOR_ERROR')
    return sum((v.dwHighDateTime<<32)+v.dwLowDateTime for v in values[2:])/1e7

def main():
    auth=json.loads((HERE/'AUTHORIZATION.json').read_text(encoding='utf-8'))
    if auth.get('scope')!=SCOPE or auth.get('authorized') is not True:raise RuntimeError('NOT_AUTHORIZED')
    for name in FILES:
        if hashlib.sha256((HERE/name).read_bytes()).hexdigest()!=auth['sha256'].get(name):raise RuntimeError('SOURCE_HASH_MISMATCH')
    with (HERE/'START.json').open('x',encoding='utf-8') as stream:json.dump(auth,stream,indent=2)
    memory_query=ctypes.WinDLL('psapi').GetProcessMemoryInfo
    memory_query.argtypes=[w.HANDLE,ctypes.POINTER(Memory),w.DWORD];memory_query.restype=w.BOOL
    cpu_query=ctypes.WinDLL('kernel32').GetProcessTimes
    cpu_query.argtypes=[w.HANDLE]+[ctypes.POINTER(w.FILETIME)]*4;cpu_query.restype=w.BOOL
    begun=time.monotonic();peak=0;cpu=0.;status='COMPLETED';phase=None
    with (HERE/'stdout.txt').open('x',encoding='utf-8') as out,(HERE/'stderr.txt').open('x',encoding='utf-8') as err:
        child=subprocess.Popen([sys.executable,str(HERE/'check.py'),*CHILD_ARGS],stdout=out,stderr=err)
        handle=w.HANDLE(int(child._handle))
        try:
            while child.poll() is None:
                mem=Memory();mem.cb=ctypes.sizeof(mem)
                if not memory_query(handle,ctypes.byref(mem),mem.cb):status='MEMORY_MONITOR_ERROR';break
                peak=max(peak,mem.peak,mem.peak_pagefile)
                cpu=cpu_seconds(handle,cpu_query)
                now=time.monotonic()
                try:phase=json.loads((HERE/'PHASE.json').read_text(encoding='utf-8'))
                except (FileNotFoundError,json.JSONDecodeError):pass
                if now-begun>=SECONDS:status='TIME_LIMIT'
                elif cpu>=SECONDS:status='CPU_LIMIT'
                elif peak>MEMORY_BYTES:status='MEMORY_LIMIT'
                elif phase and phase['name'].startswith('fit_') and now-phase['started_monotonic']>=FIT_SECONDS:status='FIT_TIME_LIMIT'
                elif sum(p.stat().st_size for p in HERE.iterdir() if p.is_file())>ARTIFACT_BYTES:status='ARTIFACT_LIMIT'
                if status!='COMPLETED':break
                time.sleep(.05)
        except Exception as error:
            status=type(error).__name__+':'+str(error)
        finally:
            if child.poll() is None:child.kill()
            code=child.wait()
        cpu=cpu_seconds(handle,cpu_query)
        mem=Memory();mem.cb=ctypes.sizeof(mem)
        if memory_query(handle,ctypes.byref(mem),mem.cb):peak=max(peak,mem.peak,mem.peak_pagefile)
    if code and status=='COMPLETED':status='ERROR'
    if status=='COMPLETED' and not (HERE/'RESULT.json').exists():status='RESULT_MISSING'
    if time.monotonic()-begun>=SECONDS:status='TIME_LIMIT'
    if cpu>=SECONDS:status='CPU_LIMIT'
    if peak>MEMORY_BYTES:status='MEMORY_LIMIT'
    if sum(p.stat().st_size for p in HERE.iterdir() if p.is_file())>ARTIFACT_BYTES:status='ARTIFACT_LIMIT'
    unchanged=all(hashlib.sha256((HERE/n).read_bytes()).hexdigest()==auth['sha256'][n] for n in FILES)
    if not unchanged:status='SOURCE_HASH_MISMATCH'
    report={'status':status,'exit_code':code,'wall_seconds':time.monotonic()-begun,
            'child_cpu_seconds':cpu,'peak_measured_bytes':peak,'last_phase':phase,
            'source_hashes_unchanged':unchanged,'automatic_retry':False}
    with (HERE/'WATCH.json').open('x',encoding='utf-8') as stream:json.dump(report,stream,indent=2)
    print(json.dumps(report))

if __name__=='__main__':main()
