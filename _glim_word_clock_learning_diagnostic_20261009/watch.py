"""Bounded one-shot registered offline check. Does not invoke natural run.py."""
import ctypes
import hashlib
import json
import os
import subprocess
import sys
import time
from ctypes import wintypes
from pathlib import Path

H=Path(__file__).resolve().parent;start=time.perf_counter()
assert os.name=='nt'
assert not (H/'DIAGNOSTIC_START.json').exists(),'OFFLINE_ATTEMPT_ALREADY_STARTED'
files=[H/name for name in ('core.py','features.py','learner.py','diagnostic.py','watch.py','CONTRACT.md')]+[H.parent/'_glim_conditional_fields_b114_20261006'/'CODEC.json']
frozen=[{'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in files]
(H/'DIAGNOSTIC_START.json').write_text(json.dumps({'input_scope':'registered synthetic learning and frozen length-shift scoring only','files':frozen,
    'child_seconds':45,'total_seconds':60,'memory_bytes':128*1024**2,'attempts':1},indent=2)+'\n',encoding='utf-8')
class Counters(ctypes.Structure):
    _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[(n,ctypes.c_size_t) for n in
      ('PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage',
       'QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage')]
kernel=ctypes.WinDLL('kernel32',use_last_error=True);psapi=ctypes.WinDLL('psapi',use_last_error=True)
kernel.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD];kernel.OpenProcess.restype=wintypes.HANDLE
kernel.CloseHandle.argtypes=[wintypes.HANDLE];kernel.CloseHandle.restype=wintypes.BOOL
psapi.GetProcessMemoryInfo.argtypes=[wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD]
psapi.GetProcessMemoryInfo.restype=wintypes.BOOL
def rss(pid):
    handle=kernel.OpenProcess(0x1000|0x10,False,pid)
    if not handle:raise ctypes.WinError(ctypes.get_last_error())
    try:
        data=Counters();data.cb=ctypes.sizeof(data)
        if not psapi.GetProcessMemoryInfo(handle,ctypes.byref(data),data.cb):raise ctypes.WinError(ctypes.get_last_error())
        return int(data.WorkingSetSize)
    finally:kernel.CloseHandle(handle)
env=dict(os.environ);env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
reason=None;peak=0;child_start=time.perf_counter()
with (H/'DIAGNOSTIC.log').open('xb') as log:
    child=subprocess.Popen([sys.executable,str(H/'diagnostic.py')],cwd=H,env=env,stdout=log,stderr=subprocess.STDOUT)
    try:
        while child.poll() is None:
            if time.perf_counter()-start>=60:reason='TOTAL_TIME_LIMIT'
            elif time.perf_counter()-child_start>=45:reason='CHILD_TIME_LIMIT'
            else:
                try:memory=rss(os.getpid())+rss(child.pid);peak=max(peak,memory)
                except OSError:
                    if child.poll() is None:reason='MEMORY_ACCOUNTING_FAILURE'
                    else:break
                if not reason and memory>128*1024**2:reason='COMBINED_WORKING_SET_LIMIT'
            if not reason and (H/'DIAGNOSTIC.log').stat().st_size>2*1024**2:reason='OUTPUT_BYTE_LIMIT'
            if reason:child.kill();break
            time.sleep(.05)
        child.wait()
    finally:
        if child.poll() is None:child.kill();child.wait()
if not reason and child.returncode:reason='IMPLEMENTATION_MISMATCH'
if not reason and sum(p.stat().st_size for p in H.rglob('*') if p.is_file())>8*1024**2:reason='ARTIFACT_BYTE_LIMIT'
if not reason and time.perf_counter()-start>=60:reason='TOTAL_TIME_LIMIT'
for entry in frozen:
    if hashlib.sha256(Path(entry['path']).read_bytes()).hexdigest()!=entry['sha256']:reason='SOURCE_CHANGED'
value={'status':'COMPLETED' if not reason else 'TERMINAL_'+reason,'reason':reason,
    'seconds_total':time.perf_counter()-start,'exit_code':child.returncode,
    'combined_peak_sampled_working_set_bytes':peak,'sample_seconds':.05,
    'natural_fits':0,'automatic_retry':False,'peak_is_sampled':True}
target=H/'DIAGNOSTIC_WATCH.json';assert not target.exists();target.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')
print(json.dumps(value))
