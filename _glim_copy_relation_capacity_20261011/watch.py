from pathlib import Path
import ctypes, hashlib, json, subprocess, sys, time
from ctypes import wintypes
H=Path(__file__).resolve().parent
class PMC(ctypes.Structure):
    _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[(x,ctypes.c_size_t) for x in ('PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage')]
get=ctypes.windll.psapi.GetProcessMemoryInfo;get.argtypes=[wintypes.HANDLE,ctypes.POINTER(PMC),wintypes.DWORD]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
inputs=[H/'CONTRACT.md',H/'check.py',H/'watch.py',H.parent/'_glim_field_transport_kernel_20261011'/'transport.py',H.parent/'_glim_conditional_fields_b114_20261006'/'CODEC.json',H.parent/'_glim_word_clock_learning_diagnostic_20261009'/'TRAIN_ROWS.json',H.parent/'_glim_word_clock_learning_diagnostic_20261009'/'FROZEN_MODELS.json',H.parent/'_glim_cross_local_response_learning_20261011'/'POSITIVE_ROWS.json']
start={'files':{str(p):sha(p) for p in inputs},'seconds_cap':20,'bytes_cap':128*1024**2,'fit_cap':0}
with (H/'START.json').open('x') as f:json.dump(start,f,indent=2)
t=time.perf_counter();peak=0;reason=None
with (H/'RUN.log').open('xb') as log:
    child=subprocess.Popen([sys.executable,str(H/'check.py')],stdout=log,stderr=subprocess.STDOUT)
    while child.poll() is None:
        pm=PMC();pm.cb=ctypes.sizeof(pm)
        if get(wintypes.HANDLE(int(child._handle)),ctypes.byref(pm),pm.cb):peak=max(peak,pm.PeakWorkingSetSize)
        if time.perf_counter()-t>20:reason='TIME_CAP'
        if peak>128*1024**2:reason='MEMORY_CAP'
        if reason:child.kill();child.wait();break
        time.sleep(.01)
result={'status':reason or ('COMPLETED' if child.returncode==0 else 'ERROR'),'exit_code':child.returncode,'seconds_wall':time.perf_counter()-t,'peak_child_working_set_bytes':peak,'automatic_retry':False}
with (H/'WATCH.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps(result))

