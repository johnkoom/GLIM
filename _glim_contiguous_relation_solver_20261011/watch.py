from pathlib import Path
import ctypes, hashlib, json, subprocess, sys, time
from ctypes import wintypes
H=Path(__file__).resolve().parent
class PMC(ctypes.Structure):
    _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[(x,ctypes.c_size_t) for x in ('PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage')]
get=ctypes.windll.psapi.GetProcessMemoryInfo;get.argtypes=[wintypes.HANDLE,ctypes.POINTER(PMC),wintypes.DWORD]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
inputs=[H/'CONTRACT.md',H/'contiguous.py',H.parent/'_glim_joint_relation_certified_solver_20261011'/'solver.py',H/'check.py',H/'watch.py',H.parent/'_glim_joint_relation_learning_core_20261011'/'learning.py',H.parent/'_glim_joint_relation_learning_core_20261011'/'check.py',H.parent/'_glim_joint_relation_cell_kernel_20261011'/'kernel.py',H.parent/'_glim_frozen_joint_parent_adapter_20261011'/'adapter.py',H.parent/'_glim_causal_relation_bank_20261011'/'bank.py',H.parent/'_glim_raw_field_constraints_20261011'/'core.py',H.parent/'_glim_bounded_partition_b111_20261006'/'core.py',H.parent/'_glim_conditional_fields_b114_20261006'/'CODEC.json',H.parent/'_glim_conditional_fields_b114_20261006'/'PARENT.json',H.parent/'_glim_conditional_fields_b114_20261006'/'MODEL_FREEZE.json']
start={'files':{str(p):sha(p) for p in inputs},'seconds_cap':30,'bytes_cap':256*1024**2,'fit_cap':2}
with (H/'START.json').open('x') as f:json.dump(start,f,indent=2)
t=time.perf_counter();peak=0;reason=None
with (H/'RUN.log').open('xb') as log:
    child=subprocess.Popen([sys.executable,str(H/'check.py')],stdout=log,stderr=subprocess.STDOUT)
    while child.poll() is None:
        pm=PMC();pm.cb=ctypes.sizeof(pm)
        if get(wintypes.HANDLE(int(child._handle)),ctypes.byref(pm),pm.cb):peak=max(peak,pm.PeakWorkingSetSize)
        if time.perf_counter()-t>30:reason='TIME_CAP'
        if peak>256*1024**2:reason='MEMORY_CAP'
        if reason:child.kill();child.wait();break
        time.sleep(.01)
result={'status':reason or ('COMPLETED' if child.returncode==0 else 'ERROR'),'exit_code':child.returncode,'seconds_wall':time.perf_counter()-t,'peak_child_working_set_bytes':peak,'automatic_retry':False}
with (H/'WATCH.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps(result))




