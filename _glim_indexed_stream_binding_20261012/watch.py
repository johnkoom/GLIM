from pathlib import Path
import ctypes, hashlib, json, subprocess, sys, time
from ctypes import wintypes
H=Path(__file__).resolve().parent
class PMC(ctypes.Structure):
    _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[(x,ctypes.c_size_t) for x in ('PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage')]
get=ctypes.windll.psapi.GetProcessMemoryInfo;get.argtypes=[wintypes.HANDLE,ctypes.POINTER(PMC),wintypes.DWORD]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
inputs=[H/'CONTRACT.md',H/'stream.py',H.parent/'_glim_indexed_joint_parent_20261012'/'indexed.py',H.parent/'_glim_contiguous_relation_solver_20261011'/'contiguous.py',H.parent/'_glim_stream_quality_audit_20261011'/'audit.py',H.parent/'_glim_matched_relation_controls_20261011'/'BUNDLE.json',H.parent/'_glim_matched_relation_controls_20261011'/'controls.py',H/'check.py',H/'watch.py',H.parent/'_glim_relation_stream_driver_20261011'/'driver.py',H.parent/'_glim_document_excluded_parent_20261011'/'excluded.py',H.parent/'_glim_fixed_output_adapter_roundoff_20261011'/'fixed.py',H.parent/'_glim_joint_relation_cell_kernel_20261011'/'kernel.py',H.parent/'_glim_joint_relation_certified_solver_20261011'/'solver.py',H.parent/'_glim_joint_relation_learning_core_20261011'/'learning.py',H.parent/'_glim_bounded_partition_b111_20261006'/'core.py',H.parent/'_glim_conditional_fields_b114_20261006'/'CODEC.json']
start={'files':{str(p):sha(p) for p in inputs},'seconds_cap':30,'bytes_cap':256*1024**2,'fit_cap':5}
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








