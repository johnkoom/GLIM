from pathlib import Path
import argparse,ctypes,hashlib,json,subprocess,sys,time
from ctypes import wintypes
H=Path(__file__).resolve().parent;ROOT=H.parent
p=argparse.ArgumentParser();p.add_argument('--approved-fit-gate',action='store_true');args=p.parse_args()
if not args.approved_fit_gate:raise SystemExit('A-only natural discovery gate requires explicit approval; no process started')
out=H
if (out/'WATCH.json').exists() or (out/'START.json').exists():raise SystemExit('Preserve previous run; no automatic retry')
files=[H/'gate.py',H/'watch.py',H/'CONTRACT.md',ROOT/'GLIM_DEFAULT_GOAL.md',ROOT/'_glim_local_case_selection_20261012'/'selection.py',ROOT/'_glim_dependency_case_selection_20261012'/'selector.py',ROOT/'_glim_causal_relation_bank_20261011'/'bank.py',ROOT/'_glim_alignment_alternatives_20261011'/'check.py',ROOT/'_glim_raw_field_constraints_20261011'/'core.py',ROOT/'_glim_conditional_fields_b114_20261006'/'CODEC.json',ROOT/'_glim_natural_transport_b71_20261003'/'TRAIN_ROWS.npz']
start={'files':{str(name):hashlib.sha256(name.read_bytes()).hexdigest() for name in files},'seconds_cap':60,'bytes_cap':256*1024**2,'artifact_cap':16*1024**2,'fit_cap':0}
with (out/'START.json').open('x',encoding='utf-8') as f:json.dump(start,f,indent=2)
class PMC(ctypes.Structure):
    _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[(x,ctypes.c_size_t) for x in ('PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage')]
get=ctypes.windll.psapi.GetProcessMemoryInfo;get.argtypes=[wintypes.HANDLE,ctypes.POINTER(PMC),wintypes.DWORD]
t=time.perf_counter();peak=0;reason=None
with (out/'RUN.log').open('xb') as log:
    child=subprocess.Popen([sys.executable,str(H/'gate.py'),'--approved-fit-gate'],stdout=log,stderr=subprocess.STDOUT)
    while child.poll() is None:
        pm=PMC();pm.cb=ctypes.sizeof(pm)
        if get(wintypes.HANDLE(int(child._handle)),ctypes.byref(pm),pm.cb):peak=max(peak,pm.PeakWorkingSetSize)
        total=sum(f.stat().st_size for f in out.iterdir() if f.is_file())
        if time.perf_counter()-t>60:reason='TIME_CAP'
        if peak>256*1024**2:reason='MEMORY_CAP'
        if total>16*1024**2 or (out/'RUN.log').stat().st_size>16*1024**2:reason='STORAGE_CAP'
        if reason:child.kill();child.wait();break
        time.sleep(.05)
total=sum(f.stat().st_size for f in out.iterdir() if f.is_file())
if total>16*1024**2 or (out/'RUN.log').stat().st_size>16*1024**2:reason='STORAGE_CAP'
result={'status':reason or ('COMPLETED' if child.returncode==0 else 'ERROR'),'exit_code':child.returncode,'seconds_wall':time.perf_counter()-t,'peak_child_working_set_bytes':peak,'artifact_bytes':total,'automatic_retry':False}
with (out/'WATCH.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps(result))


