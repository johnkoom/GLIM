from pathlib import Path
import argparse,ctypes,hashlib,json,subprocess,sys,time
from ctypes import wintypes
H=Path(__file__).resolve().parent;ROOT=H.parent
p=argparse.ArgumentParser();p.add_argument('--approved-development',action='store_true');args=p.parse_args()
if not args.approved_development:raise SystemExit('Separate user approval required for DEVELOPMENT_CONTRACT.md; no process started')
out=ROOT/'_glim_indexed_relations_natural_development_20261012_encoding_repair'
if out.exists():raise SystemExit('Output already exists; preserve previous run, no automatic retry')
out.mkdir()
files=list(json.loads((H/'START.json').read_text(encoding='utf-8-sig'))['files'])
files += [str(H/'DEVELOPMENT_CONTRACT.md'),str(H/'development_watch_encoding_repair.py'),str(H/'development_run.py'),str(ROOT/'_glim_full_stream_runner_20261011'/'run_development.py'),str(ROOT/'GLIM_DEFAULT_GOAL.md'),str(ROOT/'_glim_natural_transport_b71_20261003'/'TRAIN_ROWS.npz')]
start={'files':{name:hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in files},'seconds_cap':598,'bytes_cap':512*1024**2,'artifact_cap':64*1024**2,'log_cap':8*1024**2,'fit_cap':5,'mode':'development'}
with (out/'START.json').open('x') as f:json.dump(start,f,indent=2)
class PMC(ctypes.Structure):
    _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[(x,ctypes.c_size_t) for x in ('PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage')]
get=ctypes.windll.psapi.GetProcessMemoryInfo;get.argtypes=[wintypes.HANDLE,ctypes.POINTER(PMC),wintypes.DWORD]
t=time.perf_counter();peak=0;reason=None
with (out/'RUN.log').open('xb') as log:
    child=subprocess.Popen([sys.executable,str(H/'development_run.py'),'--output',str(out),'--approved-development'],stdout=log,stderr=subprocess.STDOUT)
    while child.poll() is None:
        pm=PMC();pm.cb=ctypes.sizeof(pm)
        if get(wintypes.HANDLE(int(child._handle)),ctypes.byref(pm),pm.cb):peak=max(peak,pm.PeakWorkingSetSize)
        total=sum(f.stat().st_size for f in out.iterdir() if f.is_file())
        if time.perf_counter()-t>598:reason='TIME_CAP'
        if peak>512*1024**2:reason='MEMORY_CAP'
        if total>64*1024**2 or (out/'RUN.log').stat().st_size>8*1024**2:reason='STORAGE_CAP'
        if reason:child.kill();child.wait();break
        time.sleep(.05)
total=sum(f.stat().st_size for f in out.iterdir() if f.is_file())
if total>64*1024**2 or (out/'RUN.log').stat().st_size>8*1024**2:reason='STORAGE_CAP'
result={'status':reason or ('COMPLETED' if child.returncode==0 else 'ERROR'),'exit_code':child.returncode,'seconds_wall':time.perf_counter()-t,'peak_child_working_set_bytes':peak,'artifact_bytes':total,'automatic_retry':False}
with (out/'WATCH.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps(result))


