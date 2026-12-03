import ctypes,hashlib,json,os,subprocess,sys,time
from ctypes import wintypes
from pathlib import Path
H=Path(__file__).resolve().parent
start=time.perf_counter()
assert os.name=='nt' and not (H/'START.json').exists()
old=H.parent/'_glim_word_clock_learning_diagnostic_20261009'
candidate=H.parent/'_glim_factored_relation_register_candidate_20261009'
for directory in (old,candidate):
    closure=json.loads((directory/'CLOSURE.json').read_text(encoding='utf-8-sig'))
    for record in closure['files']:
        path=Path(record['path'])
        assert hashlib.sha256(path.read_bytes()).hexdigest()==record['sha256'],str(path)
inputs=[H.parent/'_glim_register_support_certificate_20261011'/'WATCH.json',H.parent/'_glim_register_support_certificate_20261011'/'COMPONENT_AUDIT.json',H.parent/'_glim_register_support_certificate_20261011'/'diagnostic.py',H.parent/'_glim_register_support_certificate_20261011'/'CONTRACT.md',H.parent/'_glim_register_support_certificate_20261011'/'PROOF.md',H.parent/'GLIM_DEFAULT_GOAL.md',H.parent/'_glim_conditional_fields_b114_20261006'/'CODEC.json']
inputs.extend(old/name for name in ('TRAIN_ROWS.json','FROZEN_MODELS.json','FREEZE.json','RESULT.json','diagnostic.py','CLOSURE.json'))
inputs.extend(H.parent/'_glim_factored_register_diagnostic_20261009'/name for name in ('diagnostic.py','CONTRACT.md'))
files=[p for p in H.iterdir() if p.is_file()]+inputs
frozen=[{'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in files]
with (H/'START.json').open('x',encoding='utf-8') as f:
    json.dump({'input_scope':'exposed synthetic component and fixed-parent support certificate',
        'files':frozen,'child_seconds':10,'total_seconds':15,'memory_bytes':128*1024**2,
        'log_bytes':1024**2,'artifact_bytes':8*1024**2,'attempts':1},f,indent=2)
class Counters(ctypes.Structure):
    _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[(n,ctypes.c_size_t) for n in
      ('PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage',
       'QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage')]
kernel=ctypes.WinDLL('kernel32',use_last_error=True)
psapi=ctypes.WinDLL('psapi',use_last_error=True)
kernel.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD]
kernel.OpenProcess.restype=wintypes.HANDLE
kernel.CloseHandle.argtypes=[wintypes.HANDLE]
kernel.CloseHandle.restype=wintypes.BOOL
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
env=dict(os.environ)
env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
reason=None;peak=0;child=None;error=None;child_seconds=None
try:
    with (H/'DIAGNOSTIC.log').open('xb') as log:
        child_start=time.perf_counter()
        child=subprocess.Popen([sys.executable,str(H/'diagnostic.py')],cwd=H,env=env,stdout=log,stderr=subprocess.STDOUT)
        while child.poll() is None:
            if time.perf_counter()-start>=15:reason='TOTAL_TIME_LIMIT'
            elif time.perf_counter()-child_start>=10:reason='CHILD_TIME_LIMIT'
            else:
                try:memory=rss(os.getpid())+rss(child.pid);peak=max(peak,memory)
                except OSError:
                    if child.poll() is None:reason='MEMORY_ACCOUNTING_FAILURE'
                    else:break
                if not reason and memory>128*1024**2:reason='COMBINED_WORKING_SET_LIMIT'
            if not reason and (H/'DIAGNOSTIC.log').stat().st_size>1024**2:reason='OUTPUT_BYTE_LIMIT'
            if not reason and sum(p.stat().st_size for p in H.rglob('*') if p.is_file())>8*1024**2:reason='ARTIFACT_BYTE_LIMIT'
            if reason:child.kill();break
            time.sleep(.05)
        child.wait();child_seconds=time.perf_counter()-child_start
        if not reason and child_seconds>10:reason='CHILD_TIME_LIMIT'
except BaseException as exc:
    reason=reason or 'WATCH_EXCEPTION';error=type(exc).__name__+': '+str(exc)
finally:
    if child is not None and child.poll() is None:child.kill();child.wait()
if not reason and (child is None or child.returncode):reason='IMPLEMENTATION_MISMATCH'
if not reason and (H/'DIAGNOSTIC.log').stat().st_size>1024**2:reason='OUTPUT_BYTE_LIMIT'
if not reason and sum(p.stat().st_size for p in H.rglob('*') if p.is_file())>8*1024**2:reason='ARTIFACT_BYTE_LIMIT'
for entry in frozen:
    if hashlib.sha256(Path(entry['path']).read_bytes()).hexdigest()!=entry['sha256']:reason='SOURCE_CHANGED'
if not reason and time.perf_counter()-start>15:reason='TOTAL_TIME_LIMIT'
previous=json.loads((H.parent/'_glim_register_support_certificate_20261011'/'WATCH.json').read_text(encoding='utf-8'))
cumulative=previous['seconds_total']+time.perf_counter()-start
combined_bytes=sum(p.stat().st_size for folder in (H,H.parent/'_glim_register_support_certificate_20261011') for p in folder.rglob('*') if p.is_file())
if not reason and cumulative>20:reason='CUMULATIVE_TIME_LIMIT'
if not reason and combined_bytes>8*1024**2:reason='CUMULATIVE_ARTIFACT_LIMIT'
value={'seconds_cumulative':cumulative,'combined_artifact_bytes_before_watch':combined_bytes,'status':'COMPLETED' if not reason else 'TERMINAL_'+reason,'reason':reason,'error':error,
    'seconds_total':time.perf_counter()-start,'seconds_child_observed':child_seconds,
    'exit_code':None if child is None else child.returncode,
    'combined_peak_sampled_working_set_bytes':peak,'sample_seconds':.05,
    'natural_fits':0,'automatic_retry':False,'peak_is_sampled':True}
with (H/'WATCH.json').open('x',encoding='utf-8') as f:json.dump(value,f,indent=2)
print(json.dumps(value))
