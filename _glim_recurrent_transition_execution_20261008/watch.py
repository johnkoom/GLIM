"""Prepared one-shot Windows watchdog. No execution without authorization/LOCK."""
import time,os,sys,ctypes,subprocess,json
from ctypes import wintypes
import io_contract as io
start=time.perf_counter();io.verify()
assert not (io.H/'START.json').exists(),'Single attempt already started'
assert os.name=='nt'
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
    if not handle:raise OSError(ctypes.get_last_error(),'OpenProcess memory accounting failed')
    try:
        data=Counters();data.cb=ctypes.sizeof(data)
        if not psapi.GetProcessMemoryInfo(handle,ctypes.byref(data),data.cb):raise ctypes.WinError(ctypes.get_last_error())
        return int(data.WorkingSetSize)
    finally:kernel.CloseHandle(handle)
io.save('START.json',{'scope':io.SCOPE,'phases':{'run':180,'audit':90},'total_seconds':270,
  'combined_working_set_cap':512*1024**2,'folder_cap':64*1024**2,'attempts_per_phase':1})
env=dict(os.environ);env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
outcomes=[];peak=0;reason=None
for name,limit in (('run',180),('audit',90)):
    if reason:break
    phase_start=time.perf_counter()
    with open(io.H/(name+'.log'),'xb') as log:
        child=subprocess.Popen([sys.executable,str(io.H/(name+'.py'))],cwd=io.H,env=env,stdout=log,stderr=subprocess.STDOUT)
        try:
            while child.poll() is None:
                elapsed=time.perf_counter()-start
                if elapsed>=270:reason='TOTAL_TIME_LIMIT'
                elif time.perf_counter()-phase_start>=limit:reason=name.upper()+'_TIME_LIMIT'
                elif io.folder_bytes()>64*1024**2:reason='FOLDER_BYTE_LIMIT'
                else:
                    try:memory=rss(os.getpid())+rss(child.pid);peak=max(peak,memory)
                    except OSError:
                        if child.poll() is None:reason='MEMORY_ACCOUNTING_FAILED'
                        else:break
                    if not reason and memory>512*1024**2:reason='COMBINED_WORKING_SET_LIMIT'
                if reason:child.kill();break
                time.sleep(.1)
            child.wait()
        finally:
            if child.poll() is None:child.kill();child.wait()
    phase_elapsed=time.perf_counter()-phase_start;total_elapsed=time.perf_counter()-start
    if not reason:
        if total_elapsed>=270:reason='TOTAL_TIME_LIMIT'
        elif phase_elapsed>=limit:reason=name.upper()+'_TIME_LIMIT'
        elif io.folder_bytes()>64*1024**2:reason='FOLDER_BYTE_LIMIT'
    outcomes.append({'phase':name,'seconds':phase_elapsed,'exit_code':child.returncode})
    if child.returncode and not reason:reason=name.upper()+'_IMPLEMENTATION_FAILURE'
total_elapsed=time.perf_counter()-start
if not reason and total_elapsed>=270:reason='TOTAL_TIME_LIMIT'
report={'verdict':'COMPLETED' if not reason else 'INCONCLUSIVE_'+reason,'reason':reason,
 'seconds_total':total_elapsed,'combined_peak_sampled_working_set':peak,
 'sample_period_seconds':.1,'phases':outcomes,'automatic_retry':False,
 'cost_scope':'New run plus audit plus watchdog; preparation and archived parent training excluded',
 'whole_lm_cost_advantage':False}
data=(json.dumps(report,indent=2)+'\n').encode('utf-8');assert len(data)<=8192
assert not (io.H/'WATCH.json').exists();(io.H/'WATCH.json').write_bytes(data)
print(json.dumps(report))
