"""Prepared one-shot CPU watchdog. No execution without exact new authorization."""
import io_contract as io
import ctypes
import os
import sys
import time
import subprocess
import terminal
from ctypes import wintypes

def main():
    start=time.perf_counter();io.verify()
    contract=io.load(io.H/'CONTRACT.json')
    assert not (io.H/'START.json').exists(),'NATURAL_ATTEMPT_ALREADY_STARTED'
    assert os.name=='nt'
    caps=contract['wall_seconds'];mem_cap=contract['combined_sampled_working_set_cap_bytes']
    io.save('START.json',{'scope':io.SCOPE,'contract_sha256':io.sha(io.H/'CONTRACT.json'),
        'caps':caps,'combined_memory_cap':mem_cap,'attempts_per_phase':1})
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
            value=Counters();value.cb=ctypes.sizeof(value)
            if not psapi.GetProcessMemoryInfo(handle,ctypes.byref(value),value.cb):raise ctypes.WinError(ctypes.get_last_error())
            return int(value.WorkingSetSize)
        finally:kernel.CloseHandle(handle)
    env=dict(os.environ);env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
        PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='')
    outcomes=[];peak=0;reason=None;child=None;phase=None;phase_start=None
    try:
        for phase in ('run','audit'):
            if reason:break
            if (io.H/'STOP_REQUEST').exists():reason='USER_STOP';break
            phase_start=time.perf_counter()
            with (io.H/(phase+'.log')).open('xb') as log:
                child=subprocess.Popen([sys.executable,str(io.H/(phase+'.py'))],cwd=io.H,env=env,stdout=log,stderr=subprocess.STDOUT)
                while child.poll() is None:
                    if (io.H/'STOP_REQUEST').exists():reason='USER_STOP'
                    elif time.perf_counter()-start>=caps['total']:reason='TOTAL_TIME_LIMIT'
                    elif time.perf_counter()-phase_start>=caps[phase]:reason=phase.upper()+'_TIME_LIMIT'
                    elif io.folder_bytes()>io.WRITER_CAP:reason='FOLDER_BYTE_LIMIT'
                    else:
                        try:memory=rss(os.getpid())+rss(child.pid);peak=max(peak,memory)
                        except OSError:
                            if child.poll() is None:reason='MEMORY_ACCOUNTING_FAILURE'
                            else:break
                        if not reason and memory>mem_cap:reason='COMBINED_WORKING_SET_LIMIT'
                    if reason:child.kill();break
                    time.sleep(contract['memory_sample_seconds'])
                child.wait()
            elapsed=time.perf_counter()-phase_start
            if not reason:
                if (io.H/'STOP_REQUEST').exists():reason='USER_STOP'
                elif time.perf_counter()-start>=caps['total']:reason='TOTAL_TIME_LIMIT'
                elif elapsed>=caps[phase]:reason=phase.upper()+'_TIME_LIMIT'
                elif io.folder_bytes()>io.WRITER_CAP:reason='FOLDER_BYTE_LIMIT'
                elif child.returncode:
                    with (io.H/(phase+'.log')).open('rb') as log:
                        log.seek(max(0,log.seek(0,2)-8192));ending=log.read(8192)
                    reason='FOLDER_BYTE_LIMIT' if b'FOLDER_BYTE_CAP' in ending else phase.upper()+'_IMPLEMENTATION_FAILURE'
            outcomes.append({'phase':phase,'seconds':elapsed,'exit_code':child.returncode})
            child=None
    except KeyboardInterrupt:
        reason='USER_STOP'
    except Exception as error:
        reason=reason or 'WATCHDOG_IMPLEMENTATION_FAILURE'
        outcomes.append({'watchdog_exception_type':type(error).__name__})
    finally:
        if child is not None:
            if child.poll() is None:child.kill()
            child.wait()
            outcomes.append({'phase':phase,'seconds':time.perf_counter()-phase_start,'exit_code':child.returncode})
    try:io.verify()
    except Exception:reason=reason or 'FINAL_SOURCE_LOCK_MISMATCH'
    if not reason and (io.H/'STOP_REQUEST').exists():reason='USER_STOP'
    if not reason and time.perf_counter()-start>=caps['total']:reason='TOTAL_TIME_LIMIT'
    if not reason and io.folder_bytes()>io.WRITER_CAP:reason='FOLDER_BYTE_LIMIT'
    decision,reason=terminal.decision(io.H/'DECISION_RESULT.json',reason)
    complete=reason is None and decision is not None
    report={'status':'COMPLETED' if complete else 'TERMINAL_INCONCLUSIVE',
        'reason':reason,
        'seconds_total':time.perf_counter()-start,'sampled_combined_peak_bytes':peak,
        'memory_sample_seconds':contract['memory_sample_seconds'],'peak_is_sampled':True,
        'phases':outcomes,'automatic_retry':False,
        'cost_scope':'Run, audit, imports, reload, I/O and watchdog; engineering preparation and archived common-parent training excluded',
        'whole_LM_cost_advantage':False}
    io.save('WATCH.json',report)
    # Preserve raw decision; final-limit failure supersedes its positive fields.
    final=terminal.status(decision,reason)
    io.save('FINAL_STATUS.json',final)
    print(final)

if __name__=='__main__':main()
