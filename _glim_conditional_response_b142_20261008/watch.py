"""One attempt per phase, 20 seconds each, total 60 seconds, 256 MiB."""
import ctypes,json,subprocess,sys,time
from pathlib import Path
H=Path(__file__).resolve().parent
class Counters(ctypes.Structure):
    _fields_=[('cb',ctypes.c_ulong),('PageFaultCount',ctypes.c_ulong)]+[(n,ctypes.c_size_t) for n in ('PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage','PrivateUsage')]
def memory(handle):
    c=Counters();c.cb=ctypes.sizeof(c);f=ctypes.windll.psapi.GetProcessMemoryInfo
    f.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_ulong]
    if not f(int(handle),ctypes.byref(c),c.cb):raise ctypes.WinError()
    return c.PeakWorkingSetSize,c.PrivateUsage,c.PeakPagefileUsage
phase=sys.argv[1];assert phase in ('prepare','run','audit')
prefix=H/('WATCH_'+phase);assert not prefix.with_suffix('.START.json').exists()
prior=[json.loads(p.read_text(encoding='utf-8')) for p in H.glob('WATCH_*.json') if not p.name.endswith('.START.json')]
used=sum(v['seconds'] for v in prior);limit=min(20,60-used);assert limit>0
started=time.perf_counter();record={'phase':phase,'seconds_limit':limit,'prior_seconds':used,'memory_limit_bytes':256*1024**2}
prefix.with_suffix('.START.json').write_text(json.dumps(record),encoding='utf-8')
peak=private=committed=0;reason=None
with prefix.with_suffix('.stdout.txt').open('x',encoding='utf-8') as out,prefix.with_suffix('.stderr.txt').open('x',encoding='utf-8') as err:
    process=subprocess.Popen([sys.executable,'-B','-X','utf8',str(H/(phase+'.py'))],cwd=H,stdout=out,stderr=err)
    while process.poll() is None:
        p,v,c=memory(process._handle);peak=max(peak,p);private=max(private,v);committed=max(committed,c)
        if time.perf_counter()-started>limit:reason='TIME_LIMIT'
        if max(peak,private,committed)>record['memory_limit_bytes']:reason='MEMORY_LIMIT'
        if reason:process.kill();break
        time.sleep(.02)
    code=process.wait();p,v,c=memory(process._handle);peak=max(peak,p);private=max(private,v);committed=max(committed,c)
record.update(seconds=time.perf_counter()-started,peak_working_set_bytes=peak,max_sampled_private_bytes=private,peak_pagefile_bytes=committed,exit_code=code,stopped_for=reason)
if max(peak,private,committed)>record['memory_limit_bytes']:record['stopped_for']='MEMORY_LIMIT'
if record['seconds']>limit and record['stopped_for'] is None:record['stopped_for']='TIME_LIMIT'
prefix.with_suffix('.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
print(json.dumps(record));print(prefix.with_suffix('.stdout.txt').read_text(encoding='utf-8'));print(prefix.with_suffix('.stderr.txt').read_text(encoding='utf-8'))
assert code==0 and record['stopped_for'] is None,'Phase terminal; preserve artifacts and do not rerun.'
