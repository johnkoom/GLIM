"""External time/memory watchdog. Every child attempt is append-only evidence."""
import argparse
import ctypes
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


class Counters(ctypes.Structure):
    _fields_ = [('cb', ctypes.c_ulong), ('PageFaultCount', ctypes.c_ulong)] + [
        (n, ctypes.c_size_t) for n in ('PeakWorkingSetSize', 'WorkingSetSize',
        'QuotaPeakPagedPoolUsage', 'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage',
        'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage', 'PrivateUsage')]


def memory(handle):
    c = Counters()
    c.cb = ctypes.sizeof(c)
    f = ctypes.windll.psapi.GetProcessMemoryInfo
    f.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    if not f(int(handle), ctypes.byref(c), c.cb):
        raise ctypes.WinError()
    return c.PeakWorkingSetSize, c.PrivateUsage, c.PeakPagefileUsage


def main():
    a = argparse.ArgumentParser()
    a.add_argument('script')
    a.add_argument('--seconds', type=float, required=True)
    a.add_argument('--mib', type=int, required=True)
    args = a.parse_args()
    assert args.script in ('run.py', 'audit.py')
    assert not list(HERE.glob('WATCH_*_'+Path(args.script).stem+'_START.json')), 'One attempt per phase.'
    prior = [p for p in HERE.glob('WATCH_*.json') if not p.stem.endswith('_START')]
    used = sum(json.loads(p.read_text(encoding='utf8')).get('seconds', 0) for p in prior)
    assert used < 30
    phase_cap = 15
    phase_used = sum(json.loads(p.read_text(encoding='utf8')).get('seconds', 0) for p in prior if (Path(json.loads(p.read_text(encoding='utf8')).get('script', '')).stem.startswith('run')) == (Path(args.script).stem.startswith('run')))
    assert phase_used < phase_cap and args.mib <= 256
    args.seconds = min(args.seconds, phase_cap-phase_used)
    number = len(prior) + 1
    stem = f'WATCH_{number:02d}_{Path(args.script).stem}'
    started = time.perf_counter()
    record = dict(script=args.script, seconds_limit=min(args.seconds, 30-used),
                  memory_limit=args.mib*1024**2, prior_child_seconds=used)
    (HERE/(stem+'_START.json')).write_text(json.dumps(record), encoding='utf8')
    peak = private = committed = 0
    reason = None
    with (HERE/(stem+'.stdout.txt')).open('x', encoding='utf8') as out, \
         (HERE/(stem+'.stderr.txt')).open('x', encoding='utf8') as err:
        child = subprocess.Popen([sys.executable, '-B', '-X', 'utf8', str(HERE/args.script)],
                                 cwd=HERE, stdout=out, stderr=err)
        while child.poll() is None:
            p, v, c = memory(child._handle)
            peak, private, committed = max(peak,p), max(private,v), max(committed,c)
            elapsed = time.perf_counter()-started
            if elapsed > record['seconds_limit']:
                reason = 'TIME_LIMIT'
            if max(peak,private,committed) > record['memory_limit']:
                reason = 'MEMORY_LIMIT'
            if sum(f.stat().st_size for f in HERE.iterdir() if f.is_file()) > 64*1024**2-65536:
                reason = 'ARTIFACT_LIMIT'
            if reason:
                child.kill()
                break
            time.sleep(.02)
        code = child.wait()
        # The handle remains valid after exit and retains lifetime peak counters.
        p, v, c = memory(child._handle)
        peak, private, committed = max(peak,p), max(private,v), max(committed,c)
        if max(peak,private,committed) > record['memory_limit']:
            reason = 'MEMORY_LIMIT'
        elif time.perf_counter()-started > record['seconds_limit'] and reason is None:
            reason = 'TIME_LIMIT'
    artifact_bytes = sum(f.stat().st_size for f in HERE.iterdir() if f.is_file())
    if artifact_bytes > 64*1024**2-65536:reason = 'ARTIFACT_LIMIT'
    record.update(artifact_bytes_before_watch_finish=artifact_bytes, seconds=time.perf_counter()-started, peak_working_set_bytes=peak,
                  max_sampled_private_bytes=private, peak_pagefile_bytes=committed,
                  exit_code=code, stopped_for=reason)
    (HERE/(stem+'.json')).write_text(json.dumps(record, indent=2), encoding='utf8')
    assert sum(f.stat().st_size for f in HERE.iterdir() if f.is_file()) <= 64*1024**2, 'Final artifact cap'
    print(json.dumps(record))
    print((HERE/(stem+'.stdout.txt')).read_text(encoding='utf8'))
    print((HERE/(stem+'.stderr.txt')).read_text(encoding='utf8'))
    assert not reason and code == 0, 'Child failed; preserve its artifacts.'


if __name__ == '__main__':
    main()











