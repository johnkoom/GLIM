import collections
import ctypes
import ctypes.wintypes as w
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / '_glim_indexed_relations_natural_development_20261012_encoding_repair'

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def worker():
    paths = [SOURCE / 'SCORES.json', SOURCE / 'RESULT.json']
    hashes = {str(p): digest(p) for p in paths}
    data = json.loads(paths[0].read_text(encoding='utf-8-sig'))
    result = json.loads(paths[1].read_text(encoding='utf-8-sig'))
    groups = {}
    docs = {}
    arms = ['R', 'FIXED', 'HAN', 'SHUFFLE']
    for row in data['rows']:
        y = row['y']
        group = ('HAN' if 44032 <= y <= 55203 else 'EOS' if y == 0x110000
                 else 'SPACE' if chr(y).isspace() else 'OTHER')
        bucket = groups.setdefault(group, {'events': 0, 'gain_bits': {a: 0.0 for a in arms}})
        doc = docs.setdefault(str(row['doc']), {'events': 0, 'gain_bits': {a: 0.0 for a in arms}})
        bucket['events'] += 1
        doc['events'] += 1
        for arm in arms:
            gain = row['bits'][arm] - row['bits']['NATIVE']
            bucket['gain_bits'][arm] += gain
            doc['gain_bits'][arm] += gain
    totals = {a: sum(g['gain_bits'][a] for g in groups.values()) for a in arms}
    error = max(abs(totals[a] - (result['quality']['total_bits'][a] - result['quality']['total_bits']['NATIVE'])) for a in arms)
    assert error < 1e-6, error
    assert sum(g['events'] for g in groups.values()) == result['check_events'] == data['events']
    assert all(digest(p) == hashes[str(p)] for p in paths)
    remaining = {d: totals['FIXED'] - values['gain_bits']['FIXED'] for d, values in docs.items()}
    output = {'verdict': 'PASS_STORED_SCORE_DECOMPOSITION', 'scope': 'posthoc exposed development only',
              'input_sha256': hashes, 'groups': groups, 'documents': docs, 'total_gain_bits': totals,
              'max_total_error_bits': error, 'leave_one_document_out_fixed_gain_bits': remaining,
              'fixed_loss_documents': sum(v['gain_bits']['FIXED'] < 0 for v in docs.values()),
              'new_fit': False, 'new_score': False, 'causal_effect_measured': False}
    (HERE / 'RESULT.json').write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding='utf-8')

class Memory(ctypes.Structure):
    _fields_ = [('cb', w.DWORD), ('faults', w.DWORD)] + [(name, ctypes.c_size_t) for name in
        ['peak', 'working', 'pool_peak', 'pool', 'nonpool_peak', 'nonpool', 'pagefile', 'peak_pagefile']]

def supervise():
    start = time.monotonic()
    peak = 0
    status = 'COMPLETED'
    with (HERE / 'stdout.txt').open('w', encoding='utf-8') as out, (HERE / 'stderr.txt').open('w', encoding='utf-8') as err:
        child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), '--worker'], stdout=out, stderr=err)
        query = ctypes.WinDLL('psapi').GetProcessMemoryInfo
        query.argtypes = [w.HANDLE, ctypes.POINTER(Memory), w.DWORD]
        query.restype = w.BOOL
        while child.poll() is None:
            mem = Memory()
            mem.cb = ctypes.sizeof(mem)
            if query(w.HANDLE(int(child._handle)), ctypes.byref(mem), mem.cb):
                peak = max(peak, mem.peak, mem.peak_pagefile)
            else:
                status = 'MEMORY_MONITOR_ERROR'
            if peak > 256 * 1024**2:
                status = 'MEMORY_LIMIT'
            if time.monotonic() - start >= 10:
                status = 'TIME_LIMIT'
            if status != 'COMPLETED':
                child.kill()
                break
            time.sleep(0.05)
        code = child.wait()
    if code != 0 and status == 'COMPLETED':
        status = 'ERROR'
    watch = {'status': status, 'exit_code': code, 'wall_seconds': time.monotonic()-start,
             'peak_measured_bytes': peak, 'limit_seconds': 10, 'limit_bytes': 256*1024**2,
             'runs': 1, 'automatic_retry': False}
    (HERE / 'WATCH.json').write_text(json.dumps(watch, indent=2), encoding='utf-8')
    print(json.dumps(watch))

if __name__ == '__main__':
    worker() if '--worker' in sys.argv else supervise()
