"""Single bounded cost campaign with sampled cumulative CPU/RSS supervision."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import time
import psutil

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    started = time.monotonic()
    contract = json.loads((HERE / 'CONTRACT.json').read_text(encoding='utf-8'))
    auth = json.loads((HERE / 'AUTHORIZATION.json').read_text(encoding='utf-8'))
    if auth.get('approved') is not True or auth['contract_sha256'] != sha(HERE / 'CONTRACT.json'):
        raise ValueError('CURRENT_APPROVAL_REQUIRED')
    output = HERE / 'output'
    output.mkdir(exist_ok=True)
    with (output / 'START.json').open('x', encoding='utf-8') as stream:
        json.dump({'contract_sha256': sha(HERE / 'CONTRACT.json')}, stream)
    limits = contract['limits']
    reason, peak, child_cpu = None, 0, 0.0
    supervisor = psutil.Process()
    with (output / 'stdout.txt').open('x', encoding='utf-8') as stdout, (output / 'stderr.txt').open('x', encoding='utf-8') as stderr:
        child = subprocess.Popen([sys.executable, '-X', 'utf8', str(HERE / 'run.py')], stdout=stdout, stderr=stderr,
                                 creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        process = psutil.Process(child.pid)
        try:
            while child.poll() is None:
                try:
                    times = process.cpu_times()
                    child_cpu = max(child_cpu, times.user + times.system)
                    peak = max(peak, process.memory_info().rss + supervisor.memory_info().rss)
                    if time.monotonic() - started >= limits['wall_seconds']:
                        reason = 'WALL_CAP'
                    elif child_cpu + time.process_time() >= limits['cpu_seconds']:
                        reason = 'CPU_CAP'
                    elif peak >= limits['memory_bytes']:
                        reason = 'MEMORY_CAP'
                    elif sum(p.stat().st_size for p in output.iterdir() if p.is_file()) >= limits['disk_bytes']:
                        reason = 'DISK_CAP'
                    if reason:
                        child.kill()
                        break
                except psutil.NoSuchProcess:
                    pass
                time.sleep(.02)
        finally:
            try:
                peak = max(peak, process.memory_info().rss + supervisor.memory_info().rss)
            except psutil.NoSuchProcess:
                pass
            if child.poll() is None:
                child.kill()
            code = child.wait()
    result_path = output / 'RESULT.json'
    if code == 0 and reason is None:
        if not result_path.exists():
            reason = 'RESULT_MISSING'
        else:
            result = json.loads(result_path.read_text(encoding='utf-8'))
            child_cpu = max(child_cpu, result['cpu'])
            for name, expected in contract['sources'].items():
                if sha(HERE / name) != expected:
                    reason = 'SOURCE_CHANGED'
    elapsed, total_cpu = time.monotonic() - started, child_cpu + time.process_time()
    if reason is None and (elapsed >= limits['wall_seconds'] or total_cpu >= limits['cpu_seconds']):
        reason = 'FINAL_TIME_CAP'
    if reason is None and sum(p.stat().st_size for p in output.iterdir() if p.is_file()) >= limits['disk_bytes']:
        reason = 'FINAL_DISK_CAP'
    if reason is None and peak >= limits['memory_bytes']:
        reason = 'FINAL_MEMORY_CAP'
    report = {'status': 'COMPLETE' if code == 0 and reason is None else 'TERMINAL_FAILURE',
              'reason': reason, 'exit_code': code, 'wall': elapsed, 'sampled_cpu_including_supervisor': total_cpu,
              'sampled_aggregate_peak_rss': peak, 'polling_seconds': .02, 'automatic_retry': False}
    with (output / 'WATCH.json').open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2)
    return 0 if report['status'] == 'COMPLETE' else 1


if __name__ == '__main__':
    raise SystemExit(main())
