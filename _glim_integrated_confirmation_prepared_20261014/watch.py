"""One cumulative acquisition/evaluation budget, no automatic restart."""
import hashlib, json, os, subprocess, sys, time
from pathlib import Path
import psutil
HERE = Path(__file__).resolve().parent

def main():
    contract_path = HERE / 'CONTRACT.json'
    contract = json.loads(contract_path.read_text(encoding='utf-8'))
    h = hashlib.sha256(contract_path.read_bytes()).hexdigest()
    auth = json.loads((HERE / 'AUTHORIZATION.json').read_text(encoding='utf-8'))
    if auth.get('approved') is not True or auth.get('contract_sha256') != h:
        raise RuntimeError('NOT_AUTHORIZED')
    for name, expected in contract['sources'].items():
        if hashlib.sha256((HERE / name).read_bytes()).hexdigest() != expected:
            raise ValueError('SOURCE_CHANGED')
    out = HERE / 'output'; out.mkdir(exist_ok=True)
    with (out / 'START.json').open('x', encoding='utf-8') as f:
        json.dump({'contract_sha256': h, 'automatic_retry': False}, f)
    started = time.monotonic(); supervisor_cpu = time.process_time(); completed_cpu = 0.; peak = 0
    reason = None; child = None; code = None
    own = psutil.Process()
    try:
        for script in ('acquire.py', 'campaign.py'):
            with (out / (script + '.stdout')).open('x', encoding='utf-8') as stdout, (out / (script + '.stderr')).open('x', encoding='utf-8') as stderr:
                child = subprocess.Popen([sys.executable, '-X', 'utf8', str(HERE / script)], cwd=HERE,
                                         stdout=stdout, stderr=stderr, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                proc = psutil.Process(child.pid); last_cpu = 0.
                while child.poll() is None:
                    try:
                        c = proc.cpu_times(); last_cpu = c.user + c.system
                        rss = proc.memory_info().rss + own.memory_info().rss; peak = max(peak, rss)
                    except psutil.NoSuchProcess: break
                    elapsed = time.monotonic() - started
                    cumulative = completed_cpu + last_cpu + time.process_time() - supervisor_cpu
                    disk = sum(p.stat().st_size for p in out.iterdir() if p.is_file())
                    if elapsed > contract['wall_seconds']: reason = 'WALL_CAP'
                    elif cumulative > contract['cpu_seconds']: reason = 'CPU_CAP'
                    elif rss > contract['memory_bytes']: reason = 'RSS_CAP'
                    elif disk > contract['disk_bytes']: reason = 'DISK_CAP'
                    if reason: child.kill(); break
                    time.sleep(.05)
                code = child.wait(); completed_cpu += last_cpu
                if reason or code != 0:
                    reason = reason or script + '_EXIT_' + str(code); break
        elapsed = time.monotonic() - started
        total_cpu = completed_cpu + time.process_time() - supervisor_cpu
        if not reason and elapsed > contract['wall_seconds']: reason = 'FINAL_WALL_CAP'
        if not reason and total_cpu > contract['cpu_seconds']: reason = 'FINAL_CPU_CAP'
        if not reason and sum(p.stat().st_size for p in out.iterdir() if p.is_file()) > contract['disk_bytes']: reason = 'FINAL_DISK_CAP'
        for name, expected in contract['sources'].items():
            if hashlib.sha256((HERE / name).read_bytes()).hexdigest() != expected:
                reason = 'FINAL_SOURCE_CHANGED'
        if not reason and not (out / 'RESULT.json').exists(): reason = 'MISSING_RESULT'
        with (out / 'WATCH.json').open('x', encoding='utf-8') as f:
            json.dump({'status': 'COMPLETE' if reason is None else 'TERMINAL_FAILURE', 'reason': reason,
                       'wall_seconds': elapsed, 'sampled_cpu_including_supervisor': total_cpu,
                       'sampled_aggregate_peak_rss': peak, 'poll_seconds': .05, 'automatic_retry': False}, f, indent=2)
    finally:
        if child is not None and child.poll() is None: child.kill(); child.wait()

if __name__ == '__main__': main()
