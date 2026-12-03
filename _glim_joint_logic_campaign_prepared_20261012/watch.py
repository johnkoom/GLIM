"""One-shot supervisor: wall/CPU/aggregate RSS/output caps, no automatic retry."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
import psutil
from run import sha
from campaign import save


def main():
    started = time.monotonic()
    supervisor = psutil.Process()
    parser = argparse.ArgumentParser()
    parser.add_argument('--contract', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--fixture', action='store_true')
    args = parser.parse_args()
    contract_path, output = Path(args.contract), Path(args.output)
    contract = json.loads(contract_path.read_text(encoding='utf-8'))
    if args.fixture:
        if contract['config']['scope'] != 'IMPLEMENTATION_FIXTURE':
            raise ValueError('FIXTURE_SCOPE_REQUIRED')
    else:
        auth = json.loads(Path(contract['authorization']).read_text(encoding='utf-8'))
        if auth.get('approved') is not True or auth.get('contract_sha256') != sha(contract_path):
            raise ValueError('BUNDLE_NOT_APPROVED')
        if output.resolve() != Path(contract['output']).resolve():
            raise ValueError('APPROVED_ONE_SHOT_OUTPUT_BINDING_MISMATCH')
    output.mkdir(parents=True, exist_ok=True)
    for terminal in ['START.json', 'WATCH.json', 'RESULT.json', 'FREEZE.json']:
        if (output / terminal).exists():
            raise ValueError('ONE_SHOT_OUTPUT_ALREADY_STARTED')
    save(output / 'START.json', {'contract_sha256': sha(contract_path), 'fixture': args.fixture})
    entry = 'confirm.py' if contract.get('mode') == 'CONFIRMATION' else 'run.py'
    command = [sys.executable, '-X', 'utf8', str(Path(__file__).with_name(entry)),
               '--contract', str(contract_path), '--output', str(output)]
    if args.fixture:
        command.append('--fixture')
    flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
    with (output / 'stdout.txt').open('x', encoding='utf-8') as stdout, (output / 'stderr.txt').open('x', encoding='utf-8') as stderr:
        child = subprocess.Popen(command, stdout=stdout, stderr=stderr, creationflags=flags)
        process = psutil.Process(child.pid)
        peak, cpu, reason = 0, 0.0, None
        limits = contract['limits']
        try:
            while child.poll() is None:
                try:
                    family = [process] + process.children(recursive=True)
                    rss = sum(p.memory_info().rss for p in family) + supervisor.memory_info().rss
                    usage = sum(p.cpu_times().user + p.cpu_times().system for p in family)
                    peak, cpu = max(peak, rss), max(cpu, usage)
                    disk = sum(p.stat().st_size for p in output.iterdir() if p.is_file())
                    if time.monotonic() - started >= limits['wall_seconds']:
                        reason = 'WALL_CAP'
                    elif cpu + time.process_time() >= limits['cpu_seconds']:
                        reason = 'CPU_CAP'
                    elif peak >= limits['memory_bytes']:
                        reason = 'MEMORY_CAP'
                    elif disk >= limits['disk_bytes']:
                        reason = 'DISK_CAP'
                    if reason:
                        for p in reversed(family):
                            try:
                                p.kill()
                            except psutil.NoSuchProcess:
                                pass
                        break
                except psutil.NoSuchProcess:
                    pass
                except (psutil.Error, OSError):
                    reason = 'WATCH_MONITOR_ERROR'
                    child.kill()
                    break
                time.sleep(.02)
        finally:
            if child.poll() is None:
                try:
                    owned = process.children(recursive=True)
                except psutil.Error:
                    owned = []
                for descendant in reversed(owned):
                    try:
                        descendant.kill()
                    except psutil.Error:
                        pass
                child.kill()
                child.wait()
        code = child.wait()
    elapsed = time.monotonic() - started
    cost_path = output / 'PROCESS_COST.json'
    if cost_path.exists():
        cost = json.loads(cost_path.read_text(encoding='utf-8'))
        cpu = max(cpu, cost['cpu'])
    if code == 0 and reason is None:
        try:
            if not (output / 'RESULT.json').exists() or not cost_path.exists():
                raise ValueError('TERMINAL_ARTIFACT_MISSING')
            if sha(contract_path) != json.loads((output / 'START.json').read_text(encoding='utf-8'))['contract_sha256']:
                raise ValueError('CONTRACT_CHANGED')
            for name, expected in contract['source_hashes'].items():
                if sha(Path(__file__).parent / name) != expected:
                    raise ValueError('SOURCE_CHANGED')
            if not args.fixture:
                if contract.get('mode') == 'CONFIRMATION':
                    if sha(contract['input_path']) != contract['input_sha256']:
                        raise ValueError('INPUT_CHANGED')
                else:
                    for key in ['input', 'codec']:
                        if sha(contract[key]['path']) != contract[key]['sha256']:
                            raise ValueError('INPUT_OR_CODEC_CHANGED')
        except (OSError, KeyError, ValueError):
            reason = 'POST_RUN_AUDIT_FAILED'
    elapsed = time.monotonic() - started
    cumulative_cpu = cpu + time.process_time()
    disk = sum(p.stat().st_size for p in output.iterdir() if p.is_file())
    if not reason and (elapsed >= limits['wall_seconds'] or cumulative_cpu >= limits['cpu_seconds']):
        reason = 'FINAL_TIME_CAP'
    if not reason and disk >= limits['disk_bytes']:
        reason = 'FINAL_DISK_CAP'
    capped = reason in {'WALL_CAP', 'CPU_CAP', 'MEMORY_CAP', 'DISK_CAP', 'FINAL_TIME_CAP', 'FINAL_DISK_CAP'}
    save(output / 'WATCH.json', {'status': 'CAPPED' if capped else 'FAILED' if reason or code != 0 else 'COMPLETED',
                                'reason': reason, 'exit_code': code, 'wall': elapsed,
                                'sampled_child_cpu': cpu, 'sampled_aggregate_peak_rss': peak,
                                'sampled_cumulative_cpu_with_supervisor': cumulative_cpu,
                                'sampling_seconds': .02, 'automatic_retry': False,
                                'supervisor_cost_included': True,
                                'rss_scope': 'child_family_plus_supervisor', 'observed_disk_before_watch_bytes': disk})
    return 0 if code == 0 and reason is None else 1


if __name__ == '__main__':
    raise SystemExit(main())
