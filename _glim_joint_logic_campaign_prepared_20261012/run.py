"""Campaign child: natural inputs require the external supervisor authorization."""
import argparse
import hashlib
import json
import time
from pathlib import Path
from core import EOS
from campaign import bundle

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inputs(contract):
    import numpy as np
    item = contract['input']
    if sha(item['path']) != item['sha256']:
        raise ValueError('INPUT_HASH')
    with np.load(item['path'], allow_pickle=False) as archive:
        targets, identities = archive['y'], archive['doc']
        train = [(str(d), list(map(int, targets[identities == d]))) for d in item['train_ids']]
        evaluation = [(str(d), list(map(int, targets[identities == d]))) for d in item['development_ids']]
    if sum(len(ys) for _, ys in train) != item['train_events'] or sum(len(ys) for _, ys in evaluation) != item['development_events']:
        raise ValueError('INPUT_EVENT_COUNT')
    return train, evaluation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--contract', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--fixture', action='store_true')
    args = parser.parse_args()
    contract_path = Path(args.contract)
    contract = json.loads(contract_path.read_text(encoding='utf-8'))
    output = Path(args.output)
    if not args.fixture:
        if output.resolve() != Path(contract['output']).resolve():
            raise ValueError('APPROVED_OUTPUT_BINDING_MISMATCH')
        start = json.loads((output / 'START.json').read_text(encoding='utf-8'))
        authorization = json.loads(Path(contract['authorization']).read_text(encoding='utf-8'))
        if authorization.get('approved') is not True or authorization.get('contract_sha256') != sha(contract_path):
            raise ValueError('EXPLICIT_CURRENT_BUNDLE_AUTHORIZATION_REQUIRED')
        if start.get('contract_sha256') != sha(contract_path):
            raise ValueError('SUPERVISED_START_REQUIRED')
    for name, digest in contract['source_hashes'].items():
        if sha(HERE / name) != digest:
            raise ValueError('SOURCE_HASH_CHANGED')
    from campaign import save
    save(output / 'CHILD_START.json', {'contract_sha256': sha(contract_path), 'fixture': args.fixture})
    wall, cpu = time.monotonic(), time.process_time()
    limits = contract['limits']
    def check():
        if time.monotonic() - wall >= limits['wall_seconds'] or time.process_time() - cpu >= limits['cpu_seconds']:
            raise TimeoutError('CUMULATIVE_PROCESS_BUDGET')
        size = sum(p.stat().st_size for p in output.iterdir() if p.is_file())
        if size >= limits['disk_bytes']:
            raise RuntimeError('CUMULATIVE_OUTPUT_DISK_CAP')
    if args.fixture:
        if contract['config']['scope'] != 'IMPLEMENTATION_FIXTURE':
            raise ValueError('FIXTURE_SCOPE_REQUIRED')
        train = [('a', [0xAC01, 32, 0xAC02, EOS]), ('b', [0xAC03, 33, 0xAC04, EOS])]
        evaluation = [('c', [0xAC05, 32, 0xAC06, EOS]), ('d', [0xAC07, 33, 0xAC08, EOS])]
        codes = list(range(11172))
    else:
        train, evaluation = inputs(contract)
        codec = contract['codec']
        if sha(codec['path']) != codec['sha256']:
            raise ValueError('CODEC_HASH')
        codes = json.loads(Path(codec['path']).read_text(encoding='utf-8'))['native58']
    check()
    result = bundle(train, evaluation, codes, output, contract['config'], check)
    check()
    save(output / 'PROCESS_COST.json', {'wall': time.monotonic() - wall,
                                       'cpu': time.process_time() - cpu,
                                       'scope': contract['config']['scope']})


if __name__ == '__main__':
    main()
