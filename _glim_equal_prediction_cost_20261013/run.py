"""One bounded cost comparison of a frozen LM; no training or parameter edits."""
from pathlib import Path
import hashlib
import json
import math
import statistics
import sys
import time
import gc
from engine import Encoding, FrozenLM

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(name, value):
    with (HERE / 'output' / name).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)


def deep_size(value, seen=None):
    seen = set() if seen is None else seen
    if id(value) in seen:
        return 0
    seen.add(id(value))
    size = sys.getsizeof(value)
    if isinstance(value, dict):
        return size + sum(deep_size(k, seen) + deep_size(v, seen) for k, v in value.items())
    if isinstance(value, (tuple, list, set)):
        return size + sum(deep_size(v, seen) for v in value)
    if hasattr(value, '__dict__'):
        return size + deep_size(value.__dict__, seen)
    return size


def main():
    wall, cpu = time.monotonic(), time.process_time()
    contract = json.loads((HERE / 'CONTRACT.json').read_text(encoding='utf-8'))
    auth = json.loads((HERE / 'AUTHORIZATION.json').read_text(encoding='utf-8'))
    if auth.get('approved') is not True or auth['contract_sha256'] != sha(HERE / 'CONTRACT.json'):
        raise ValueError('CURRENT_COST_COMPARISON_AUTHORIZATION_REQUIRED')
    output = HERE / 'output'
    output.mkdir(exist_ok=True)
    start = json.loads((output / 'START.json').read_text(encoding='utf-8'))
    if start['contract_sha256'] != sha(HERE / 'CONTRACT.json'):
        raise ValueError('CURRENT_SUPERVISED_START_REQUIRED')
    save('CHILD_START.json', {'contract_sha256': sha(HERE / 'CONTRACT.json')})
    for name, digest in contract['sources'].items():
        if sha(HERE / name) != digest:
            raise ValueError('SOURCE_CHANGED')
    for key in ['input', 'model', 'codec']:
        if sha(contract[key]['path']) != contract[key]['sha256']:
            raise ValueError('IMMUTABLE_ASSET_CHANGED')
    import numpy as np
    shared_setup = {'wall': time.monotonic() - wall, 'cpu': time.process_time() - cpu}
    def check():
        if time.monotonic() - wall >= contract['limits']['wall_seconds'] or time.process_time() - cpu >= contract['limits']['cpu_seconds']:
            raise TimeoutError('TOTAL_COST_RUN_BUDGET')
    trials, reference = [], None
    orders = [('GLIM', 'PACKED_JAMO', 'INTEGER'), ('PACKED_JAMO', 'INTEGER', 'GLIM'),
              ('INTEGER', 'GLIM', 'PACKED_JAMO')]
    max_error = 0.0
    for cycle, order in enumerate(orders):
        for kind in order:
            check()
            gc.collect()
            started, started_cpu = time.monotonic(), time.process_time()
            phases = {}
            def timed(label, function):
                w, c = time.monotonic(), time.process_time()
                value = function()
                phases[label] = {'wall': time.monotonic() - w, 'cpu': time.process_time() - c}
                check()
                return value
            def load_input():
                with np.load(contract['input']['path'], allow_pickle=False) as archive:
                    y, doc = archive['y'], archive['doc']
                    return [(d, list(map(int, y[doc == d]))) for d in contract['input']['ids']]
            docs = timed('raw_input_load', load_input)
            if sum(len(ys) for _, ys in docs) != 24040 or any(ys[-1] != 0x110000 for _, ys in docs):
                raise ValueError('FULL_RAW_EVENTS_REQUIRED')
            frozen = timed('frozen_model_load', lambda: json.loads(Path(contract['model']['path']).read_text(encoding='utf-8')))
            def prepare_encoding():
                codes = json.loads(Path(contract['codec']['path']).read_text(encoding='utf-8'))['native58'] if kind == 'GLIM' else None
                return Encoding(kind, codes)
            encoding = timed('encoding_prepare', prepare_encoding)
            model = timed('model_key_conversion_and_compile', lambda: FrozenLM.compile(frozen, encoding))
            data = timed('binary_serialize_compress', model.serialize)
            path = output / ('model_' + kind + '_' + str(cycle) + '.bin')
            def store():
                with path.open('xb') as stream:
                    stream.write(data)
            timed('binary_store', store)
            del model
            gc.collect()
            def reload():
                loaded = path.read_bytes()
                if hashlib.sha256(loaded).digest() != hashlib.sha256(data).digest():
                    raise ValueError('SERIALIZED_MODEL_CHANGED')
                return FrozenLM.reload(loaded)
            model = timed('binary_reload_and_compile', reload)
            encoded_docs = timed('input_conversion', lambda: model.encode_documents(docs))
            probabilities = timed('whole_raw_prediction', lambda: model.predict(encoded_docs, check))
            elapsed, elapsed_cpu = time.monotonic() - started, time.process_time() - started_cpu
            values = [p for _, ps in probabilities for p in ps]
            if any(not 0 < p <= 1 or not math.isfinite(p) for p in values):
                raise ValueError('INVALID_FULL_RAW_PROBABILITY')
            bpc = -math.fsum(map(math.log2, values)) / len(values)
            if reference is None:
                reference = values
            error = max(abs(math.log2(p) - math.log2(q)) for p, q in zip(values, reference))
            max_error = max(max_error, error)
            if error > contract['equivalence_log2_tolerance'] or abs(bpc - contract['reference_bpc']) > 1e-11:
                raise ValueError('PREDICTOR_NOT_EQUIVALENT')
            row = {'cycle': cycle, 'kind': kind, 'wall': elapsed, 'cpu': elapsed_cpu,
                   'shared_startup_plus_wall': shared_setup['wall'] + elapsed,
                   'disk_bytes': len(data), 'resident_model_graph_bytes': deep_size(model),
                   'converted_input_graph_bytes': deep_size(encoded_docs), 'phases': phases,
                   'events': len(values), 'bpc': bpc, 'max_log2_difference': error}
            trials.append(row)
            save('trial_' + kind + '_' + str(cycle) + '.json', row)
            del model, encoding, frozen, docs, encoded_docs, probabilities, values, data
    summaries = {}
    for kind in orders[0]:
        rows = [r for r in trials if r['kind'] == kind]
        summaries[kind] = {'median_wall': statistics.median(r['wall'] for r in rows),
                           'median_cpu': statistics.median(r['cpu'] for r in rows),
                           'median_shared_startup_plus_wall': statistics.median(r['shared_startup_plus_wall'] for r in rows),
                           'disk_bytes': rows[0]['disk_bytes'],
                           'resident_model_graph_bytes': statistics.median(r['resident_model_graph_bytes'] for r in rows),
                           'converted_input_graph_bytes': statistics.median(r['converted_input_graph_bytes'] for r in rows)}
    for key in ['input', 'model', 'codec']:
        if sha(contract[key]['path']) != contract[key]['sha256']:
            raise ValueError('ASSET_CHANGED_DURING_COMPARISON')
    check()
    save('RESULT.json', {'scope': 'SAME_FROZEN_B114_FULL_RAW_CPU_PREDICTION', 'training_runs': 0,
                         'summary': summaries, 'trials': trials, 'max_log2_difference': max_error,
                         'shared_runtime_setup': shared_setup, 'wall': time.monotonic() - wall,
                         'cpu': time.process_time() - cpu, 'independent_model_quality_gain': False,
                         'limitations': ['one_frozen_LM_and_exposed_B13', 'Python_backend', 'OS_caches_not_flushed',
                                         'not_training_cost_or_energy', 'three_repeats_exploratory']})


if __name__ == '__main__':
    main()
