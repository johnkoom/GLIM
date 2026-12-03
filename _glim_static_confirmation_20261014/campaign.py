"""One frozen-model confirmation campaign; no fitting or corpus acquisition on import."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import hashlib, json, math, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parent / '_glim_field_compiled_natural_prepared_20261012'
sys.path.insert(0, str(ASSETS))
from excluded import definitions
from natural_inputs import records
from routes import FieldCodec
from structure_controls import jamo_records, assert_same_parent
from training import score, reload, make_objective
from jamo_training import reload_jamo

ARMS = ('NATIVE', 'CONSTANT_WRITE', 'CURRENT_WORD', 'LAST_HAN', 'SHUFFLE', 'JAMO', 'PARENT', 'B114_FIXED')

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def immutable(x):
    return tuple(immutable(v) for v in x) if isinstance(x, list) else x

def restore_parent(payload):
    return {layer: {immutable(k): ({int(y): n for y, n in cs}, total)
                    for k, cs, total in groups} for layer, groups in payload.items()}

def load_assets(contract):
    for name, digest in contract['assets'].items():
        if sha(ASSETS / name) != digest:
            raise ValueError('ASSET_CHANGED: ' + name)
    shared = json.loads((ASSETS / 'SHARED.json').read_text(encoding='utf-8'))
    book = json.loads((ASSETS / 'CODEC_INPUT.json').read_text(encoding='utf-8'))
    native, mixed = FieldCodec(book), FieldCodec(shared['shuffle_book'])
    ns = definitions(ASSETS / 'parent_source.py', book)
    counts = {k: [{int(y): n for y, n in c.items()} for c in v]
              for k, v in shared['relations'].items()}
    return restore_parent(shared['parent']), native, mixed, ns, counts

def load_model(name, contract):
    if name == 'PARENT':
        return make_objective('NO_MEMORY'), 'NO_MEMORY'
    if name == 'B114_FIXED':
        return make_objective('CURRENT_WORD'), 'CURRENT_WORD'
    if name == 'JAMO':
        return reload_jamo(ASSETS / 'JAMO.json', contract['assets']['JAMO.json'])[0], 'JAMO'
    path = ASSETS / (name + '.json')
    kind = json.loads(path.read_text(encoding='utf-8'))['kind']
    return reload(path, contract['assets'][name + '.json'], kind)[0], kind

def compare(primary, control):
    assert [v['doc'] for v in primary] == [v['doc'] for v in control]
    n = np.asarray([v['events'] for v in primary], dtype=np.float64)
    d = np.asarray([a['raw_bits'] - b['raw_bits'] for a, b in zip(primary, control)])
    assert all(a['events'] == b['events'] for a, b in zip(primary, control))
    rng = np.random.default_rng(20261014)
    draws = rng.integers(0, len(n), size=(5000, len(n)))
    ratios = d[draws].sum(axis=1) / n[draws].sum(axis=1)
    return {'delta_bpc': float(d.sum() / n.sum()),
            'bootstrap_95': list(map(float, np.quantile(ratios, [.025, .975])))}

def main():
    contract_path = HERE / 'CONTRACT.json'
    contract = json.loads(contract_path.read_text(encoding='utf-8'))
    auth = json.loads((HERE / 'AUTHORIZATION.json').read_text(encoding='utf-8'))
    if auth.get('approved') is not True or auth.get('contract_sha256') != sha(contract_path):
        raise RuntimeError('NO_MATCHING_AUTHORIZATION')
    for name, digest in contract['sources'].items():
        if sha(HERE / name) != digest:
            raise ValueError('SOURCE_CHANGED')
    out = HERE / 'output'; out.mkdir(exist_ok=True)
    if json.loads((out / 'START.json').read_text(encoding='utf-8'))['contract_sha256'] != sha(contract_path):
        raise RuntimeError('SUPERVISOR_START_REQUIRED')
    with (out / 'CHILD_START.json').open('x', encoding='utf-8') as f:
        json.dump({'contract_sha256': sha(contract_path)}, f)
    started = time.perf_counter(); cpu_started = time.process_time()
    parent, native, mixed, ns, counts = load_assets(contract)
    locked = json.loads((out / 'INPUT_LOCK.json').read_text(encoding='utf-8'))
    if locked['contract_sha256'] != sha(contract_path) or locked['jsonl_sha256'] != sha(out / 'documents.jsonl'):
        raise ValueError('INPUT_LOCK')
    documents = [json.loads(line) for line in (out / 'documents.jsonl').read_text(encoding='utf-8').splitlines()]
    if len(documents) != contract['documents'] or len({d['pageid'] for d in documents}) != len(documents):
        raise ValueError('DOCUMENT_COUNT')
    for d in documents:
        if not 300 <= len(d['text']) <= 4000 or sha_text(d['text']) != d['sha256']:
            raise ValueError('DOCUMENT_BODY')
    totals = {name: [] for name in ARMS}; costs = {name: 0. for name in ARMS}
    setup_wall = time.perf_counter() - started
    model_started = time.perf_counter()
    models = {name: load_model(name, contract) for name in ARMS}
    model_load_wall = time.perf_counter() - model_started
    historical = json.loads((ASSETS / 'RESULT.json').read_text(encoding='utf-8'))
    historical_training = {'source_sha256': contract['assets']['RESULT.json'],
                           'train_events': historical['train_events'],
                           'fit_count': historical['fit_count'],
                           'phase_seconds': historical['phase_seconds'],
                           'scope': 'PRIOR_EXPOSED_DEVELOPMENT_NOT_CURRENT_MATCHED_TRAINING_CAMPAIGN'}
    storage = {'common_shared_snapshot_bytes': (ASSETS / 'SHARED.json').stat().st_size,
               'codec_file_bytes': (ASSETS / 'CODEC_INPUT.json').stat().st_size,
               'frozen_parameter_file_bytes': {n: (ASSETS / (n + '.json')).stat().st_size
                                               for n in ARMS if n not in ('PARENT', 'B114_FIXED')},
               'scope': 'EXISTING_JSON_ASSETS_NOT_MINIMAL_DEPLOYMENT_OR_RESIDENT_MEMORY'}
    preparation = {'native': 0., 'shuffle': 0., 'jamo_adaptation': 0.}
    for i, d in enumerate(documents):
        raw = [(d['pageid'], [*map(ord, d['text']), 0x110000])]
        t = time.perf_counter(); a = records(raw, parent, counts['native'], native, ns)
        preparation['native'] += time.perf_counter() - t
        t = time.perf_counter(); b = records(raw, parent, counts['shuffle'], mixed, ns)
        preparation['shuffle'] += time.perf_counter() - t
        assert_same_parent(a, b)
        t = time.perf_counter(); j = jamo_records(a, native)
        preparation['jamo_adaptation'] += time.perf_counter() - t
        # Rotate evaluation order across documents without changing any model.
        order = ARMS[i % len(ARMS):] + ARMS[:i % len(ARMS)]
        for name in order:
            model, kind = models[name]; t = time.perf_counter()
            result = model.evaluate(j, derivatives=False) if name == 'JAMO' else score(model, b if name == 'SHUFFLE' else a, kind)
            costs[name] += time.perf_counter() - t
            row = result['documents'][0]
            if row['events'] != len(d['text']) + 1 or not math.isfinite(row['raw_bits']):
                raise ValueError('WHOLE_RAW_EVENTS')
            totals[name].append(row)
        with (out / 'PROGRESS.json').open('w', encoding='utf-8') as f:
            json.dump({'documents_finished': i + 1, 'documents_total': len(documents)}, f)
    comparisons = {name: compare(totals['NATIVE'], totals[name]) for name in ARMS if name != 'NATIVE'}
    strong = ('CONSTANT_WRITE', 'CURRENT_WORD', 'LAST_HAN', 'B114_FIXED', 'PARENT')
    quality = all(comparisons[n]['delta_bpc'] <= -.001 and comparisons[n]['bootstrap_95'][1] < 0 for n in strong)
    rankings = {name: sum(r['raw_bits'] for r in rows) / sum(r['events'] for r in rows) for name, rows in totals.items()}
    # The independent Jamo learner has a different grammar and parameter count.
    result = {'scope': 'FROZEN_MODEL_NEW_DOCUMENT_CONFIRMATION', 'bpc': rankings,
              'comparisons': comparisons, 'quality_gate': quality,
              'glim58_exclusive_causality_proven': False, 'training_runs': 0,
              'matched_capacity': False, 'native_parameters': 317, 'jamo_parameters': 367,
              'Transformer_comparison': False, 'learning_scale_slope_measured': False,
              'raw_documents': len(documents), 'raw_events': sum(r['events'] for r in totals['NATIVE']),
              'setup_wall': setup_wall, 'all_model_load_wall': model_load_wall,
              'historical_training_cost': historical_training, 'storage_accounting': storage,
              'full_goal_achieved': False,
              'remaining_goal_requirements': ['matched_integer_learning_control',
                                               'matched_capacity_representation_causality',
                                               'training_data_scale_campaign',
                                               'contemporary_matched_total_learning_cost',
                                               'general_execution_optimization_comparison'],
              'preparation_wall': preparation, 'score_wall': costs,
              'shared_preparation_not_standalone_arm_benchmark': True,
              'wall': time.perf_counter() - started, 'cpu': time.process_time() - cpu_started,
              'automatic_retry': False, 'per_document': totals}
    load_assets(contract)  # Recheck frozen inputs after every arm has finished.
    with (out / 'RESULT.json').open('x', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)

def sha_text(value):
    return hashlib.sha256(value.encode('utf-8')).hexdigest()

if __name__ == '__main__':
    main()
