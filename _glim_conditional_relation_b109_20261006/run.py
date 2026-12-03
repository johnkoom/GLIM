import json
import time
import core as c
import fixtures as f

c.verify()
start = time.perf_counter()
fixture = f.fixtures()
c.save('FIXTURES.json', fixture)
models = {}
for name, fs in fixture.items():
    data = c.rows(fs['FIT'])
    models[name] = {}
    for kind, representation in [('LEXICAL', 'TRUE'), ('ABSOLUTE', 'TRUE'),
                                 ('RELATIVE', 'TRUE'), ('RELATIVE', 'JAMO')]:
        key = kind+'_'+representation
        models[name][key] = c.fit(data, f.parent, kind, representation)
c.save('MODELS.json', models)
c.save('MODEL_FREEZE.json', {'model_sha256': c.sha(c.HERE/'MODELS.json'),
                           'fixtures_sha256': c.sha(c.HERE/'FIXTURES.json'),
                           'probe_scoring_started': False})
results = {}
for name, fs in fixture.items():
    results[name] = {}
    fit, probe = c.rows(fs['FIT']), c.rows(fs['PROBE'])
    for key, model in models[name].items():
        root = c.root_model(model)
        results[name][key] = {'FIT_loss': c.score(model, fit, f.parent),
                             'PROBE_loss': c.score(model, probe, f.parent),
                             'PROBE_gain_vs_root_bits': c.score(root, probe, f.parent)-c.score(model, probe, f.parent),
                             'model_compact_bytes': c.compact_bytes(model),
                             'split_trace': model['trace']}
checks = {
    'positive_new_context_gain': results['POSITIVE']['RELATIVE_TRUE']['PROBE_gain_vs_root_bits'] > 0,
    'conflict_new_source_gain': results['CONFLICT']['RELATIVE_TRUE']['PROBE_gain_vs_root_bits'] > 0,
    'negative_no_splits': not models['NEGATIVE']['RELATIVE_TRUE']['trace'],
    'model_frozen_unchanged': c.sha(c.HERE/'MODELS.json') == json.loads((c.HERE/'MODEL_FREEZE.json').read_text())['model_sha256'],
}
c.save('RESULT.json', {'status': 'PASS_SYNTHETIC_CONDITIONAL_PARTITION_SCOPE' if all(checks.values()) else 'COMPONENT_GATE_FAILED',
                       'checks': checks, 'results': results, 'seconds_internal': time.perf_counter()-start,
                       'natural_training': 0, 'natural_evaluation': 0, 'GLIM_ownership_claim': False,
                       'scope': 'Synthetic full successor/boundary partition and target-blind routing only; finite fixture parent, no whole Unicode natural LM connection'})
print(json.dumps({'checks': checks, 'results': {n: {k: v['PROBE_gain_vs_root_bits'] for k,v in arms.items()} for n,arms in results.items()}}))
