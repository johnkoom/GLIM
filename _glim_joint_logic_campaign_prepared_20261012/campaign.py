"""Integrated fit/freeze/reload/evaluation. Called only by an authorized runner."""
import hashlib
import json
import math
import time
import random
from pathlib import Path
from core import Codec, Model, Parent, Program, Store, START, advance, learn, validate_documents
from controls import FixedConditional
from representations import JamoCodec, IntegerCodec, feature_bank
from serialization import freeze, reload


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def save(path, value):
    # Exclusive creation prevents silently replacing frozen or prior results.
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True)
        stream.write('\n')


def score_prior(prior, documents, check):
    rows = []
    for name, ys in documents:
        history = (START, START, (), ())
        bits = 0.0
        for t, y in enumerate(ys):
            if t % 256 == 0:
                check()
            bits -= math.log2(prior.probability(history, y))
            history = advance(history, y)
        rows.append({'doc': name, 'events': len(ys), 'bits': bits})
    return rows


def uncertainty(scores, controls, draws=2000, seed=20261013):
    """Paired document resampling; strongest control is chosen per draw."""
    rng = random.Random(seed)
    primary = scores['NATIVE']
    if len(primary) < 2:
        raise ValueError('MULTIPLE_EVALUATION_DOCUMENTS_REQUIRED')
    samples = []
    for _ in range(draws):
        ids = [rng.randrange(len(primary)) for _ in primary]
        events = sum(primary[i]['events'] for i in ids)
        candidate = sum(primary[i]['bits'] for i in ids)
        best = min(sum(scores[arm][i]['bits'] for i in ids) for arm in controls)
        samples.append((candidate - best) / events)
    samples.sort()
    return [samples[int(.025 * draws)], samples[min(draws - 1, int(.975 * draws))]]


def bundle(train, evaluation, native_codes, output, config, check=lambda: None):
    validate_documents(train)
    validate_documents(evaluation)
    if {d for d, _ in train} & {d for d, _ in evaluation}:
        raise ValueError('TRAIN_EVAL_DOCUMENT_OVERLAP')
    if {digest(ys) for _, ys in train} & {digest(ys) for _, ys in evaluation}:
        raise ValueError('TRAIN_EVAL_CONTENT_OVERLAP')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'FREEZE.json').exists() or (output / 'RESULT.json').exists():
        raise ValueError('BUNDLE_ALREADY_FROZEN_OR_TERMINAL')
    codecs = {'NATIVE': Codec(native_codes), 'JAMO': JamoCodec(), 'INTEGER': IntegerCodec()}
    programs, metadata, times, frozen = {}, {}, {}, {}
    width, tau = config['width'], config['tau']
    # No evaluation labels or features are used until every model is frozen.
    for arm, representation, one_step in [('NATIVE', 'NATIVE', False),
                                          ('JAMO', 'JAMO', False),
                                          ('INTEGER', 'INTEGER', False),
                                          ('ONE_STEP', 'NATIVE', True)]:
        check()
        wall, cpu = time.monotonic(), time.process_time()
        codec = codecs[representation]
        bank = feature_bank(codec, train)
        def progress(row):
            check()
            with (output / 'SEARCH.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps({'arm': arm, **row}, sort_keys=True) + '\n')
        program, info = learn(train, codec, bank, width=width,
                              rounds=config['rounds'], candidate_cap=config['candidate_cap'],
                              seconds=config['search_seconds'], tau=tau, one_step=one_step,
                              progress=progress)
        check()
        model = Model(program, train, codec, tau, one_step=one_step)
        payload = freeze(model)
        save(output / (arm + '.json'), payload)
        restored = reload(json.loads((output / (arm + '.json')).read_text(encoding='utf-8')))
        if digest(freeze(restored)) != digest(payload):
            raise ValueError('MODEL_RELOAD_PAYLOAD_CHANGED')
        programs[arm] = restored
        frozen[arm] = digest(payload)
        metadata[arm] = {**info, 'feature_count': len(bank), 'state_width': width,
                         'observational_width': codec.width, 'description_bits': program.description_bits()}
        times[arm] = {'wall': time.monotonic() - wall, 'cpu': time.process_time() - cpu}
    # ROOT is the same histogram recalibration without usable recurrent state.
    root = Model(Program(width), train, codecs['NATIVE'], tau)
    bank = feature_bank(codecs['NATIVE'], train)
    # Fixed observed-bit store is declared without selection on evaluation data.
    fixed = Program(width, (Store(0, 1 << 58, 0, bank[0]),), 1)
    read_only = Model(fixed, train, codecs['NATIVE'], tau)
    primary = programs['NATIVE']
    reset = Model(primary.program, train, primary.codec, tau, reset=True)
    for arm, model in [('ROOT', root), ('READ_ONLY', read_only), ('RESET', reset)]:
        check()
        payload = freeze(model)
        save(output / (arm + '.json'), payload)
        programs[arm] = reload(json.loads((output / (arm + '.json')).read_text(encoding='utf-8')))
        frozen[arm] = digest(payload)
    # Complete snapshots for both strong fixed controls are stored before scoring.
    parent = Parent(train)
    conditional = FixedConditional(train, tau)
    from serialization import parent_payload, parent_reload, counts_from_rows
    control_payload = {'parent': parent_payload(parent), 'tau': tau,
                       'conditional_counts': [sorted(c.items()) for c in conditional.counts]}
    save(output / 'FIXED_CONTROLS.json', control_payload)
    frozen['FIXED_CONTROLS'] = digest(control_payload)
    saved_controls = json.loads((output / 'FIXED_CONTROLS.json').read_text(encoding='utf-8'))
    if digest(saved_controls) != frozen['FIXED_CONTROLS']:
        raise ValueError('CONTROL_RELOAD_PAYLOAD_CHANGED')
    parent = parent_reload(saved_controls['parent'])
    conditional = FixedConditional.from_snapshot(parent,
                  [counts_from_rows(rows) for rows in saved_controls['conditional_counts']], saved_controls['tau'])
    save(output / 'FREEZE.json', {'models': frozen, 'train_sha256': digest(train),
                                  'config': config, 'selection': metadata,
                                  'exposed_document_digests': [digest(ys) for _, ys in train + evaluation]})
    check()
    scores = {arm: model.score(evaluation, check) for arm, model in programs.items()}
    scores['PARENT'] = score_prior(parent, evaluation, check)
    scores['B114_FIXED'] = score_prior(conditional, evaluation, check)
    events = sum(len(ys) for _, ys in evaluation)
    bpcs = {arm: sum(r['bits'] for r in rows) / events for arm, rows in scores.items()}
    quality_controls = ['ROOT', 'READ_ONLY', 'ONE_STEP', 'RESET', 'PARENT', 'B114_FIXED']
    quality = all(bpcs['NATIVE'] <= bpcs[c] - config['minimum_bpc_gain'] for c in quality_controls)
    structure = all(bpcs['NATIVE'] <= bpcs[c] - config['minimum_bpc_gain'] for c in ['JAMO', 'INTEGER'])
    quality_ci = uncertainty(scores, quality_controls)
    representation_ci = uncertainty(scores, ['JAMO', 'INTEGER'])
    result = {'status': 'COMPLETE', 'scope': config['scope'], 'scores': scores, 'bpc': bpcs,
              'quality_point_gate': quality, 'representation_point_gate': structure,
              'quality_document_ci': quality_ci, 'representation_document_ci': representation_ci,
              'quality_gate': quality and quality_ci[1] < 0,
              'representation_gate': structure and representation_ci[1] < 0,
              'independent_confirmation': False, 'stage2_complete': False,
              'full_transformer_goal_complete': False, 'arm_cost': times,
              'model_bytes': {name: (output / (name + '.json')).stat().st_size for name in programs},
              'selection': metadata, 'evaluation_sha256': digest(evaluation),
              'limitations': ['resampled_development_not_independent_confirmation', 'representation_capacity_not_equal',
                              'limited_greedy_search', 'B115_not_included', 'full_process_cost_in_watch_report']}
    check()
    save(output / 'RESULT.json', result)
    return result
