"""Frozen-only confirmation entry. No train/search imports are called here.

Requires a separately approved concrete input/model contract; development
authorization alone cannot execute this command or establish non-exposure.
"""
import argparse
import json
import time
from pathlib import Path
from run import sha
from campaign import digest, save, score_prior, uncertainty
from core import validate_documents
from serialization import reload, parent_reload, counts_from_rows
from controls import FixedConditional


def confirm(contract_path, output, check=lambda: None, fixture=False):
    contract_path, output = Path(contract_path), Path(output)
    contract = json.loads(contract_path.read_text(encoding='utf-8'))
    if fixture:
        if contract['config']['scope'] != 'IMPLEMENTATION_FIXTURE':
            raise ValueError('FIXTURE_SCOPE_REQUIRED')
    else:
        auth = json.loads(Path(contract['authorization']).read_text(encoding='utf-8'))
        if auth.get('approved') is not True or auth.get('contract_sha256') != sha(contract_path):
            raise ValueError('CONFIRMATION_REQUIRES_SEPARATE_CURRENT_APPROVAL')
        if contract['nonexposure_declaration'] is not True:
            raise ValueError('UNEXPOSED_INPUT_PROVENANCE_REQUIRED')
        if output.resolve() != Path(contract['output']).resolve():
            raise ValueError('APPROVED_CONFIRMATION_OUTPUT_BINDING_MISMATCH')
    frozen_folder = Path(contract['frozen_folder'])
    if sha(frozen_folder / 'FREEZE.json') != contract['freeze_sha256']:
        raise ValueError('FROZEN_MODEL_CONTRACT_CHANGED')
    for name, expected in contract['source_hashes'].items():
        if sha(Path(__file__).parent / name) != expected:
            raise ValueError('SOURCE_CHANGED')
    if not fixture and sha(contract['input_path']) != contract['input_sha256']:
        raise ValueError('CONFIRMATION_INPUT_CHANGED')
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'RESULT.json').exists():
        raise ValueError('CONFIRMATION_ALREADY_STARTED')
    start = json.loads((output / 'START.json').read_text(encoding='utf-8'))
    if start['contract_sha256'] != sha(contract_path):
        raise ValueError('CURRENT_SUPERVISED_START_REQUIRED')
    save(output / 'CHILD_START.json', {'contract_sha256': sha(contract_path), 'fixture': fixture})
    raw = {'documents': [{'doc': 'e', 'y': [0xAC09, 32, 0xAC0A, 0x110000]},
                         {'doc': 'f', 'y': [0xAC0B, 33, 0xAC0C, 0x110000]}]} if fixture else json.loads(Path(contract['input_path']).read_text(encoding='utf-8'))
    docs = [(row['doc'], row['y']) for row in raw['documents']]
    validate_documents(docs)
    frozen = json.loads((frozen_folder / 'FREEZE.json').read_text(encoding='utf-8'))
    if fixture and frozen['config']['scope'] != 'IMPLEMENTATION_FIXTURE':
        raise ValueError('NATURAL_FROZEN_MODEL_NOT_ALLOWED_IN_FIXTURE')
    exposure = set(frozen['exposed_document_digests']) | set(contract['prior_exposed_document_digests'])
    if any(digest(ys) in exposure for _, ys in docs):
        raise ValueError('EXPOSED_CONTENT_CANNOT_BE_CONFIRMATION')
    # Exact-duplicate checking does not certify near-duplicate or corpus exposure.
    models = {}
    for arm, expected in frozen['models'].items():
        payload = json.loads((frozen_folder / (arm + '.json')).read_text(encoding='utf-8'))
        if digest(payload) != expected:
            raise ValueError('FROZEN_PAYLOAD_CHANGED')
        if arm == 'FIXED_CONTROLS':
            parent = parent_reload(payload['parent'])
            conditional = FixedConditional.from_snapshot(parent,
                        [counts_from_rows(rows) for rows in payload['conditional_counts']], payload['tau'])
        else:
            models[arm] = reload(payload)
    check()
    scores = {arm: model.score(docs, check) for arm, model in models.items()}
    scores['PARENT'] = score_prior(parent, docs, check)
    scores['B114_FIXED'] = score_prior(conditional, docs, check)
    events = sum(len(ys) for _, ys in docs)
    bpcs = {arm: sum(row['bits'] for row in rows) / events for arm, rows in scores.items()}
    controls = ['ROOT', 'READ_ONLY', 'ONE_STEP', 'RESET', 'PARENT', 'B114_FIXED']
    ci = uncertainty(scores, controls)
    representation_ci = uncertainty(scores, ['JAMO', 'INTEGER'])
    gain = frozen['config']['minimum_bpc_gain']
    passed = all(bpcs['NATIVE'] <= bpcs[arm] - gain for arm in controls) and ci[1] < 0
    representation_passed = all(bpcs['NATIVE'] <= bpcs[arm] - gain for arm in ['JAMO', 'INTEGER']) and representation_ci[1] < 0
    result = {'scope': 'IMPLEMENTATION_FIXTURE' if fixture else 'FROZEN_CONFIRMATION_DECLARED_UNEXPOSED', 'scores': scores, 'bpc': bpcs,
              'strongest_quality_control_document_ci': ci, 'registered_quality_gate': passed,
              'representation_document_ci': representation_ci,
              'registered_representation_gate': representation_passed,
              'new_training': 0, 'new_search': 0, 'stage2_automatic_completion': False,
              'nonexposure_is_provenance_declaration_not_automatic_proof': True,
              'transformer_comparison': False, 'input_sha256': contract['input_sha256']}
    check()
    save(output / 'RESULT.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--contract', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--fixture', action='store_true')
    args = parser.parse_args()
    configuration = json.loads(Path(args.contract).read_text(encoding='utf-8'))
    wall, cpu = time.monotonic(), time.process_time()
    def check():
        limits = configuration['limits']
        if time.monotonic() - wall >= limits['wall_seconds'] or time.process_time() - cpu >= limits['cpu_seconds']:
            raise TimeoutError('CONFIRMATION_CUMULATIVE_TIME_CAP')
        if sum(p.stat().st_size for p in Path(args.output).iterdir() if p.is_file()) >= limits['disk_bytes']:
            raise RuntimeError('CONFIRMATION_DISK_CAP')
    confirm(args.contract, args.output, check, args.fixture)
    save(Path(args.output) / 'PROCESS_COST.json', {'wall': time.monotonic() - wall,
                                                'cpu': time.process_time() - cpu})
