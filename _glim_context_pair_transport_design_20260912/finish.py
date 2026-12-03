import hashlib
import json
from pathlib import Path

here = Path(__file__).resolve().parent
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
start = json.loads((here/'START.json').read_text(encoding='utf8'))
result = json.loads((here/'RESULT.json').read_text(encoding='utf8'))
watch = json.loads((here/'WATCH_01_proof.json').read_text(encoding='utf8'))
assert result['status'] == 'PASS_REPRESENTATION_ONLY'
assert result['total_scalar_comparisons'] == 33516
assert watch['exit_code'] == 0 and watch['stopped_for'] is None
assert watch['seconds'] < 20
assert max(watch['peak_working_set_bytes'], watch['peak_pagefile_bytes']) < 128*1024**2
assert all(sha(Path(p)) == value for p,value in start['protected'].items())
assert sha(here/'CONTRACT.md') == start['contract_sha256']
assert sha(here/'proof.py') == start['proof_sha256']
report = here.parent/'GLIM_문맥쌍_변화규칙_새가설_2026-09-12.md'
files = [p for p in here.iterdir() if p.is_file() and p.name != 'COMPLETION.json']
done = {'status':'COMPLETE_DESIGN_AND_REPRESENTATION_CHECK',
        'natural_training_executed':False, 'stage2_percent':83,
        'report':str(report), 'report_sha256':sha(report),
        'artifacts':{p.name:sha(p) for p in files}}
(here/'COMPLETION.json').write_text(json.dumps(done, ensure_ascii=False, indent=2), encoding='utf8')
print(json.dumps({'status':done['status'], 'artifact_count':len(files), 'hashes_verified':True}))
