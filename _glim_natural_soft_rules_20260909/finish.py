"""Finalize the evidence manifest; no training or probability evaluation."""
import hashlib
import json
import re
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p): return json.loads(Path(p).read_text(encoding='utf8'))


def main():
    assert not (HERE/'COMPLETION.json').exists()
    r,a,lock=map(load,(HERE/'RESULT.json',HERE/'INDEPENDENT_AUDIT.json',HERE/'MODEL_LOCK.json'))
    assert a['status']=='PASS_INDEPENDENT_SCALAR_COUNTS_PROBABILITIES_AND_SELECTION'
    assert sha(HERE/'RESULT.json')==a['result_sha256']
    assert sha(HERE/'MODEL_LOCK.json')==r['model_lock_sha256']
    for filename,h in lock['frozen_files'].items(): assert sha(HERE/filename)==h
    for filename,h in lock['source_sha256'].items(): assert sha(HERE/filename)==h
    for filename,h in lock['protected'].items(): assert sha(filename)==h
    records={p.name:load(p) for p in HERE.glob('WATCH_*.json') if not p.stem.endswith('_START')}
    assert len(records)==4
    for item in records.values():
        assert item['exit_code']==0 and not item['stopped_for']
        assert item['seconds'] <= item['seconds_limit']
        assert max(item['peak_working_set_bytes'],item['max_sampled_private_bytes'],item['peak_pagefile_bytes']) <= item['memory_limit']
    elapsed=sum(v['seconds'] for v in records.values())
    assert elapsed<300
    report=ROOT/'GLIM_자연문장_확률비트규칙_CPU결과_2026-09-09.md'
    links=re.findall(r'\]\((D:/[^)]+)\)',report.read_text(encoding='utf8'))
    assert len(links)==7
    assert all(Path(p).exists() or Path(p)==HERE/'COMPLETION.json' for p in links)
    for split in ('TRAIN','CAL','TEST'):
        lines=(HERE/(split+'.jsonl')).read_text(encoding='utf8').splitlines()
        assert not any(json.loads(line)['text'] and not json.loads(line)['text'].strip() for line in lines)
    inventory={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in HERE.iterdir()
               if p.is_file() and not p.name.startswith('WATCH_05_')}
    output=dict(execution_status='COMPLETE_NATURAL_SOFT_BIT_RULE_DIAGNOSTIC',
        scientific_verdict='LIMITED_SIGNAL',breakthrough_candidate_adopted=False,
        natural_BASE_signal=r['natural_signal_pass'],TRUE_vs_SHUFFLE_signal=r['true58_comparisons']['SHUFFLE58']['pass_signal'],
        true58_specific_signal=r['true58_specific_signal_pass'],relation_contribution_demonstrated=False,
        matched_quality_cost_gain=False,research_goal_achieved=False,transformer_compared=False,
        gpu_runs=0,external_model_calls=0,earlier_sealed_experiment_reruns=0,
        verified_probabilities=a['verified_full_raw_and_eos_probabilities'],
        four_experimental_processes_seconds=elapsed,experimental_resource_records=records,
        final_metadata_watch_record='WATCH_05_finish.json',
        report=dict(path=str(report),sha256=sha(report),bytes=report.stat().st_size,local_links_checked=len(links)),
        permanent_audit_sha256=sha(ROOT/'GLIM_새알고리즘_발명전_성공실패_영구감사_2026-08-27.md'),
        artifact_bytes_before_completion=sum(v['bytes'] for v in inventory.values()),artifacts=inventory,
        next_requirement='Preserve learned joint character-context relations while sharing candidate computation; no next algorithm is yet validated.')
    encoded=json.dumps(output,ensure_ascii=False,indent=2)+'\n'
    assert output['artifact_bytes_before_completion']+len(encoded.encode('utf8'))+report.stat().st_size < 16*1024**2
    with (HERE/'COMPLETION.json').open('x',encoding='utf8') as f: f.write(encoded)
    assert all(Path(p).exists() for p in links)
    print(json.dumps({k:output[k] for k in ('execution_status','scientific_verdict','research_goal_achieved',
        'four_experimental_processes_seconds','artifact_bytes_before_completion')}))


if __name__=='__main__': main()
