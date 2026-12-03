"""Evidence manifest finalization only; no experiments or model updates."""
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
    start=load(HERE/'START.json'); r=load(HERE/'RESULT.json'); a=load(HERE/'INDEPENDENT_AUDIT.json')
    assert a['status']=='PASS_INDEPENDENT_PACKED_JOINT_COUNTS_AND_QUERY_AUDIT'
    assert sha(HERE/'RESULT.json')==a['result_sha256']
    assert sha(HERE/'CONTRACT.md')==start['contract_sha256']
    assert all(sha(p)==h for p,h in start['protected'].items())
    assert all(sha(HERE/p)==h for p,h in start['sources'].items())
    assert all(sha(HERE/p)==h for p,h in a['evidence_sha256'].items())
    records={p.name:load(p) for p in HERE.glob('WATCH_*.json') if not p.stem.endswith('_START')}
    assert len(records)==2
    for v in records.values():
        assert v['exit_code']==0 and v['stopped_for'] is None and v['seconds']<=v['seconds_limit']
        assert max(v['peak_working_set_bytes'],v['max_sampled_private_bytes'],v['peak_pagefile_bytes'])<=v['memory_limit']
    elapsed=sum(v['seconds'] for v in records.values()); assert elapsed<180
    report=ROOT/'GLIM_공동관계_비트집계_CPU결과_2026-09-09.md'
    links=re.findall(r'\]\((D:/[^)]+)\)',report.read_text(encoding='utf8'))
    assert len(links)==7
    assert all(Path(p).exists() or Path(p)==HERE/'COMPLETION.json' for p in links)
    inventory={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in HERE.iterdir()
               if p.is_file() and not p.name.startswith('WATCH_03_')}
    result=dict(execution_status='COMPLETE_EXACT_JOINT_BIT_SUM_DIAGNOSTIC',scientific_verdict='NO_GAIN_IN_SCOPE',
        joint_frequency_preservation=True,integer_update_and_aligned_merge=True,
        natural_backend_adopted=r['natural_backend_adopted'],true58_specific_cost_pass=r['true58_specific_cost_pass'],
        synthetic_dense_versus_scan_signal_only=True,new_predictive_law=False,
        new_raw_lm_evaluation=False,transformer_compared=False,research_goal_achieved=False,
        exact_query_answers=a['verified_natural_query_answers'],exact_prediction_formula_checks=a['prior_prediction_formula_checks'],
        measured_experimental_child_seconds=elapsed,experimental_resources=records,
        final_metadata_watch='WATCH_03_finish.json',gpu_runs=0,external_model_calls=0,
        report=dict(path=str(report),sha256=sha(report),local_file_links_checked=len(links)),
        permanent_audit_sha256=sha(ROOT/'GLIM_새알고리즘_발명전_성공실패_영구감사_2026-08-27.md'),
        artifacts=inventory,artifact_bytes_before_completion=sum(v['bytes'] for v in inventory.values()))
    text=json.dumps(result,ensure_ascii=False,indent=2)+'\n'
    assert result['artifact_bytes_before_completion']+len(text.encode('utf8'))+report.stat().st_size<8*1024**2
    with (HERE/'COMPLETION.json').open('x',encoding='utf8') as f: f.write(text)
    assert all(Path(p).exists() for p in links)
    print(json.dumps({k:result[k] for k in ('execution_status','scientific_verdict','research_goal_achieved',
         'measured_experimental_child_seconds','artifact_bytes_before_completion')}))


if __name__=='__main__': main()
