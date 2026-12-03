"""Original dense29 reference with matching truncation; no training or model selection."""
import time
START=time.perf_counter()
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import sys,json,math,hashlib,gzip,pickle,importlib.util,statistics
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'output'
from check_v2 import dense_reference
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    c=json.loads((HERE/'CONTRACT.json').read_text(encoding='utf-8'))
    assert all(sha(Path(p))==h for p,h in c['inputs'].items())
    assert all(sha(HERE/p)==h for p,h in c['sources'].items())
    watch=json.loads((OUT/'WATCH.json').read_text(encoding='utf-8'));assert watch['status']=='COMPLETE'
    oldfile=ROOT/'_glim_field_credit_campaign_20261014/case.py';sys.path.insert(0,str(oldfile.parent))
    spec=importlib.util.spec_from_file_location('original_case_reference',oldfile);old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    book=json.loads(Path(c['codec']).read_text(encoding='utf-8'))
    docs=[json.loads(s) for s in Path(c['documents']).read_text(encoding='utf-8').splitlines() if s.strip()]
    docs=[d for d in docs if d['partition']!='TRAIN'];assert len(docs)==len({d['pageid'] for d in docs})==88
    raw=[(d['pageid'],[ord(ch) for ch in d['text']]+[0x110000]) for d in docs]
    events=np.asarray([len(v) for identity,v in raw]);assert events.sum()==106147
    results=[];checks=[];identity_bits={};saved_controls={}
    for controller in ('NATIVE','JAMO'):
        with gzip.open(c['frozen_models'][controller],'rb') as f:saved=pickle.load(f)
        ns=old.namespace(book,controller);codec=old.FieldCodec(book) if controller=='NATIVE' else old.DirectCodec(book,'JAMO')
        prepared=old.records(raw,saved['parent'],saved['relations'],codec,ns)
        compiled=old.compile_set(prepared,controller,'SPARSE',book,old.FieldPlan(book))
        exact,exact_doc,_=dense_reference(compiled,np.asarray(saved['theta']),0)
        pruned,pruned_doc,removed=dense_reference(compiled,np.asarray(saved['theta']),c['epsilon'])
        original=json.loads(Path(c['frozen_scores'][controller]).read_text(encoding='utf-8'))['scores']
        byid={r['doc']:r for split in ('DEV','CONF') for r in original[split]}
        assert set(byid)=={d['pageid'] for d in docs}
        for (identity,values),bits in zip(raw,exact_doc):
            assert byid[identity]['events']==len(values) and abs(byid[identity]['raw_bits']-bits)<=1e-8
        saved_controls[controller]=exact_doc
        del prepared,compiled,saved
        for record in c['order']:
            if record[0]!=controller:continue
            name='_'.join(map(str,record));folder=OUT/name
            r=json.loads((folder/'RESULT.json').read_text(encoding='utf-8'))
            w=json.loads((OUT/(name+'.watch.json')).read_text(encoding='utf-8'))
            r['work_wall_seconds']=r['work_finished_perf_counter']-w['started_perf_counter']
            assert 0<r['work_wall_seconds']<=w['wall_seconds']
            with gzip.open(folder/'PROBABILITIES.pkl.gz','rb') as f:actual=pickle.load(f)
            target=pruned if r['mode']=='PRUNE' else exact
            error=max(abs(a-b) for a,b in zip(actual,target));assert len(actual)==len(target)==106147 and error<=1e-12
            target_docs=pruned_doc if r['mode']=='PRUNE' else exact_doc
            assert len(r['documents'])==88
            for row,(identity,values),bits in zip(r['documents'],raw,target_docs):
                assert row['id']==identity and row['events']==len(values) and abs(row['bits']-bits)<=1e-8
            if r['mode']=='PRUNE':
                assert abs(r['diagnostics']['removed_mass_sum']-removed)<=1e-8
                assert r['diagnostics']['removed_mass_max']<=c['epsilon']+1e-12
            key=(controller,r['mode'])
            current=np.asarray([r['bits'] for r in r['documents']])
            if key in identity_bits:assert np.max(np.abs(identity_bits[key]-current))<=1e-8
            else:identity_bits[key]=current
            checks.append({'case':name,'probability_comparisons':len(actual),'max_error':error});results.append(r)
    medians={}
    for controller in ('NATIVE','JAMO'):
        for kind in ('GLIM','PACKED','INTEGER'):
            for mode in ('DENSE','EXACT_ACTIVE','PRUNE'):
                rows=[r for r in results if (r['controller'],r['kind'],r['mode'])==(controller,kind,mode)]
                assert len(rows)==3
                medians[f'{controller}_{kind}_{mode}']={'wall':statistics.median(r['work_wall_seconds'] for r in rows),
                    'cpu':statistics.median(r['work_cpu_seconds'] for r in rows),'bpc':rows[0]['bpc'],
                    'mean_support':rows[0]['diagnostics']['source_support_sum']/106147,
                    'route_computations':rows[0]['diagnostics']['route_computations'],'model_bytes':rows[0]['model_bytes']}
    rng=np.random.default_rng(2026102002);draws=rng.integers(0,88,size=(1000,88))
    differences={}
    for controller in ('NATIVE','JAMO'):
        delta=identity_bits[controller,'PRUNE']-np.asarray(saved_controls[controller])
        values=delta[draws].sum(axis=1)/events[draws].sum(axis=1)
        differences[controller]={'point':float(delta.sum()/events.sum()),'ci95':np.quantile(values,[.025,.975]).tolist()}
    control_names=[k for k in medians if k.startswith('JAMO_') and not k.endswith('_PRUNE')]
    strongest=min(control_names,key=lambda k:medians[k]['wall'])
    primary=medians['JAMO_GLIM_PRUNE'];full=medians[strongest]
    wallratio=primary['wall']/full['wall'];cpuratio=primary['cpu']/full['cpu']
    passed=wallratio<=.8 and cpuratio<=1.1 and differences['JAMO']['ci95'][1]<=.002
    compact=[k for k in medians if k.startswith('JAMO_') and k.endswith('_PRUNE') and not k.startswith('JAMO_GLIM_')]
    fastest_compact=min(compact,key=lambda k:medians[k]['wall'])
    physical_cost_only=primary['wall']<=.8*medians[fastest_compact]['wall'] and primary['cpu']<=1.1*medians[fastest_compact]['cpu']
    physical=physical_cost_only and differences['JAMO']['ci95'][1]<=.002
    verdict='DEVELOPMENT_INFERENCE_SIGNAL_REQUIRES_UNSEEN_CONFIRMATION' if passed else 'NO_GAIN_IN_PRUNED_BELIEF_DEVELOPMENT_SCOPE'
    value={'verdict':verdict,'medians':medians,'quality_delta_prune_minus_full':differences,
           'strongest_exact_cost_control':strongest,'primary_wall_ratio':wallratio,'primary_cpu_ratio':cpuratio,
           'common_algorithm_development_gate':bool(passed),'native_physical_gate':bool(physical),
           'native_physical_cost_only_gate':bool(physical_cost_only),
           'fastest_compact_prune':fastest_compact,'independent_probability_audit':checks,
           'evaluation_documents':88,'evaluation_events':106147,'prior_exposed':True,'breakthrough':False,
           'cpu_self_seconds':time.process_time(),'audit_wall_seconds':time.perf_counter()-START}
    with (OUT/'AUDIT_RESULT.json').open('x',encoding='utf-8') as f:json.dump(value,f,indent=2)
    lines=['# 희소 posterior 전체 추론 개발 결과','',verdict,'','| controller / 입력 / 실행 | 전체 처리 초 | CPU 초 | BPC | 평균 support |','|---|---:|---:|---:|---:|']
    for name,row in medians.items():lines.append(f'| {name} | {row["wall"]:.3f} | {row["cpu"]:.3f} | {row["bpc"]:.9f} | {row["mean_support"]:.3f} |')
    lines+=['',f'주비교: JAMO controller·GLIM입력 PRUNE / {strongest}, 경과비 {wallratio:.4f}, CPU비 {cpuratio:.4f}.',
            f'PRUNE-FULL BPC차 {differences}.','일반 알고리즘의 개발 이득과 native물리배치 추가 이득을 구분한다. 기존 학습θ는 동결했고 추론 파이프라인 비용이며 학습 포함 전체 비용이 아니다.',
            '독립 dense29 참조가 같은 절단을 수행한 결과와 비교했다. FULL과 PRUNE의 수치 차이는 품질 평가 대상이며 정확동치라고 하지 않는다.',
            '기존216문서 중88평가문서106147사건의 노출 개발 결과다. 개발양성이어도 미노출 확인·재현·사후 검토 전 획기적 결과가 아니다. 상시 GOAL은 묶음 종료로 완료하지 않는다.',
            '사후 루미·레드팀 검토 대기.','', '| 단계 | 상태 |','|---|---|','| ① | 기존 완료 판정 |','| ② | 구현2/2·효과0/2 |','| ③ | 대기 |','| ④ | 대기 |','| ⑤ | 대기 |','| ⑥ | 대기 |','전체달성률 산정불가.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'verdict':verdict,'wall_ratio':wallratio,'quality_delta':differences['JAMO']}))
if __name__=='__main__':main()
