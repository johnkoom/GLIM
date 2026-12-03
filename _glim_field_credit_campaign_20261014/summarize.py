"""Saved evidence audit and cost verdict, called within the campaign supervisor."""
import json,math
from pathlib import Path
import numpy as np

def summarize(out,contract,jobs):
    records={};rows=[];gates=[]
    for stage in contract['stages']:
        data={}
        for name in contract['cases']:
            folder=out/f'stage_{stage}'/name
            fit=json.loads((folder/'FIT.json').read_text(encoding='utf-8'))
            scores=json.loads((folder/'SCORES.json').read_text(encoding='utf-8'))
            stages_jobs=[j for j in jobs if j['stage']==stage and j['case']==name]
            bpc={split:math.fsum(x['raw_bits'] for x in scores['scores'][split])/sum(x['events'] for x in scores['scores'][split]) for split in ('DEV','CONF')}
            row={'stage':stage,'case':name,'lifecycle_wall_seconds':sum(j['wall_seconds'] for j in stages_jobs),'sampled_lifecycle_child_cpu_seconds':sum(j['sampled_child_cpu_seconds'] for j in stages_jobs),'lifecycle_child_peak_rss_bytes':max(j['sampled_child_peak_rss'] for j in stages_jobs),'training_compiled_array_bytes':fit['compiled_array_bytes'],'model_file_bytes':fit['model_file_bytes'],'training_state_file_bytes':fit['training_state_file_bytes'],'accepted_updates':fit['fit']['accepted_updates'],'gradient_evaluations':fit['fit']['gradient_evaluations'],'fit_termination':fit['fit']['termination'],'bpc':bpc,'convergence_proven':fit['fit']['convergence_proven']}
            rows.append(row);data[name]=(fit,scores,row)
        base_fit,base_scores,base_row=data['NATIVE_SPARSE']
        for name,(fit,scores,row) in data.items():
            assert fit['train_events']==base_fit['train_events'],'TRAIN_EVENT_ALIGNMENT'
            for split in ('DEV','CONF'):
                assert [(x['doc'],x['events']) for x in base_scores['scores'][split]]==[(x['doc'],x['events']) for x in scores['scores'][split]],'ALL_ARMS_SCORE_ALIGNMENT'
            if name=='JAMO_SPARSE':continue
            difference=float(np.max(np.abs(np.asarray(fit['theta'])-np.asarray(base_fit['theta']))))
            max_loss=0.;max_bpc=0.
            for split in ('DEV','CONF'):
                a,b=base_scores['scores'][split],scores['scores'][split]
                assert [(x['doc'],x['events']) for x in a]==[(x['doc'],x['events']) for x in b],'SCORE_ALIGNMENT'
                max_loss=max(max_loss,max(abs(x['raw_bits']-y['raw_bits']) for x,y in zip(a,b)))
                max_bpc=max(max_bpc,abs(base_row['bpc'][split]-row['bpc'][split]))
            same_work=fit['fit']['accepted_updates']==base_fit['fit']['accepted_updates']==contract['accepted_updates'] and fit['fit']['gradient_evaluations']==base_fit['fit']['gradient_evaluations']
            trace_difference=max(abs(a-b) for a,b in zip(fit['fit']['loss_trace'],base_fit['fit']['loss_trace'])) if len(fit['fit']['loss_trace'])==len(base_fit['fit']['loss_trace']) else None
            exact=same_work and trace_difference is not None and trace_difference<=contract['same_path_loss_trace_tolerance'] and difference<=contract['same_path_theta_tolerance'] and max_loss<=contract['same_path_document_bits_tolerance'] and max_bpc<=contract['same_path_bpc_tolerance']
            gates.append({'stage':stage,'case':name,'same_work_completed':same_work,'theta_max_difference':difference,'document_bits_max_difference':max_loss,'bpc_max_difference':max_bpc,'loss_trace_max_difference':trace_difference,'same_function_same_training_path_gate':bool(exact)})
        records[str(stage)]={'cases':{k:{'fit':v[0],'scores':v[1]} for k,v in data.items()}}
    primary=contract['primary_stage'];lookup={(r['stage'],r['case']):r for r in rows}
    a,b=lookup[primary,'NATIVE_FIELD'],lookup[primary,'NATIVE_SPARSE']
    def cost_pass(candidate,baseline):
        wall=candidate['lifecycle_wall_seconds']/baseline['lifecycle_wall_seconds']
        rss=candidate['lifecycle_child_peak_rss_bytes']/baseline['lifecycle_child_peak_rss_bytes']
        return {'wall_ratio':wall,'rss_ratio':rss,'cost_gate':wall<=.8 or rss<=.8 and wall<=1.1}
    generic=cost_pass(a,b)
    exact_gate=all(g['same_function_same_training_path_gate'] for g in gates if g['stage']==primary)
    physical={name:cost_pass(a,lookup[primary,name]) for name in ('INTEGER_FIELD','PACKED_FIELD')}
    verdict='INCONCLUSIVE_TRAINING_PATH_OR_NUMERIC_EQUIVALENCE' if not exact_gate else 'LIMITED_EXACT_EXECUTION_GAIN' if generic['cost_gate'] else 'NO_WHOLE_PIPELINE_GAIN_AT_REGISTERED_PRIMARY_SCALE'
    result={'scientific_verdict':verdict,'scope':'ONE_ORDER_FIXED_4_UPDATE_EXPOSED_DATA_EXACT_CREDIT_AND_LIFECYCLE_COST','rows':rows,'same_function_gates':gates,'primary_generic_optimization':generic,'primary_native_vs_equally_optimized_physical_controls':physical,'physical_native_cost_gate':exact_gate and all(v['cost_gate'] for v in physical.values()),'all_models_frozen_before_any_evaluation':True,'independent_quality_confirmation':False,'new_relation_learning':False,'Transformer_comparison':False,'whole_goal_complete':False,'new_fits':len(rows),'automatic_retry':False,'records':records}
    with (out/'RESULT.json').open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False)
    lines=['# 필드 단위 정확 Credit의 전체 실행 비용', '',f"판정: {verdict}", '', '현재 Native 함수·계수·L2·동일 학습 작업을 유지하고 비트 펼치기와 역미분 집계를 필드별 공유로 바꾼 판이야. 이전 확인 자료의 개발/비용 재사용이며 새 품질 성공 확인은 아니야.', '', '| 학습 문서 | 방식 | 전체 경과(초) | 최대 RSS(MiB) | 학습 배열(MiB) | CONF BPC |', '|---:|---|---:|---:|---:|---:|']
    for r in rows:lines.append(f"| {r['stage']} | {r['case']} | {r['lifecycle_wall_seconds']:.3f} | {r['lifecycle_child_peak_rss_bytes']/1048576:.2f} | {r['training_compiled_array_bytes']/1048576:.2f} | {r['bpc']['CONF']:.9f} |")
    lines += ['',f"주규모 Native FIELD/SPARSE 전체 경과 비율 {generic['wall_ratio']:.6f}, 최대RSS 비율 {generic['rss_ratio']:.6f}.", '', '전체 경과는 각 방식의 독립 학습·평가 프로세스 시작부터 종료까지 합산했어. 입력·코덱·동일 논리 Parent의 표현별 장부·문서 제외·조건 컴파일·실제 학습 상태 저장/reload·fit·최종 모델 저장/reload·전체 예측을 포함해. phase 합산과 달리 Python 시작 비용도 들어 있어. 각 최대RSS는 표집 프로세스 전체 메모리이고 두 프로세스 최고값을 사용했어.', '', '동일 FIELD 최적화를 packed와integer에도 제공했어. Native 효과를 일반 필드 공유 효과와 구분해. 별도 자모는 다른 함수 범위·계수를 학습하므로 Native 동일함수 gate에 넣지 않아. 독립 자모 품질을 동등 용량의 인과 비교로 표현하지 않아.', '', '21학습은 최대4수락 갱신의 고정 작업이야. 수렴 성능이나 동일 시간 내 최적 품질을 비교한 판이 아니야. 같은 함수 경로의 θ·gradient평가 수·문서손실을 확인하고 다르면 비용 주판정은 미결로 둬. 한 실행 순서와 공유 OS 캐시이므로 보편적 속도·전력·통계 유의성을 주장하지 않아.', '', '모든 모델을 동결한 후 DEV/CONF를 평가했어. 이전 노출 확인 표본이므로 신규 일반화 성과로 세지 않아. 새 관계 발견·장문맥 연결·Transformer 비교도 이 결과에 포함하지 않아.', '', '| 단계 | ① | ② | ③ | ④ | ⑤ | ⑥ |', '|---|---|---|---|---|---|---|', '| 체크리스트 | 100%(4/4) | 83%(5/6) | 0%·대기 | 0%·대기 | 0%·대기 | 0%·대기 |', '', '전체 GOAL은 별도 요구 감사와 사후 레드팀 검토 전까지 미완료야.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return verdict

if __name__=='__main__':
    here=Path(__file__).resolve().parent
    contract=json.loads((here/'CONTRACT.json').read_text(encoding='utf-8'))
    jobs=json.loads((here/'output'/'JOBS_BEFORE_SUMMARY.json').read_text(encoding='utf-8'))
    print(summarize(here/'output',contract,jobs))
