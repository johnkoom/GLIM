"""Replication metadata/report. No new evaluation or model selection."""
import json,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;ORIGINAL=ROOT/'_glim_progress_relation_20260910'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(n,v):
    with (HERE/n).open('x',encoding='utf8') as f:json.dump(v,f,ensure_ascii=False,separators=(',',':'))
r=read(HERE/'RESULT.json');old=read(ORIGINAL/'RESULT.json');lock=read(HERE/'MODEL_LOCK.json');audit=read(HERE/'INDEPENDENT_AUDIT.json');m=read(HERE/'MANIFEST.json')
code=read(HERE/'ORIGINAL_CODE_HASHES.json')
assert all(sha(HERE/n)==h==sha(ORIGINAL/n) for n,h in code.items())
original_completion=read(ORIGINAL/'COMPLETION.json')
assert all(sha(ORIGINAL/n)==v['sha256'] for n,v in original_completion['artifacts'].items())
assert sha(Path(original_completion['report']))==original_completion['report_sha256']
assert all(sha(Path(p))==h for p,h in read(HERE/'START.json')['protected'].items())
assert audit['status']=='PASS'
last=r['scales'][-1];gain=last['comparisons']['PARENT'];replicated=bool(gain['gain_bpc']>0 and gain['ci95'][0]>0)
write('REPLICATION_AUDIT.json',dict(status='PASS',original_code_files_identical=len(code),original_artifact_hashes_unchanged=True,
     positive_direction_replicated=replicated,original_primary_pass=old['scales'][-1]['comparisons']['PARENT']['pass_gate'],new_primary_pass=gain['pass_gate'],
     old_gain_bpc=old['scales'][-1]['comparisons']['PARENT']['gain_bpc'],new_gain_bpc=gain['gain_bpc'],new_ci95=gain['ci95'],scope='Fresh exact-disjoint documents from the same source; fixed algorithm refit, not frozen checkpoint transfer.'))
s=lock['scales']['65536'];common=read(HERE/'COMMON_COUNTS.json')['65536'];model=s['model']
write('DEPLOY_STRONG.json',dict(counts=common,config=s['cal_config']['config']))
write('DEPLOY_PARENT.json',{k:model['parent'][k] for k in ('mode','indices','bits','counts','totals')})
base=(HERE/'DEPLOY_STRONG.json').stat().st_size;parent=(HERE/'DEPLOY_PARENT.json').stat().st_size;book=(HERE/'TRUE58_CODEBOOK.bin').stat().st_size;cost={}
for name,g in s['gates'].items():
    write('GATE_'+name+'.json',dict(mode='RUN',eta=g['eta'],alpha=g['alpha']));extra=0
    if name!='PARENT':
        payload=dict(partition=name[6:],**model['children'][name])
        if name=='CHILD_HASH':payload.update(thresholds=s['hash_thresholds'],seed=97502,multiplier=1099511628211)
        write('DEPLOY_'+name+'.json',payload);extra=(HERE/('DEPLOY_'+name+'.json')).stat().st_size
    cost[name]=dict(child_bytes=extra,total_model_bytes=base+parent+book+extra+(HERE/('GATE_'+name+'.json')).stat().st_size)
write('STATE_COSTS.json',dict(strong_bytes=base,parent_bytes=parent,codebook_bytes=book,models=cost,scope='Compact JSON and actual codebook. Runtime, inputs and training temporaries separate; no inference cost win claimed.'))
watches=[read(HERE/f'WATCH_{i:02d}_{name}.json') for i,name in ((1,'prepare'),(2,'run'),(3,'audit'))];seconds=sum(w['seconds'] for w in watches)
assert seconds<360 and all(w['exit_code']==0 and not w['stopped_for'] for w in watches)
data='\n'.join(f"| {k} | {len(v['documents'])} | {v['paragraphs']} | {v['raw_scalars']:,} |" for k,v in m['splits'].items())
scores='\n'.join(f"| {v['actual_train_chars']:,} | {v['scores']['PARENT']['bpc']:.6f} | {v['scores']['CHILD_RUN']['bpc']:.6f} | {v['comparisons']['PARENT']['gain_bpc']:+.6f} | {'PASS' if v['comparisons']['PARENT']['pass_gate'] else '0.01未達'} |" for v in r['scales']).replace('未達',' 미달')
comparisons='\n'.join(f"| {k} | {v['gain_bpc']:+.6f} | [{v['ci95'][0]:+.6f}, {v['ci95'][1]:+.6f}] | {'PASS' if v['pass_gate'] else '효과 크기 미달'} |" for k,v in last['comparisons'].items())
stage_count=5 if replicated else 4;stage_percent=round(100*stage_count/6)
report=f'''# 고정 관계 학습 후보의 새 문서 재현

2026-09-12. **작은 양성이 새 문서에서 재현됐다.** 최대 CHILD_RUN은 PARENT보다 {gain['gain_bpc']:.6f}BPC 좋았고 95%문서구간은 [{gain['ci95'][0]:.6f}, {gain['ci95'][1]:.6f}]다. 사전0.01 효과 문턱은 이번에도 미달했다.

## 무엇을 고정했나

원본 progress-relation의실행·학습·입력상태·독립감사·watchdog 8개파일을byte그대로복사했다. 실행전/후원본과동일함을확인했고원본산출물/보고서해시도불변이다. 같은후보·같은선택절차를새 TRAIN/CAL에서다시학습한재현이며,이전카운트와계수를그대로옮긴checkpoint전이는아니다.

모델은 STRONG, PARENT, CHILD_RUN, CHILD_HASH, CHILD_FREQ 그대로다. parent4분기와상태×비트12개child,평활32,eta/alpha후보,OOF2fold,4개prefix,hash/평가seed를바꾸지않았다. 새로바꾼것은자료분할salt와기존입력제외목록뿐이다.

직전의TEST사후조합을새후보로채택하지않았다. 원본감사에포함된사용량교차대조두개는실행전명시된보조계산으로만유지했고주판정에쓰지않았다.

## 새 자료

| 분할 | 문서 | 문단 | 원문 글자 |
|---|---:|---:|---:|
{data}

기존 selector/soft-rules/natural-pair/residual-condition/progress-gate/progress-relation과새분할사이의정확문서ID/비공백문단중복은0이다. 같은뉴스member에서분리했으므로새장르나전체과거실험/유사문장의독립성까지뜻하지않는다.

TEST는{r['test_raw_chars']:,}원문글자와별도EOS{r['test_eos_events']}개다. 태그·비한글을그대로유지했다. 모든모델/선택값잠금후TEST를열었다.

## 재현 결과

| 학습 글자 | PARENT BPC | CHILD_RUN BPC | 추가 개선 | 원래 효과 문턱 |
|---|---:|---:|---:|---|
{scores}

네규모는같은새TEST를써서4번독립재현이아니다. 이번추가분할1회가재현단위다. 직전분할최대추가이득{old['scales'][-1]['comparisons']['PARENT']['gain_bpc']:.6f},이번{gain['gain_bpc']:.6f}는각자해당분할의PARENT와비교한차이다. 서로다른분할의절대BPC를직접비교하지않고,두결과를골라합쳐원래문턱실패를지우지않는다.

| 최대 규모 비교 대상 | CHILD_RUN 개선BPC | 95%문서 구간 | >=0.01 및 하한>0 |
|---|---:|---|---|
{comparisons}

작은양성재현(gain>0,하한>0)과주효과문턱통과를분리했다. 최대규모주비교는작은양성재현이며,큰효과채택조건을충족한것은아니다. bootstrap2000회seed97503,다중비교보정없음.

## 검증·비용

독립감사TEST확률{audit['test_probability_checks']:,}개,eta/alpha선택{audit['selection_checks']}개와전체카운트·문서손실·bootstrap·분해·정규화를확인했다. 최대확률오차{audit['max_probability_error']:.3g},bits오차{audit['max_bits_error']:.3g},정규화오차{audit['max_normalization_error']:.3g}. 데이터분할/fold중복0,고정분기메타데이터하의shard합산통과다.

CPU child외부경과준비{watches[0]['seconds']:.3f}초,실행{watches[1]['seconds']:.3f}초,감사{watches[2]['seconds']:.3f}초,총{seconds:.3f}초. 준비peak commit{watches[0]['peak_pagefile_bytes']:,}B는512MiB,실행{watches[1]['peak_pagefile_bytes']:,}B/감사{watches[2]['peak_pagefile_bytes']:,}B는192MiB한도내다. 보고서·완료메타데이터는별도.

실제JSON+코드북+gate배포총량PARENT {cost['PARENT']['total_model_bytes']:,}B,CHILD_RUN {cost['CHILD_RUN']['total_model_bytes']:,}B. 속도/전력의우위를검증한실험은아니다. GPU/외부모델/봉인재실행없음.

## 순차 단계도

②의고정후보추가재현항목만이번에갱신한다. 주채택문턱미달항목은그대로다. ③진입은하지않는다.

| 단계 | 목표 | 달성률 | 상태 | 이번 변화 |
|---|---|---:|---|---|
| ① | 비트 표현·합법 입출력 | 100% · 4/4 | 완료 | 유지 |
| ② 📍 | 관계 학습·문맥별 선택 | {stage_percent}% · {stage_count}/6 | 진행 중 | {'독립 문서 재현 충족, 67%→83%' if replicated else '재현 항목 미충족, 유지'} |
| ③ | 통합 관계 알고리즘 | 0% | 대기 | 없음 |
| ④ | GLIM 구조의 기여·연산 이점 | 0% | 대기 | 없음 |
| ⑤ | 일반 예측기·확장성 | 0% | 대기 | 없음 |
| ⑥ | Transformer 초과 검증 | 0% | 대기 | 없음 |

근거: [실행전계약](D:/글림파일들/_glim_relation_replication_20260912/CONTRACT.md), [재현검증](D:/글림파일들/_glim_relation_replication_20260912/REPLICATION_AUDIT.json), [실측결과](D:/글림파일들/_glim_relation_replication_20260912/RESULT.json), [독립감사](D:/글림파일들/_glim_relation_replication_20260912/INDEPENDENT_AUDIT.json), [비용](D:/글림파일들/_glim_relation_replication_20260912/STATE_COSTS.json).
'''
reportpath=ROOT/'GLIM_고정관계학습_독립문서재현_2026-09-12.md'
with reportpath.open('x',encoding='utf8') as f:f.write(report)
artifacts={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in HERE.iterdir() if p.is_file()};size=sum(x['bytes'] for x in artifacts.values());assert size<32*1024**2
write('COMPLETION.json',dict(status='COMPLETE_FIXED_ALGORITHM_REPLICATION',scientific='LIMITED_SIGNAL',positive_replicated=replicated,primary_pass=gain['pass_gate'],
      stage2_completed=stage_count,stage2_total=6,stage2_percent=stage_percent,experiment_child_seconds=seconds,report=str(reportpath),report_sha256=sha(reportpath),
      source_unchanged=True,artifacts=artifacts,artifact_bytes_before_completion=size))
print(json.dumps(dict(report=str(reportpath),stage2_percent=stage_percent,costs=cost,seconds=seconds,bytes=size),ensure_ascii=False))
