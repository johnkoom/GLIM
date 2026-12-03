import hashlib
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
load=lambda n:json.loads((HERE/n).read_text(encoding='utf8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
r=load('RESULT.json'); prep=load('PREPARATION.json'); model=load('MODEL_LOCK.json'); audit=load('INDEPENDENT_AUDIT.json')
assert audit['status']=='PASS_INDEPENDENT_COUNTS_SELECTION_PROBABILITIES'
for p,h in load('START.json')['protected'].items():assert sha(Path(p))==h
for p,h in load('EXECUTION_START.json')['code_hashes'].items():assert sha(HERE/p)==h
for p,h in load('EXECUTION_START.json')['input_hashes'].items():assert sha(HERE/p)==h
ws=[load(f'WATCH_0{i}_{name}.json') for i,name in [(1,'prepare'),(2,'run'),(3,'audit')]]
assert all(w['exit_code']==0 and w['stopped_for'] is None for w in ws)
elapsed=sum(w['seconds'] for w in ws)
peak=max(w['peak_working_set_bytes'] for w in ws)
commit=max(w['peak_pagefile_bytes'] for w in ws)
assert elapsed<240 and max(peak,commit)<256*1024**2
training_saved=0
for m in model['models']:
    identity=m['candidates'][0]['bits']
    selected=next(c['bits'] for c in m['candidates'] if c['rule']==m['selected'])
    training_saved+=identity-selected
positive=sum(max(0,s['saved_bits_vs_identity']) for s in r['signatures'])
negative=-sum(min(0,s['saved_bits_vs_identity']) for s in r['signatures'])
assert abs((positive-negative)/r['relation_events']-r['gains_learned']['IDENTITY'])<1e-10
ordered=sorted(r['signatures'],key=lambda s:s['saved_bits_vs_identity'])
summary={'fit_saved_bits_vs_identity':training_saved,'eval_positive_saved_bits':positive,
         'eval_added_bits':negative,'eval_net_saved_bits':positive-negative,
         'worst_signature':ordered[0],'best_signature':ordered[-1],
         'pair_reuse_factor':prep['eval_relation_events']/prep['eval_unique_target_events']}
(HERE/'DIAGNOSIS.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
report=ROOT/'GLIM_문맥쌍_변화규칙_학습진단_2026-09-13.md'
table='\n'.join(f"| {name} | {r['mean_bits'][name]:.9f} |" for name in ['IDENTITY','LEARNED','GLOBAL','SHUFFLED_RULE'])
body=f'''# 문맥쌍에서 배운 출력 치환의 학습 진단

2026-09-13 · 판정 **{r['status']}** · 독립 검산 PASS.

## 결론

이번 고정 가설의 치환을 배우면 이웃 분포를 그대로 복사하는 것보다 좋아진다는 주장은,
이 작은 검사에서는 틀렸다. LEARNED가 IDENTITY보다 **{(-r['gains_learned']['IDENTITY']):.6f}bit/관계사건 악화**했다.
규칙 연결을 섞으면 더 나빠졌지만, 그 대조를 이긴 것만으로 채택하지 않는다.
실패 범위는 이 입력·분할·후보·선택법의 출력 치환이며 모든 구조 학습의 불가능성이 아니다.

계약: [CONTRACT.md](D:/글림파일들/_glim_context_pair_learning_20260913/CONTRACT.md).
원본: [RESULT.json](D:/글림파일들/_glim_context_pair_learning_20260913/RESULT.json),
[INDEPENDENT_AUDIT.json](D:/글림파일들/_glim_context_pair_learning_20260913/INDEPENDENT_AUDIT.json).

## 무엇을 실행했나

기존 뉴스 TRAIN66,248자 안에서 한 필드 차이 문맥쌍을 사용했다. canonical 길이/초중종 필드를
보존한 치환으로 완성 출력분포를 옮겼다. 이전의 독립 출력58비트 빈도 모델은 실행하지 않았다.
학습 쌍의 상위 한글 출력으로 치환 후보를 만들고, 각 서명 최대64후보+항등을 fit 손실로 선택했다.
전체 scalar/EOS 양수 확률을 유지하고, 현재 정답으로 규칙을 고르지 않았다.

기존 최종 CAL/TEST는 읽지 않았다. prepare가 원문에서 데이터를 분리하고, run은 fit 데이터로
MODEL_LOCK을 쓴 뒤 평가 target을 파싱했다. fit 전역 빈도에는 fit 고유 문맥 출력만 들어갔다.
파일 무결성용 SHA 계산과 평가 target 파싱은 구분한다.

## 중복 제거와 실제 표본

| 항목 | 수 |
|---|---:|
| 원래 선택 쌍 | {prep['original_pairs']} |
| 양 fold 중복으로 제거한 문맥 | {prep['purged_contexts']} |
| 그 문맥이 포함되어 제거한 쌍 | {prep['purged_pairs']} |
| 제거 뒤 남은 쌍 | {prep['after_purge_pairs']} |
| fit/eval 각각2쌍 이상인 서명 | {prep['ready_signatures']} |
| 최종 fit/eval 쌍 | {prep['fit_pairs']} / {prep['eval_pairs']} |
| fit/eval 고유 문맥 | {prep['fit_contexts']} / {prep['eval_contexts']} |
| fit/eval 문맥 중복 | 0 |
| 평가 관계 사건 / 고유 target 사건 | {prep['eval_relation_events']} / {prep['eval_unique_target_events']} |

같은 target을 여러 donor와 질문한 경우를 관계 질문으로 각각 계산했다. 중복 배수는
{summary['pair_reuse_factor']:.6f}다. 평가 내부에서 donor와 target 양 역할에 등장한 문맥은
{prep['eval_donor_target_context_overlap']}개다. donor의 관측 분포를 제공받는 **조건부 관계 검사**이므로
인과적인 전체 online LM, 독립 문서 재현 또는 전체 원문 BPC가 아니다.
동일 문서의 표본 의존성이 있으므로 독립 표본 CI를 붙이지 않았다.

## 비교 결과

낮을수록 좋음. 단위=평가 쌍의 target 사건당 bits.

| 후보 | bits/관계사건 |
|---|---:|
{table}

IDENTITY는 donor 분포 그대로, LEARNED는 문맥 변화 서명별 학습 치환,
GLOBAL은 모든 fit쌍의 공통 학습 치환, SHUFFLED_RULE은 같은 학습 규칙 멀티셋을
다른 서명에 순환 배정한 대조다. GLOBAL은 항등을 선택했다.
SHUFFLED_RULE은 GLIM58 표현을 섞어 별도 학습한 대조가 아니다.

사전 채택 문턱은 IDENTITY/GLOBAL 각각 +0.01bit 이상 및 SHUFFLED_RULE 대비 양수였다.
IDENTITY/GLOBAL에 패했으므로 미달. 문턱이나 규칙 후보를 결과에 맞춰 바꾸지 않았다.

## 확인된 실패 양상과 미확인 원인

- 23개 서명 중 비항등 규칙9개를 골랐다. fit에서 총 {training_saved:.6f}bits를 줄였지만
  eval에서는 이득 서명{r['positive_signatures']}개/손해 서명{r['negative_signatures']}개였다.
- eval 절약 {positive:.6f}bits보다 추가 비용 {negative:.6f}bits가 컸고,
  순절약은 {positive-negative:.6f}bits였다. 이는 학습에서 유리했던 치환의 새 문맥 재현 실패다.
- 출력 변화의 조건이 부족했는지, 작은 fit 표본에 과적합했는지, 가역 치환 후보가 부적합한지는
  이번 비교만으로 분리되지 않는다. 하나를 확정 원인으로 쓰지 않는다.
- 역할 정수 구현은 실행 검산으로만 사용했다. 같은 가설을 더 비싸게 GLIM 비트로 구현했는지,
  비트 실행이 유리한지는 측정하지 않았다.

## 정확성·비용·완료 상태

독립 구현은 원문 후속 Counter와 Unicode 역할 치환으로
{audit['candidate_scores_checked']}개 후보 손실/선택, {audit['probabilities_checked']}개 평가 확률을 확인했다.
최대 fit bits 차이 {audit['max_fit_bits_error']}, 최대 확률 차이 {audit['max_probability_error']}.
선택된 서로 다른 {audit['selected_unique_rules']}개 규칙의 합법음절 전체 순열/역변환
{audit['selected_rules_legal_checks']:,}건을 확인했다. 입력/기존기록/encoder/goal 해시 불변.

준비·학습·감사 자식 프로세스 경과 합 {elapsed:.6f}초,
peak working set {peak:,}B/peak commit {commit:,}B. 누적240초/각256MiB 이내.
GPU/외부 모델/대규모 학습 없음. 시간 측정은 진단 비용이며 경쟁 알고리즘 대비 속도 증거가 아니다.

이번 묶음 완료. 이 후보를 채택하거나 같은 설정의 자동 재실험을 예약하지 않았다.
현재 결과의 추가 원인 분해나 후보 변경은 새 질문과 사전 계약이 있어야 하며,
작은 자연 검사 실패를 계열 전체의 새 영구 봉인으로 바꾸지 않는다.

## 순차 단계

| 단계 | 목표 | 달성률 | 상태 |
|---|---|---:|---|
| ① | 비트 표현·합법 입출력 | 100% | 현재 범위 완료 |
| ② 📍 | 관계 학습·문맥별 선택 | 83% | 치환 후보 채택 실패, 달성률 유지 |
| ③ | 통합 관계 알고리즘 | 0% | 대기 |
| ④ | GLIM 구조·연산 이점 | 0% | 대기 |
| ⑤ | 일반 예측기·확장성 | 0% | 대기 |
| ⑥ | Transformer 초과 | 0% | 대기 |
'''
report.write_text(body,encoding='utf8')
done={'status':'COMPLETE_RULE_LEARNING_DIAGNOSTIC','scientific_status':r['status'],
      'elapsed_child_seconds':elapsed,'stage2_percent':83,'report':str(report),'report_sha256':sha(report),
      'artifacts':{p.name:sha(p) for p in HERE.iterdir() if p.is_file() and p.name!='COMPLETION.json'}}
(HERE/'COMPLETION.json').write_text(json.dumps(done,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps({'completion':done['status'],'diagnosis':summary,'seconds':elapsed,'peak_bytes':peak,'commit_bytes':commit},ensure_ascii=False))
