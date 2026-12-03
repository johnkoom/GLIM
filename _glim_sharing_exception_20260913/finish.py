import hashlib,json,math
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
load=lambda n:json.loads((HERE/n).read_text(encoding='utf8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
r=load('RESULT.json');a=load('INDEPENDENT_AUDIT.json');prep=load('PREPARATION.json');oof=load('OOF.json');lock=load('MODEL_LOCK.json')
assert a['status']=='PASS_INDEPENDENT_COUNTERS_SELECTION_PROBABILITIES'
start=load('START.json');exe=load('EXECUTION_START.json')
for p,h in start['protected'].items():assert sha(Path(p))==h
for p,h in exe['code_hashes'].items():assert sha(HERE/p)==h
for p,h in exe['input_hashes'].items():assert sha(HERE/p)==h
assert sha(HERE/'CONTRACT.md')==start['contract_sha256']
ws=[load(f'WATCH_0{i}_{n}.json') for i,n in [(1,'prepare'),(2,'run'),(3,'audit')]]
assert all(w['exit_code']==0 and not w['stopped_for'] for w in ws)
seconds=sum(w['seconds'] for w in ws);peak=max(w['peak_working_set_bytes'] for w in ws);commit=max(w['peak_pagefile_bytes'] for w in ws)
assert seconds<240 and max(peak,commit)<256*1024**2
docs=load('DOCUMENT_SCORES.json');pairs=[]
for d,v in docs.items():
    pairs.append({'document_id':d,'adapt_saved_vs_always':v['ALWAYS']['raw_bits']-v['ADAPT']['raw_bits'],
                  'adapt_saved_vs_base':v['BASE']['raw_bits']-v['ADAPT']['raw_bits']})
bi=[4,16,64].index(r['beta']);selected=oof['all_losses'][bi]
extra={','.join(map(str,h)):oof['regret'][','.join(map(str,h))] for h in lock['exceptions']}
diagnosis={'oof_share_added_bits_by_field':[v-selected[0] for v in selected[1:]],
   'oof_exception_saved_bits':sum(extra.values()),
   'test_share_added_bits':(r['raw_bpc']['ALWAYS']-r['raw_bpc']['BASE'])*r['raw_characters'],
   'test_exceptions_saved_bits':r['gains_adapt']['ALWAYS']*r['raw_characters'],
   'test_adapt_added_vs_base':-r['gains_adapt']['BASE']*r['raw_characters'],
   'exception_documents_positive':sum(p['adapt_saved_vs_always']>1e-9 for p in pairs),
   'exception_documents_negative':sum(p['adapt_saved_vs_always']< -1e-9 for p in pairs),
   'document_effects':pairs}
(HERE/'DIAGNOSIS.json').write_text(json.dumps(diagnosis,ensure_ascii=False,indent=2),encoding='utf8')
report=ROOT/'GLIM_구조공유와_문맥예외_학습진단_2026-09-13.md'
rows='\n'.join(f"| {n} | {r['raw_bpc'][n]:.9f} |" for n in ['BASE','ALWAYS','ADAPT','MATCHED'])
body=f'''# 구조 공유와 문맥별 예외 학습 진단

2026-09-13 · **{r['status']}** · 독립 검산 PASS.

## 결과

예외를 배워 공유를 끄면 무조건 공유보다 조금 좋아졌지만, 공유하지 않는 기준선보다 나빴다.
따라서 이번의 '한 필드를 가린 공유 + 문맥별 차단' 후보는 채택하지 않는다.
입력 필드 공유가 전반적으로 유용하다는 결론이나 새 문맥 일반화 성공으로 확대하지 않는다.

| 모델 | 원문 BPC, 낮을수록 좋음 |
|---|---:|
{rows}

ADAPT는 ALWAYS 대비 +{r['gains_adapt']['ALWAYS']:.9f}BPC,
같은 예외 수·빈도 구간을 맞춘 MATCHED 대비 +{r['gains_adapt']['MATCHED']:.9f}BPC다.
하지만 BASE 대비 {r['gains_adapt']['BASE']:.9f}BPC로 악화했다.
사전 문턱 BASE/ALWAYS 각각 +0.01, MATCHED +0.005에 미달했다.
EOS bits는 네 모델 모두 {r['eos_bits']['BASE']:.9f}로 같다.

## 범위와 학습 방법

[계약](D:/글림파일들/_glim_sharing_exception_20260913/CONTRACT.md)을 먼저 고정했다.
기존 뉴스 TRAIN66,248자를 원문 그대로 사용했으며, 이 자료는 과거 개발 실험에서 사용했다.
고정 문서 hash순으로 FIT38문서 {prep['fit_characters']:,}자/{prep['fit_paragraphs']}문단,
DEVTEST13문서 {prep['test_characters']:,}자/{prep['test_paragraphs']}문단으로 나눴다.
문서/정확 문단 중복0. 기존 최종 CAL/TEST는 열지 않았지만, 새 독립 최종평가도 아니다.

두 글자 문맥의 canonical 초·중·종6필드 중 한 필드를 가린 주소로 완성 후속카운트를 공유했다.
그룹 합에서 현재 문맥의 카운트를 빼 다른 문맥의 경험만 donor로 사용했다.
자기 문맥 카운트는 별도로 보존했다. 단어 접미사 트리/상태 병합/가역 출력치환은 실행하지 않았다.
이 필드 공유 자체는 알려진 접근이며 새로운 GLIM 고유 발명으로 주장하지 않는다.

FIT 문서2fold 교차검증에서 BASE beta4/16/64를 비교해 {r['beta']}를 선택하고,
그 beta의 공유6개 중 필드 {r['field']}(첫 글자의 중성)을 가리는 주소를 선택했다.
같은 OOF에서 공유가2bits 넘게 손해인 문맥 {r['exceptions']}개를 예외로 학습했다.
공유6개는 예외 선택용 OOF에서 모두 BASE보다 손해였다. 선택된 공유의 추가손실은
{diagnosis['oof_share_added_bits_by_field'][r['field']]:.6f}bits였고, 그 자료에서 고른 예외로
{diagnosis['oof_exception_saved_bits']:.6f}bits를 줄였다. 따라서 예외 선택 자료에서는 순이득이었으나
DEVTEST에서는 기준선을 넘지 못했다. 예외를 고른 OOF 점수 자체를 최종 예외 학습기의 독립 성능으로 세지 않는다.
MATCHED는 같은 빈도구간 안에서 같은 수의 차단 문맥을 고른 대조다.
예외 격자/seed/문턱을 DEVTEST 결과로 바꾸지 않았다.

## 효과와 실패 범위

검사 문서에서는 배운 예외 중 {r['test_unique_applied_exceptions']}개가
{r['test_hits']['adapt_block_events']}사건에 적용됐다. MATCHED는
{r['test_hits']['matched_block_events']}사건에 적용됐다. 빈도구간은 맞췄지만
검사 적용 사건 수까지 같지는 않으므로 모든 차이를 예외 선택의 순수 인과 효과로 해석하지 않는다.

공유 자체의 추가 비용 {diagnosis['test_share_added_bits']:.6f}bits 중 예외 차단으로
{diagnosis['test_exceptions_saved_bits']:.6f}bits를 줄였고, 기준선 대비 추가
{diagnosis['test_adapt_added_vs_base']:.6f}bits가 남았다.
예외 효과가 양수인 문서는 {diagnosis['exception_documents_positive']}개,
음수인 문서는 {diagnosis['exception_documents_negative']}개였다. 표본은13문서의 개발 분할이다.

다른 FIT 문서에서 고른 예외가 검사 문서의 손실 일부를 줄인 것은 관측했다.
하지만 작은 효과이며, 좋은 공유 관계를 충분히 확보했다는 증거는 없다.
공유 조건이 거칠었는지/표본이 적었는지/새 문맥 예외가 부족했는지는 이번 검사만으로 분리되지 않는다.
특히 '예외 학습만 더하면 해결'이라고 다음 실험의 결론을 미리 정하지 않는다.

현재 구현은 원래 카운트와 공유장부를 모두 저장한다. 저장량 감소나 속도 이점은 측정하지 않았다.
같은 알고리즘의 자모/ID/표현SHUFFLE 독립 학습 대조도 이번에는 하지 않았다.
Unicode 자모 역할 주소는 아래 실행 검산에만 사용했다.

## 검증과 자원

독립 auditor는 원문 triple Counter와 Unicode 초중종 역할 주소를 만들고,
주실행과 다른 양수 혼합식으로 계산했다. OOF {a['oof_events']:,}사건/21개 후보 손실총합,
예외20개/대조20개, DEVTEST 확률 {a['test_probabilities']:,}개와 문서별 BPC/EOS를 검산했다.
최대 OOF bits 오차 {a['max_oof_bits_error']:.3g}, 확률오차 {a['max_probability_error']:.3g},
전체 Unicode 질량오차 {a['max_normalization_error']:.3g}. 입력/encoder/승인목표/실행코드 해시 불변.
모델 잠금 뒤 DEVTEST를 파싱했고 문서 분할도 원문에서 재검증했다.

준비/학습/감사 자식 프로세스 경과합 {seconds:.6f}초,
peak working set {peak:,}B/peak commit {commit:,}B. 누적240초/각256MiB 내 완료.
GPU/외부 모델 없이 완료. 시간은 진단 비용이며 경쟁 방식 대비 속도 승리가 아니다.

원본: [RESULT.json](D:/글림파일들/_glim_sharing_exception_20260913/RESULT.json),
[DIAGNOSIS.json](D:/글림파일들/_glim_sharing_exception_20260913/DIAGNOSIS.json),
[INDEPENDENT_AUDIT.json](D:/글림파일들/_glim_sharing_exception_20260913/INDEPENDENT_AUDIT.json).

## 순차 단계

| 단계 | 목표 | 달성률 | 상태 |
|---|---|---:|---|
| ① | 비트 표현·합법 입출력 | 100% | 현재 범위 완료 |
| ② 📍 | 관계 학습·문맥별 선택 | 83% | 예외의 작은 효과, 후보 채택 실패 |
| ③ | 통합 관계 알고리즘 | 0% | 대기 |
| ④ | GLIM 구조·연산 이점 | 0% | 대기 |
| ⑤ | 일반 예측기·확장성 | 0% | 대기 |
| ⑥ | Transformer 초과 | 0% | 대기 |
'''
report.write_text(body,encoding='utf8')
done={'status':'COMPLETE_SHARING_EXCEPTION_DIAGNOSTIC','scientific_status':r['status'],
      'report':str(report),'report_sha256':sha(report),'elapsed_child_seconds':seconds,'stage2_percent':83,
      'artifacts':{p.name:sha(p) for p in HERE.iterdir() if p.is_file() and p.name!='COMPLETION.json'}}
(HERE/'COMPLETION.json').write_text(json.dumps(done,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps({'status':done['status'],'seconds':seconds,'diagnosis':{k:v for k,v in diagnosis.items() if k!='document_effects'}},ensure_ascii=False))
