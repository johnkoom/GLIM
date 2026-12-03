import hashlib,json
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
load=lambda n:json.loads((HERE/n).read_text(encoding='utf8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
r=load('RESULT.json');a=load('INDEPENDENT_AUDIT.json');start=load('START.json')
assert a['status']=='PASS_FROZEN_PROBABILITIES_ORACLES_LODO'
for p,h in start['protected'].items():assert sha(Path(p))==h
for p,h in start['code_hashes'].items():assert sha(HERE/p)==h
assert sha(HERE/'CONTRACT.md')==start['contract_sha256']
ws=[load('WATCH_01_run.json'),load('WATCH_02_audit.json')]
assert all(w['exit_code']==0 and not w['stopped_for'] for w in ws)
seconds=sum(w['seconds'] for w in ws);peak=max(w['peak_working_set_bytes'] for w in ws);commit=max(w['peak_pagefile_bytes'] for w in ws)
assert seconds<120 and max(peak,commit)<256*1024**2
single=r['groups']['single_document']['oracle_saved_bits']
multi=r['groups']['multi_document']['oracle_saved_bits']
single_fraction=single/(single+multi)
doc=load('DOCUMENT_SCORES.json');gain={d:v['BASE']-v['LODO_DIAGNOSTIC'] for d,v in doc.items()}
summary={'single_document_fraction_of_context_oracle_gain':single_fraction,
         'lodo_positive_documents':sum(x>1e-9 for x in gain.values()),
         'lodo_negative_documents':sum(x< -1e-9 for x in gain.values()),
         'lodo_unchanged_documents':sum(abs(x)<=1e-9 for x in gain.values()),
         'document_saved_bits':gain}
(HERE/'DIAGNOSIS.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
rows='\n'.join(f"| {n} | {r['raw_bpc'][n]:.9f} | {r['gain_vs_base'][n]:+.9f} |" for n in r['raw_bpc'])
report=ROOT/'GLIM_공유후보_선택여지와_문서일관성_사후진단_2026-09-14.md'
body=f'''# 공유 후보의 선택 여지와 문서 간 일관성

2026-09-14 · **{r['status']}** · 독립검산 PASS · 새 모델 채택 없음.

## 확인된 사실

기존 공유 후보를 정답을 보고 문맥별로 고르면 +0.046030BPC까지 개선할 수 있었다.
하지만 현재 문서를 제외한 다른 문서들에서 배운 단순 선택을 적용한 사후 진단의 개선은
+0.003511BPC였다. 공유 후보가 전부 항상 무익한 것은 아니지만, 정답을 보는 선택의
이득을 실제 학습기로 얻었다는 증거는 아니다.

각 문맥마다 기존에 선택했던 공유1개/BASE만 고르면 +0.010601BPC이고,
6종 공유/BASE를 모두 허용하면 +0.046030BPC다. 모든 문맥에 하나의 필드를 고정하고
예외만 끄는 범위보다 문맥별 공유 종류 선택에 더 큰 사후 여지가 있었다.
이는 선택기를 잘 만들면 반드시 그만큼 좋아진다는 뜻이 아니다.

## 고정 조건

직전 sharing_exception의 FIT카운트, beta64, BASE 및6필드제거 공유분포를 그대로 복원했다.
분포 재학습, 원문 추가, GPU, 새 최종평가가 없었다. 이미 열람한 DEVTEST13문서
20,735자/20,902사건을 사후 분석했다. 기존 보호파일 10개 hash 불변.
EOS는 원문BPC에서 제외하고 별도 보고했으며 모든 방식167.432031724bits로 같았다.

[사전 계약](D:/글림파일들/_glim_sharing_choice_audit_20260914/CONTRACT.md).
새 결과: [RESULT.json](D:/글림파일들/_glim_sharing_choice_audit_20260914/RESULT.json).

## 결과와 해석 범위

| 선택 방식 | 원문 BPC | BASE 대비 개선 |
|---|---:|---:|
{rows}

- GLOBAL_ORACLE: 모든 정답으로 전역 후보1개 선택. BASE를 골랐다.
- FIXED_CONTEXT_ORACLE: 문맥마다 기존 공유1개/BASE 중 정답에 가장 유리한 것 선택.
- SIX_CONTEXT_ORACLE: 문맥마다6개 공유/BASE 중 정답에 가장 유리한 것 선택.
  문맥당 고정 이산7선택 범위의 최적값이다. 연속 혼합이나 추가 조건의 상한은 아니다.
- EVENT_ORACLE: 매 정답을 보고 고르므로 실행 불가능한 비교다. 실제 품질로 보고하지 않는다.
- LODO_DIAGNOSTIC: 검사 문서1개를 제외하고 나머지12개 문서의 원문손실로 문맥별 선택.
  같은 문맥이 다른2문서 이상에 있고 BASE보다2bits 넘게 유리할 때만 공유한다.
  현재 문서 정답은 그 문서 선택에 쓰지 않지만, 기존DEVTEST를 다시 선택 자료로 사용했으므로
  사후 문서교차 진단이다. 원래 모델의 동결 성능이나 처음 보는 독립 재현이 아니다.

## 개선 여지가 어디에 있나

| 문맥 구분 | 사건 수 | 정답을 본 문맥별 최선의 절약bits | 사후 문서교차 선택 절약bits |
|---|---:|---:|---:|
| 기존 FIT에서 본 문맥 | {r['groups']['seen_fit']['events']} | {r['groups']['seen_fit']['oracle_saved_bits']:.6f} | {r['groups']['seen_fit']['lodo_saved_bits']:.6f} |
| 기존 FIT에 없던 문맥 | {r['groups']['unseen_fit']['events']} | {r['groups']['unseen_fit']['oracle_saved_bits']:.6f} | {r['groups']['unseen_fit']['lodo_saved_bits']:.6f} |
| DEVTEST 한 문서에서만 등장 | {r['groups']['single_document']['events']} | {single:.6f} | 0 |
| DEVTEST 여러 문서에서 등장 | {r['groups']['multi_document']['events']} | {multi:.6f} | {r['groups']['multi_document']['lodo_saved_bits']:.6f} |

위 두 쌍은 서로 다른 분류이므로 네 행을 합산하면 중복된다.
문맥별 최선 이득의 {single_fraction*100:.2f}%가 한 문서에서만 나온 문맥에 있었다.
단순히 똑같은 문맥의 다른 문서 성적을 외우는 선택기는 이 부분을 배울 자료가 없다.
정답에 맞춘 우연한 선택도 이 사후 이득에 포함될 수 있다.

LODO 선택은 원문415사건에 공유를 적용했다. 문서별 BASE 대비 양수
{summary['lodo_positive_documents']}개/음수{summary['lodo_negative_documents']}개/동률
{summary['lodo_unchanged_documents']}개였다. 원문0.01BPC 진단 문턱에는 미달했다.
기존 FIT에 없던 문맥에서 순손해가 관측됐으므로 '선택법만 바꾸면 모든 문맥에 일반화'라고 말하지 않는다.

## 다음 가설의 요구사항

전역 공유 필드 하나와 예외 목록만 늘리는 방향보다, **문맥마다 어떤 부품을 공유할지 선택하고
그 선택이 다른 문서에서도 유지되는 조건을 배우는 방향**을 다음 후보로 삼을 근거가 생겼다.
특히 정확히 같은 문맥의 과거 성적만으로 선택하면 새 문맥에 전달되지 않는다.
여러 문서에서 재현되는 donor의 후속 관계에 근거해 선택할 수 있는지 별도로 확인해야 한다.

다만 이번 결과만으로 선택기/표본/공유 후보 중 하나를 유일한 실패 원인으로 확정하지 않는다.
사후 oracle를 학습 성공이나 실현 가능한 개선 보장으로 삼지 않는다.

## 정확성과 비용

주실행은 잠긴 저장상태를 복원했고, 독립 참조기는 원래 FIT의 Counter를 재집계하고
Unicode역할주소의 별도 양수식으로 검산했다. 7후보 확률 {a['component_probabilities']:,}개,
LODO선택 {a['lodo_decisions']:,}개와 모든 점수/분류합을 대조했다.
최대 확률오차 {a['max_probability_error']:.3g}, 점수오차 {a['max_score_error']:.3g},
다른 문서 손실합 오차 {a['max_lodo_training_bits_error']:.3g}. 원래 BASE/ALWAYS 확률차이는0.

경과합 {seconds:.6f}초, peak working set {peak:,}B/peak commit {commit:,}B,
누적120초/각256MiB한도내. 모델/코퍼스/기존결과를 변경하지 않았다.
[독립 검산](D:/글림파일들/_glim_sharing_choice_audit_20260914/INDEPENDENT_AUDIT.json).

## 순차 단계

| 단계 | 목표 | 달성률 | 상태 |
|---|---|---:|---|
| ① | 비트 표현·합법 입출력 | 100% | 현재 범위 완료 |
| ② 📍 | 관계 학습·문맥별 선택 | 83% | 사후 선택 여지 확인, 채택 성과 아님 |
| ③ | 통합 관계 알고리즘 | 0% | 대기 |
| ④ | GLIM 구조·연산 이점 | 0% | 대기 |
| ⑤ | 일반 예측기·확장성 | 0% | 대기 |
| ⑥ | Transformer 초과 | 0% | 대기 |
'''
report.write_text(body,encoding='utf8')
done={'status':'COMPLETE_POSTHOC_SHARING_CHOICE_AUDIT','scientific_status':r['status'],'stage2_percent':83,
      'report':str(report),'report_sha256':sha(report),'elapsed_child_seconds':seconds,
      'artifacts':{p.name:sha(p) for p in HERE.iterdir() if p.is_file() and p.name!='COMPLETION.json'}}
(HERE/'COMPLETION.json').write_text(json.dumps(done,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps({'status':done['status'],'seconds':seconds,'single_doc_fraction':single_fraction,'document_outcomes':[summary[k] for k in ['lodo_positive_documents','lodo_negative_documents','lodo_unchanged_documents']]},ensure_ascii=False))
