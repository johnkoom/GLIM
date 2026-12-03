import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
load = lambda name:json.loads((HERE/name).read_text(encoding='utf8'))
sha = lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
r = load('RESULT.json')
a = load('INDEPENDENT_AUDIT.json')
start = load('START.json')
assert a['status']=='PASS_INDEPENDENT_COUNTS_PAIRS_SELECTION_SPLITS'
assert all(sha(Path(p))==h for p,h in start['protected'].items())
assert all(sha(HERE/p)==h for p,h in start['code_hashes'].items())
assert sha(HERE/'CONTRACT.md')==start['contract_sha256']
watches = [load('WATCH_01_run.json'),load('WATCH_02_audit.json')]
assert all(w['exit_code']==0 and w['stopped_for'] is None for w in watches)
elapsed = sum(w['seconds'] for w in watches)
peak = max(w['peak_working_set_bytes'] for w in watches)
commit = max(w['peak_pagefile_bytes'] for w in watches)
assert elapsed<60 and max(peak,commit)<256*1024**2
pairs = load('SELECTED_PAIRS.json')
examples = []
for s in r['signatures'][:3]:
    ps = [p for p in pairs if p['signature']==s['signature']]
    examples.append(f"- 위치/역할 {s['signature'][0]}: 사례 {s['cases_kept']}쌍, "
                    f"fold {s['fold_cases']}; 실제 문맥 예: "+
                    ', '.join(' ↔ '.join(p['contexts']) for p in ps[:3])+'.')
report = ROOT/'GLIM_문맥쌍_변화규칙_자연반복_진단_2026-09-13.md'
body = f'''# 문맥쌍 변화 규칙의 자연 반복 사례 진단

2026-09-13 · {r['status']} · 독립 집계 검증 PASS.

## 판정

맞음: 실제 문장에 같은 한글 부품 변화가 여러 문맥에서 반복되는 사례가 있다.
미확인: 그 변화에 대응하는 후속분포 변화까지 재사용할 수 있는가. 이번에는 출력 규칙을
학습하거나 예측 확률을 계산하지 않았다. 입력 반복과 예측 가능성을 구분한다.

직전 가설의 자연 입력 검사만 수행했다. 새로운 가설을 추가한 것으로 세지 않는다.
가설: [문맥쌍 변화 규칙](D:/글림파일들/GLIM_문맥쌍_변화규칙_새가설_2026-09-12.md).
계약: [_glim_context_pair_coverage_20260913/CONTRACT.md](D:/글림파일들/_glim_context_pair_coverage_20260913/CONTRACT.md).

## 입력과 선택

기존 재현 TRAIN 원문 {r['raw_characters']:,}자, {r['documents']}문서/{r['paragraphs']}문단.
TRAIN SHA256은 사전등록 76104c285640e6a8c7f8abf9bc3674cb78b1688f4f61acffe6a7cd2ae50cdcd5와 일치했다.
HTML 같은 원문 문자열도 보존하고 문단을 잇지 않았다. 마지막 HH는 EOS 직전 문맥으로 포함했다.
CAL/TEST는 읽지 않았다. 이번의 입력 지원량은 새 독립 최종 예측 성능이 아니다.

| 항목 | 측정값 |
|---|---:|
| HH 문맥 발생 | {r['hh_events']:,} |
| 서로 다른 HH 문맥 | {r['unique_hh_contexts']:,} |
| 4회 이상 본 문맥 | {r['eligible_contexts']:,} |
| 한 필드만 다른 문맥쌍 | {r['all_pair_cases']:,} |
| 전체 변화 서명 | {r['all_signatures']:,} |
| 서로 다른 사례 4개 이상인 서명 | {r['repeated_signatures']:,} |
| 사전 상한에 따라 고른 서명 | {r['selected_signatures']} |
| 양쪽 fold에 2사례 이상인 서명 | {r['split_ready_signatures']} |
| 선택된 문맥쌍 | {r['selected_pairs']:,} |
| 포함된 고유 문맥 | {r['covered_contexts']:,} |
| 포함 문맥 발생 수, 중복 제거 | {r['covered_unique_events']:,} |

선택된 입력은 전체 HH 사건의 {r['covered_hh_fraction']*100:.2f}%, EOS 포함 전체 사건의
{r['covered_all_event_fraction']*100:.2f}%다. 이 값은 실제 예측기의 적용률/개선률이 아니다.
서명64개 상한으로 {r['signature_cap_dropped']}개를 제외했고, 사례20,000개 상한에는 걸리지 않았다.
서명 순위는 두 문맥 빈도 중 작은 값의 합을 사용하며, 현재 정답/예측오차는 쓰지 않았다.
한 문맥쌍의 두 방향을 독립 사례로 중복 집계하지 않았다.

## 분할의 실제 한계

고정 hash로 바뀌지 않은 5필드를 묶어서 나눴다. 같은 서명 안에서는 학습/검사 문맥 중복0이다.
하지만 서로 다른 서명을 합치면 양 fold에 걸친 문맥이 {r['cross_signature_fold_context_overlap']}개다.
따라서 이 분할만으로 모든 규칙을 함께 학습한 예측기의 문맥 독립성을 선언할 수 없다.
61개라는 숫자도 문서 독립성이나 효과 검정의 통계적 검출력을 보장하지 않는다.

다음 규칙 학습 계약에서는 검사 문맥이 다른 서명의 학습 사례에 들어가는 경로를 차단하고,
필요한 제외 뒤에도 실제 남는 지지 사례 수를 다시 보고해야 한다. 제외로 사례가 없어지면
그대로 입력 부족으로 판정하며 결과를 보고 seed를 바꾸지 않는다.

실제 입력 예시(후속 변화가 있다는 뜻은 아님; 위치0..5=첫 글자 초/중/종, 둘째 글자 초/중/종):

{chr(10).join(examples)}

## 독립 확인과 비용

주실행은 canonical6필드의 하나를 제거한 bucket에서 쌍을 열거했다. 독립 auditor는 원문
인접 문자 Counter와 Unicode 초중종 값의 한 필드 이웃을 생성했다. 코드북 의미만 공유하며
주실행의 집계·쌍 열거 함수를 import하지 않았다.

문맥 {a['contexts_checked']:,}개, 전체 쌍 {a['pair_cases_checked']:,}개, 선택 쌍
{a['selected_cases_checked']:,}개, 서명 {a['signatures_checked']}개의 집계/선택/fold를 대조했다.
입력·encoder·승인 목표 및 사전 코드/계약 해시는 불변이다.

자식 프로세스 경과시간 합 {elapsed:.6f}초, peak working set {peak:,}B,
peak commit {commit:,}B. 누적60초/각256MiB 이내. 이 시간은 벤치마크 속도 우위가 아니다.
저장된 전체 문맥쌍 JSON은 진단 산출물이며 학습된 예측기의 배포 상태가 아니다.

원본: [RESULT.json](D:/글림파일들/_glim_context_pair_coverage_20260913/RESULT.json),
[INDEPENDENT_AUDIT.json](D:/글림파일들/_glim_context_pair_coverage_20260913/INDEPENDENT_AUDIT.json).

## 다음 판별

입력 반복 부족으로 바로 닫을 후보는 아니다. 다음은 **이웃 문맥의 분포를 그대로 가져오는
대조보다, 다른 문맥에서 학습한 출력 치환이 더 정확한지** 확인하는 작은 학습 검사다.
항등/무관한 치환/역할 정수 대조와 비교하고, 검사 정답으로 변환을 고르는 방식은 제외한다.
그 학습은 이번 실행 범위에 포함하지 않았으며 규칙 발견 성공으로 미리 기록하지 않는다.

## 순차 단계

| 단계 | 목표 | 달성률 | 상태 |
|---|---|---:|---|
| ① | 비트 표현·합법 입출력 | 100% | 현재 범위 완료 |
| ② 📍 | 관계 학습·문맥별 선택 | 83% | 입력 반복 확인, 달성률 변화 없음 |
| ③ | 통합 관계 알고리즘 | 0% | 대기 |
| ④ | GLIM 구조·연산 이점 | 0% | 대기 |
| ⑤ | 일반 예측기·확장성 | 0% | 대기 |
| ⑥ | Transformer 초과 | 0% | 대기 |
'''
report.write_text(body,encoding='utf8')
done = {'status':'COMPLETE_NATURAL_INPUT_COVERAGE_AUDIT','scientific_status':r['status'],
        'elapsed_child_seconds':elapsed,'stage2_percent':83,'report':str(report),
        'report_sha256':sha(report),'artifacts':{p.name:sha(p) for p in HERE.iterdir()
          if p.is_file() and p.name!='COMPLETION.json'}}
(HERE/'COMPLETION.json').write_text(json.dumps(done,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps({'status':done['status'],'elapsed_seconds':elapsed,'report':str(report),
                  'artifact_count':len(done['artifacts'])},ensure_ascii=False))
