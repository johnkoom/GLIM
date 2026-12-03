# GLIM4-P/RPC 1M 글림 고유성 비교 사전등록

날짜: 2026-09-01  
판정: `READY_TO_RUN__USER_GAVE_GOGO_AFTER_DISCLOSED_1M_OWNERSHIP_STEP`

## 사용자 지시 잠금

```text
목표:
  같은 1M 자료에서 관계장부의 일반 이득과 canonical GLIM 글자구조의 고유 이득을 분리한다.
반드시 지킬 것:
  같은 말뭉치, 같은 표면글자, 같은 관계분포, 같은 글자별 비트 길이와 계산량을 쓴다.
하면 안 되는 것:
  RFL codec 수리, 닫힌 기억모델 재실행, 새 데이터, GPU, 외부 모델, 사후 튜닝을 하지 않는다.
이번에 허가된 범위:
  사용자가 공개된 1M 고유성 검사에 `ㄱㄱ`라고 지시했다. smoke 1회와 봉인 CPU 1회만 실행한다.
```

## 활성 목표와 직접 연결

- 현재 병목: 1M full-loop의 관계 이득은 확인됐지만 generic 관계장부 이득이다.
- 직접 메커니즘: 관계장부와 다음 단어분포는 고정하고, OOV/ESC 글자 예측기의 codeword 배치만 바꾼다.
- 직접 측정값: 전체·OOV·known·비한글 BPC, 200,000개 점수, 확률합, 실행시간, 최대 메모리.
- 성공 시 달라지는 것: TRUE가 matched 대조를 이기면 GLIM-C 글자구조의 고유 귀납편향이 1M에서 확인된다.
- 범위 이탈 방지: 새 응용이나 새 알고리즘이 아니라 최종 목표의 비어 있는 1M 귀속축만 닫는다.

## 과거 실패와의 차이

- GLIM3-644는 GLIM code로 predictive partition을 만들었고 소유권 문턱에 미달했다.
- RFL 1M은 word relation codec 저장량을 비교했고 TRUE가 TOKEN보다 5.16% 컸다.
- 이번 검사는 partition도 codec도 바꾸지 않는다. 완성 RPC에서 OOV/ESC 철자분포만 고정 조건으로 비교한다.
- 같은 RFL ordering/reference/codec의 수리판이 아니며, 이미 끝난 known-word 표현 불변성 검사를 반복하지 않는다.

## 고정 입력

- cache SHA-256: `ddcddc20fd229e6f2786448da2664bb84b3f05d447febaebf4c2d20e46faf015`
- full-loop 결과 SHA-256: `97af100f7b47dcb40ba941836f60a1859f57dc021eeaea90c599c3c5e8d6a5b3`
- 합계 재검사 결과 SHA-256: `7de8290c064ef119eb05c6a3f258c1dfa64b0e9090434a414e4ccd142b66cd75`
- 합계 재검사 코드 SHA-256: `eb4f9b8c6c59dd8b0f0c900f754f53825410edca68dbbd009c8cde56217f28d4`
- 기존 RFL 비용 결과 SHA-256: `050eb12bb0a10ea66beb4652fcfc3f87382fe1be8ce309a6c149febe363b092b`
- 기존 산출물 32개 목록 지문: `4682704d8bf21e9cb2ab9061d73b6dd26ac6f6d4a47fe8e2ec49c47e6f123567`
- 학습: `train[:1,000,000]`
- 검증: `val[-200,000:]`
- relation Read: 기존 `D1_D2_LOG`, `a=0.47653364701522943`, `b=0.11786825462602575`
- fallback table: 기존과 같은 24-bit table, 8 CPU thread

## 비교 방식

`TRUE_GLIM`은 기존 합계 재검사 결과를 그대로 쓴다. 아래 세 대조군만 새로 계산한다.

1. `SHUFFLED_GLIM`: 같은 길이의 한글 codeword끼리 고정 seed `4013371`로 무작위 재배치한다.
2. `TOKEN_FREQ`: 같은 길이 안에서 1M 글자 빈도순 token rank로 codeword를 재배치한다.
3. `JAMO_ORDER`: 같은 길이 안에서 초성·중성·종성 번호순으로 codeword를 재배치한다.

13개 특수기호는 움직이지 않는다. 모든 arm은 다음이 완전히 같다.

- 11,185개 합법 출력과 codeword 집합
- 표면글자별 codeword 길이
- 전체 train/validation bit 수와 update 수
- trie node 수, table 크기, history 규칙
- 관계장부, word vocabulary, `pi`, ESC 결합, 최종 합법 출력

따라서 차이는 canonical C/J/T codeword와 실제 표면글자의 올바른 결합에서만 생긴다.

## 통과 조건

### 구현 통과

- 입력 지문 전부 일치
- 각 대조군의 학습 관측 한글 중 90% 이상 codeword 이동
- codeword 집합·글자별 길이·특수기호·전체 bit 수 exact match
- 각 arm 200,000개 전부 점수화
- 확률합·직접경로 오차 `1e-10` 이하
- 전체·종류별·역할별 합계 오차 `1e-9 bits` 이하
- 유한하고 양수인 목표확률

### GLIM 고유성 통과

```text
min(OOV_BPC_SHUFFLED, OOV_BPC_TOKEN, OOV_BPC_JAMO) - OOV_BPC_TRUE >= 0.01
```

TRUE가 가장 강한 대조보다 OOV에서 최소 0.01 BPC 좋아야 `LOCAL_PASS_NATIVE_Q_OWNERSHIP_1M`이다.
미달이면 `LOCAL_FAIL_NATIVE_Q_OWNERSHIP_1M`이며, 한 점 실패를 전체 RPC나 다점 기울기 실패로 확대하지 않는다.

## 즉시 중단

- 입력·길이·bit 수·codebook 집합 불일치
- 기존 관계장부나 TRUE 결과를 다시 만들 필요가 생김
- smoke에서 확률합·점수 수·유한성 실패
- 최대 working set `1,342,177,280 B` 초과
- 산출물 `67,108,864 B` 초과
- wall time `2,700 s` 초과

실패 뒤 seed·table·history·code 배치를 바꾼 수리판은 자동 실행하지 않는다.

## 예상 자원

- CPU: 약 24분, hard stop 45분
- GPU: 0회
- 외부 모델·새 데이터: 0회
- 새 학습: 대조군 fallback count만 1M에서 1회씩, 신경망 학습 없음

## 실행

```powershell
& 'D:\글림파일들\.python312\python.exe' -X utf8 `
  'D:\글림파일들\GLIM4_P_RPC_NATIVE_Q_OWNERSHIP_1M.py' `
  --cache 'D:\글림파일들\GLIM4_01_SCALE_CACHE_100M_FROZEN_VOCAB.npz' `
  --source-result 'D:\글림파일들\GLIM4_P_RPC_NATURAL_1M_FULL_LOOP_RESULT_20260831.json' `
  --rescore-result 'D:\글림파일들\GLIM4_P_RPC_NATURAL_1M_ACCOUNTING_RESCORE_RESULT_20260901.json' `
  --rfl-result 'D:\글림파일들\GLIM4_P_RFL_1M_ORACLE_RESULT_20260831.json' `
  --source-artifacts 'D:\글림파일들\GLIM4_P_RPC_NATURAL_1M_FULL_LOOP_ARTIFACTS_20260831' `
  --artifact-dir 'D:\글림파일들\GLIM4_P_RPC_NATIVE_Q_OWNERSHIP_1M_ARTIFACTS_20260901' `
  --result 'D:\글림파일들\GLIM4_P_RPC_NATIVE_Q_OWNERSHIP_1M_RESULT_20260901.json'
```

생성 대상:

- `GLIM4_P_RPC_NATIVE_Q_OWNERSHIP_1M.py`
- `GLIM4_P_RPC_NATIVE_Q_OWNERSHIP_1M_ARTIFACTS_20260901\...`
- `GLIM4_P_RPC_NATIVE_Q_OWNERSHIP_1M_RESULT_20260901.json`
- `GLIM4_P_RPC_NATIVE_Q_OWNERSHIP_1M_VERDICT_2026-09-01.md`
