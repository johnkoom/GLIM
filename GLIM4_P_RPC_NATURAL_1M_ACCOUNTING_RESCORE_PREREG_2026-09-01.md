# GLIM4-P/RPC 자연 1M 합계 재검사 사전등록

날짜: 2026-09-01  
판정: `READY_FOR_APPROVAL__ACCOUNTING_FIX_AND_CPU_RESCORE_ONLY`

## 목적

기존 자연 1M 실행은 네 점수 방식 모두 200,000개 글자를 처리했지만, 같은 손실을 전체 순서와
부분 묶음 순서로 각각 더하면서 약 `7.45e-9`~`1.234e-8 bits`의 반올림 차이가 생겼다.
사전등록 문턱 `1e-9 bits`를 넘어서 `FATAL_IMPLEMENTATION`이 되었지만, 부분별 글자 수와 역할별
글자 수는 모두 정확히 200,000개였다.

이번 작업은 모델·관계장부·확률·출력을 바꾸지 않고, 기존 산출물에서 같은 200,000개 점수를
안정적인 합계 방식으로 다시 세어 구현 문턱만 재판정한다.

## 고정 입력

- 기존 결과: `GLIM4_P_RPC_NATURAL_1M_FULL_LOOP_RESULT_20260831.json`
- 기존 결과 SHA-256: `97af100f7b47dcb40ba941836f60a1859f57dc021eeaea90c599c3c5e8d6a5b3`
- 기존 코드 SHA-256: `390c53fa3fa4932972afb38cf1010e724d12f1bdbb9a14c874fbffb5f34e946e`
- 기존 산출물: `GLIM4_P_RPC_NATURAL_1M_FULL_LOOP_ARTIFACTS_20260831`
- 검증 대상: frozen validation 마지막 200,000 cache symbol

## 허가 대상

1. 원본 모델 코드는 건드리지 않고 별도 합계 재검사기 하나를 만든다.
2. 기존 relation 장부와 q trace만 읽어 네 점수 방식을 다시 계산한다.
3. 각 글자의 손실을 한 번만 만들고, 전체·종류별·역할별 합계를 안정적인 동일 규칙으로 계산한다.
4. 새 결과 JSON과 판정서만 만든다.

학습, 관계장부 재작성, fallback 재작성, 새 데이터, GPU 호출은 없다.

## 통과 조건

- 입력 SHA가 고정값과 같다.
- 네 점수 방식 모두 전체·종류별·역할별 글자 수가 각각 200,000개다.
- 전체 손실과 종류별 합, 역할별 합의 차이가 각각 `1e-9 bits` 이하다.
- 기존 BPC와 새 BPC 차이가 각 방식에서 `1e-12` 이하다.
- 기존 확률합·경로·표현 일치·합법 출력 통과 결과를 변경하지 않는다.

## 즉시 중단 조건

- 입력 SHA 불일치 또는 기존 산출물 누락
- 글자 수 불일치
- BPC 차이 `1e-12` 초과
- 확률 계산이나 관계 읽기 변경 필요
- 새 학습·GPU·새 말뭉치가 필요해짐

## 예상 자원

- CPU: 약 4분
- GPU: 0회
- 학습: 0회
- 기존 45분 전체 실행 재반복: 없음

## 정확한 실행안

```powershell
& 'D:\글림파일들\.python312\python.exe' -X utf8 `
  'D:\글림파일들\GLIM4_P_RPC_NATURAL_1M_ACCOUNTING_RESCORE.py' `
  --cache 'D:\글림파일들\GLIM4_01_SCALE_CACHE_100M_FROZEN_VOCAB.npz' `
  --artifact-dir 'D:\글림파일들\GLIM4_P_RPC_NATURAL_1M_FULL_LOOP_ARTIFACTS_20260831' `
  --source-result 'D:\글림파일들\GLIM4_P_RPC_NATURAL_1M_FULL_LOOP_RESULT_20260831.json' `
  --result 'D:\글림파일들\GLIM4_P_RPC_NATURAL_1M_ACCOUNTING_RESCORE_RESULT_20260901.json'
```

생성 대상:

- `GLIM4_P_RPC_NATURAL_1M_ACCOUNTING_RESCORE.py`
- `GLIM4_P_RPC_NATURAL_1M_ACCOUNTING_RESCORE_RESULT_20260901.json`
- `GLIM4_P_RPC_NATURAL_1M_ACCOUNTING_RESCORE_VERDICT_2026-09-01.md`

승인 문구: `합계 수정·CPU 재검사 승인`
