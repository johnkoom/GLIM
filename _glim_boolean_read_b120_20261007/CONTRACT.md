# B120 동결된 종성 분할의 Boolean 읽기와 비용

2026-10-07 실행 전 계약. 활성 GOAL의 작은 CPU 코덱 부품 진단이다. B119를 수정하거나 재실행하지 않는다. glim-experiment 운영을 적용한다.

## LM 이점과 가설

학습된 조건이 GLIM58의 XOR 언어 밖에 있더라도 합법 필드의 AND 마스크들을 OR로 합치면, 벡터 embedding이나 실행 중 문자번호 변환 없이 같은 관계 장부를 조회할 가능성이 있다. 이번은 그 읽기 경로의 정확성과 실제 규칙 크기·구현 비용만 확인한다. 관계 조건의 새 학습, 문서 일반화, 전체 LM 품질이나 속도, Transformer 초과 검사가 아니다.

고정 목표 분할은 B119 JAMO/TOKEN이 이미 선택한 최근 한글의 종성 번호 bit1=0이다. 이미 결과를 본 분할을 공급하므로 성공하더라도 조건 발견이나 관계 학습 성공으로 세지 않는다. 불법 GLIM 비트 패턴은 범위 밖이다.

## 계보와 변경 범위

BitFlow의 `must_one/must_zero` conjunction과 sequential cover는 이미 존재했다. HCPI는 고정 일곱 구조 prefix 가족을, B26는 글자 OR 요약의 단일 조건 트리를, B27는 합성 XOR 공동조건 선택을 검사했다. B119는 상충 관측에서 1bit/2bit parity 후보를 직접 만들었으나 canonical ERROR_TRUE/INPUT_TRUE는 채택0이었다. JAMO/TOKEN은 같은 조건 하나를 채택했다. B120의 질문은 그때 선택된 대조의 분할을 합법 GLIM 코드에 정확하게 컴파일하는 비용이다. Boolean 학습·컴파일 자체의 신규 발명이나 기존 자연 실험의 수리판이라고 부르지 않는다.

State: 이미 canonical58로 인코딩된 최근 한글 한 개와 동결된 `(mask,value)` 규칙 목록. Write: B119 모델·장부·점수 변경0. Compose: 각 규칙의 비트 동등 검사 결과를 OR한다. Read: `(x & mask)==value`; vector embedding, 실행 중 종성 decode 또는 문자 ID 장부는 없다. Credit: 새 언어 관측 학습 없음. LegalOutput: B119의 출력 분포를 변경하지 않고 동일한 분기값을 공급할 수 있는지만 확인한다; 이번에 실제 자연 분포를 재채점하지 않는다.

## 입력·컴파일·대조

입력은 B119 CODEC/MODEL/LANGUAGE_AUDIT 및 canonical glim_encoder, 계보 코드·판정만. 원시 자연 문서·새 코퍼스·보호 평가를 읽지 않는다. CODEC의 모든11172합법음절과 초중성0인28종성의 lower23bit 필드값을 사용한다.

범용 컴파일러는 28개의 법적 필드값과 공급된 이진 분할만 받는다. 각 양성값을 seed로 두고 가변 비트 전체를 고정한 cube에서 낮은 비트부터 하나씩 제거한다. 음성 법적 필드값을 포함하지 않을 때만 제거한다. 중복 cube를 제거한 다음, 남은 양성값을 가장 많이 덮는 cube를 택해 OR를 만든다. 동률은 literal 수, mask,value 순이다. 최대28seed·23비트·28최종cube, 순서·분할·한도는 결과 뒤 변경하지 않는다. 전역 최소 회로를 보장하지 않는다. JAMO 5bit 종성번호에도 같은 컴파일러를 적용한다.

비용 비교는 두 입력 조건을 분리한다.

1. 이미 준비된 입력: canonical58 회로, 같은58에서 종성 필드 decode 후 bit 검사, JAMO의 준비된 종성번호 bit 검사, 준비된 TOKEN번호 bit 검사. NumPy batch는 같은11172항목·uint64 dtype·순서를 쓴다. scalar Python은 같은 항목·순서의 Python int 목록이며 객체의 크기를 측정한 동일 메모리 비교가 아니다. 1회 warmup 뒤7회 고정 반복, scalar와 batch를 구분한다. decoder의 상수표와 회로의 packed byte·JSON byte를 보고한다. interpreter/라이브러리 구현 측정이며 기계어 회로나 LM 전체의 속도 증명이 아니다.
2. 동일한 Unicode 글자 배열에서 준비+읽기: 실제 canonical encode→int→회로, 종성번호 계산→bit, 문자번호 계산→bit. 각7회, 변환 비용을 포함한다. 공통 문자열 배열 생성과 코덱/compiler 생성은 별도로 보고한다. 사전 uint64 조건과 혼합해 속도 우위를 주장하지 않는다.

마스크 저장량은 8byte 헤더+규칙마다 두 uint64(16byte)의 명시적 포맷과 실제 파일 크기로 확인한다. Python 객체 크기와 실제 배포 비용은 별개다. 평균/최악 검사 횟수는 균등 합법 음절 집합에서 계산하며 자연 문서 평균이 아니다. batch 입력 버퍼는 이번 harness에서 같은8byte/항목이다; 이상적 bit packing 이점을 임의 환산하지 않는다. decoder 배열 byte는 보고하지만 Python 객체와 전체 batch 임시공간의 byte는 미측정으로 밝힌다.

## 한도·종료·판정

CPU 본15초+감사15초=자식누적30초,128MiB,산출물16MiB,스레드1. GPU·유료·teacher·봉인 재실행·자연 재학습0. 실행 전에 LOCK와 외부 watchdog를 고정한다. 정확성 실패면 구현 불일치, 컴파일 한도 미완성이면 증거 부족으로 보존한다. 한도 후 자동 재시도·seed 추가 없음.

정확성 관문은 모든11172음절에서 native/JAMO/decoder/TOKEN의 분기값이 공급된 분할과 동일함, 각cube가 음성 legal field값을 덮지 않음, 전체양성 커버, binary파일 roundtrip, 각 경로 benchmark 출력 동치다. 통과는 `EXACT_BOOLEAN_READ_FOR_FROZEN_PARTITION`만 의미한다. 빠르다는 별도 주장에는 실제 시간 표를 붙이며 동일 품질 LM 비용이나 구조 고유성으로 확대하지 않는다.

독립 감사는 compiler/core를 import하지 않고 canonical encoder로 CODEC를 재구성하고, bit문자열의 리터럴 루프로 모든 회로 분기, coverage, packed파일, 검사횟수, 계측 통계와 판정 범위를 확인한다. 같은 지속 읽기 전용 레드팀이 검토한다. 원본 B119와 기존 계보 해시 불변을 확인한다.

①100%(4/4),②83%(5/6),③~⑥0%대기,최종0% GOAL활성 유지. 다음 자연 학습을 자동 시작하지 않는다. 결과는 더 풍부한 native 조건 언어를 설계할 근거로만 사용한다.
