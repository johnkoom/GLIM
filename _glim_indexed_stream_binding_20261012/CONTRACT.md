# 부분 필드 집계의 stream 학습·채점 연결

기존3합성 FIT29기호/2CHECK17기호와codec만 사용한다. 자연 원문/count/parent를 읽지 않는다. 이전 합성 BUNDLE을 읽기 대조로 사용하며 그 fit을 재실행하지 않는다. indexed 공동 mass를 기존12차원 목적함수/구간 solver에 연결한다. NATIVE/JAMO/SHUFFLE/LAST/HAN fit각1회 총5회. ridge1/bound2/zero/종료 및 기존 permutation seed를 유지한다. 역할/후보/문턱 변경 없음.

부모의scalar는 같은 함수다. 공동mass는 층별 정수 부분 집계로 계산한다. FIXED는 같은count/alpha/tau64/gate0.5를 사용하되C/CV/H 주변질량만 직접조회한다. wholeView/Fraction 전체분포 재조립을 학습과채점에서 제거한다. 문서별로 부모index를 준비하고 버려 working set을 제한한다. 문서/fit/score 단계 기록을 즉시flush하여 cap이 와도 위치를 보존한다.

동결bundle/fit결과/phase/전체score를 관문 전에 저장한다. 이전 합성계수/행별bits 차이1e-9 이내, 문서정렬, 같은quality판정, reload일치, 비활성좌표를 검사한다. 새품질/속도우위를 주장하지 않는다. CPUchild1 30초/256MiB, artifact8MiB/log2MiB, fit5회, 단일seed, 1회/자동재실행 없음. 기존600초자연판의 원본과승인소진을 유지한다. 자연 재실행은 포함하지 않는다. 단계100/83/0/0/0/0 유지.
