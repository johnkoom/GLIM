# 행·열 갱신의 정확 유리수 부품 검사

활성 GOAL의 작은 수학 부품 진단 범위다. 기존 register 학습·성능 실험의 재개가 아니다. 입력은 기존 네 canonical 코드와 공백, 고정 read/write 유리수뿐이다. 학습·자연자료·품질 채점·GPU·유료0.

두 슬롯 posterior와 KEEP/LOAD1/LOAD2/SWAP을 상태별로 순회하는 독립 dense 유리수 구현과 비교한다. 가/각/공백의 길이1~3 모든39시퀀스와 네 값·공백을 포함한8기호 시퀀스1개, Write profile3개로120trajectory·330step이다. Read3개는 시간별로 고정 순환한다. uniform Write, pure KEEP/LOAD1/LOAD2/SWAP 순환, KEEP보다 SWAP이 큰 음수 반대칭 배율을 포함한다.

모든 온라인 Q, 전체 joint cell, 두 슬롯 주변확률, 질량합1을 정확 비교한다. 허용 오차0이다. 불일치는 IMPLEMENTATION_MISMATCH, 자원 상한은 INCONCLUSIVE다. PASS는 이 입력 범위의 rational forward 동치다. backward·float 안정성·실제 속도·전체 비용·GLIM 고유효과는 증명하지 않는다.

CPU child10초·peak128MiB·artifact1MiB·thread1·실행1회·자동 재시작0. 관측 길이최대8·값4개·EMPTY포함5개·joint최대25개. source SHA256 및 START/WATCH/RESULT를 보존한다. 오류 뒤 같은 판을 작은 수리로 재실행하지 않는다.

목표 연결은 긴 입력의 정확 상태 갱신 비용 병목이다. PASS 이후에도 O(K²) 저장 및 Fraction bit 비용은 남는다. 실제 학습·자연 LM으로 자동 확대하지 않는다. 실패면 원형을 보존하고 수식/구현 불일치를 판단한다.

①100%(4/4),②83%(5/6),③~⑥0%·대기.
