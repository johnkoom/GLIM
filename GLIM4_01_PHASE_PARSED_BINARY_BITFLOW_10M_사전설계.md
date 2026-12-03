# GLIM4-01 phase-parsed binary bitflow 10M 사전설계

- raw-bit-only 이진 회로는 1M과 10M 모두 residual 정보가 사실상 0이었다. 원인 가설은 가변 길이 GLIM 문법을 회로가 매번 다시 추론해야 해 장거리 용량이 파싱에 소모된 것이다.
- 이번 회로의 입력은 현재 raw bit와, 그 비트가 초·중·종 실행경로 중 어디인지 알려주는 6개 **deterministic GLIM phase bits**뿐이다. 문자 ID, embedding, frame vector는 없다.
- phase는 GLIM code를 실행하면 공짜로 생기는 parser 상태다. 이후 11층 activation/weight는 전부 bipolar bitflow이고 full/local의 파라미터와 학습량은 같다.
- base 5M + circuit 5M, channel128, 한 번 목표비트 노출, fresh calibration `val[637,500:650,000]`, test `val[650,000:700,000]`.
- 통과: full-base >=0.10 BPC, full-local >=0.05, full weight>0, finite. 통과 전 대조군·40M 승격 금지.

