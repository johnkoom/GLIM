# GLIM4-01 binary dilated bitflow 10M scaling 사전설계

- 1M 동일자료 residual 판은 train order64가 자기 target을 이미 센 상태라 둘 다 validation weight 0으로 탈락했다. 이 판을 PASS로 소급하지 않는다.
- 새 확인은 10M 한 번 노출을 `order64 장부 5M + bitflow residual 학습 5M`으로 완전히 분리한다. 회로는 장부가 보지 않은 다음 5M GLIM bits에서만 배운다.
- 몸통 원리는 그대로 raw-bit input, bipolar activation/weight, dilation `1..1024`, order64 residual이다. 채널은 128로 올려도 binary forward 파라미터는 약 0.18M이다.
- full과 동일 파라미터 local control을 두 GPU에서 각 circuit bit 약 1회 학습한다.
- calibration `val[575,000:587,500]`, test `val[587,500:637,500]`.
- 통과: full-base >= 0.10 BPC, full이 local보다 >= 0.05, full residual weight >0, finite. 통과해야 TRUE/SHUFFLE/TOKEN 및 40M로 간다.

