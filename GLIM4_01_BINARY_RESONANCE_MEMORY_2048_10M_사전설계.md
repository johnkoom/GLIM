# GLIM4-01 binary resonance memory 2048-bit 10M 사전설계

- 512-bit resonance는 cache-off보다 `0.031200 BPC`, base보다 `0.092686 BPC` 좋아 실제 장거리 신호는 만들었지만 봉인문 `0.05/0.10`을 못 넘었다.
- 숫자 문턱은 그대로 두고 기억 범위만 Transformer T64와 비슷한 2,048 raw bits(대략 100글자)로 확장한다.
- query/key 32-bit, same-phase, 64-bit 최소거리, hard top-4, channel128, 5M+5M, 5,000 steps는 그대로다. table이나 파라미터 수는 늘지 않고 runtime key ring만 2KiB에서 8KiB로 는다.
- fresh calibration `val[762,500:775,000]`, test `val[775,000:825,000]`; 동일 cache-off local도 새로 학습한다.
- 통과: resonance-base >=0.10, resonance-local >=0.05, weight>0, finite. 실패하면 고정 horizon 확대축은 닫는다.

