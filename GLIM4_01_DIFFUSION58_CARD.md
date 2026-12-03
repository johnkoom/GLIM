# GLIM4 01 - 58-bit conditional diffusion output scout

작성 2026-08-13. GLIM4의 첫 실험이며 GLIM60 본선이 아니다.

## 질문

58개 비트를 한 번에 독립 예측하지 않고, 문맥에 조건화된 작은 denoiser가 잡음에서
GLIM 프레임 전체를 반복 복원하면 출력 경계가 살아나는가?

## 고정

- 어휘 2,561, 입력 GLIM58, H96/L2 RWKV direct plate
- decay는 승자 `s = log2(반감기)`
- 450k 학습 구간, 50k 봉인 구간, SEQ128, B8, 60 step
- diffusion block size `m=1`; 이번에는 멀티토큰 속도 주장을 하지 않음
- denoiser와 softmax head 파라미터 차이 10% 이내

## 다섯 팔

1. `SOFTMAX` - 문자 softmax 기준선
2. `ONESHOT58` - 같은 denoiser를 한 번만 호출하는 58-bit 대조군
3. `DIFFUSION12_ID` - BitLM에 가까운 최소 12-bit ID 확산 대조군
4. `DIFFUSION58_GLIM` - 진짜 후보
5. `DIFFUSION58_SHUFFLED` - 빈도대가 맞는 GLIM 소유권 셔플

## 판정

`DIFFUSION58_GLIM`, K=8이 모두 만족해야 GLIM4 02(block 4)로 간다.

- one-shot보다 최근접 토큰 정확도 +0.5%p, 최근접 해밍 -0.10 이상
- shuffled보다 최근접 토큰 정확도 +0.5%p, 최근접 해밍 -0.10 이상
- strict valid frame 1% 이상
- softmax top-1과 2%p 이내

12-bit만 유효 프레임이 크게 살아나면 `58-bit 유효집합 희소성`이 병목이다.

## 금지 해석

- diffusion에는 이 판에서 정확한 token likelihood가 없으므로 BPC 승리라고 말하지 않는다.
- nearest-valid fallback 정확도를 strict-valid 생성으로 둔갑시키지 않는다.
- 60 step scout를 GLIM60 또는 2G 성능과 비교하지 않는다.
- GLIM4 01 통과 전 block size 4, CFG, 2G 학습으로 확장하지 않는다.

## 실행

104/자동 파이프라인이 GPU를 놓은 뒤에만 실행한다.

```powershell
python GLIM4_01_DIFFUSION58_SCOUT.py --mode self-test
python GLIM4_01_DIFFUSION58_SCOUT.py --mode smoke
python GLIM4_01_DIFFUSION58_SCOUT.py --mode run
```
