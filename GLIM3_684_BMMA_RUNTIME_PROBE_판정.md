# GLIM3 684 — bit-native BMMA 실행 문턱 판정

## 결론

**PASS_ENGINEERING_GATE.** RTX 3060 Ti에서 실제 single-bit Tensor Core BMMA가
PTX JIT 및 실행까지 통과했다.

- GPU: RTX 3060 Ti, UUID `05c876f0-2ac7-8e9f-f7b0-55d4d0b9aa13`, sm_86
- 명령: `mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.{xor,and}.popc`
- all-one 256-bit 타일의 관측값: XOR `0`, AND `256`
- 기대값: XOR `0`, AND `256`
- JIT: PTX 7.1, target sm_80, 관측 약 15.39 ms
- 모델·corpus·학습·BPC 평가: **없음**

처음 PTX 7.0은 `.and`가 PTX 7.1 이상을 요구해 JIT에서 기각됐다. 오류 로그를 붙여
원인을 확인한 뒤 7.1로 고쳐 같은 probe를 재실행했다.

## 의미와 한계

후속 재감사에서 `GLIM3_XNOR_01_PACKED_CUDA_PTX_CORE.py`의 실제 CUDA PTX
`vote.sync.ballot + popc.b32` 경로가 이미 있었음이 확인됐다. 따라서 684는 최초의 실제
packed CUDA GLIM 실행이 아니다. 684의 새 공학 증거는 scalar/warp popcount가 아니라
packed `b1` 피연산자가 Tensor Core BMMA에 직접 들어가는 경로가 로컬 Ampere에 실제
존재한다는 점으로 한정한다. 따라서
`raw GLIM bit-plane -> binary state/gate -> integer evidence -> joint probability` 몸통을
외부 CUDA toolkit 없이 driver PTX JIT로 구현할 수 있다.

그러나 이것은 **속도·품질·GLIM 소유권의 증거가 아니다.** 다음 후보는 입력만 비트인
BinaryNet이 아니라 매 시점·매 층에서 C/J/T 원시 비트가 상태 전이 게이트에 직접
작용해야 한다. TRUE가 동일 BMMA 예산의 TOKEN/빈도대 SHUFFLE을 이겨야만 GLIM으로
인정한다.

기존 XNOR_01 PM5는 같은 GPU float graph보다 보수적으로 2.4237배 빨랐지만 품질 점수는
변하지 않았다. 그 경로는 41개 `BitSliceLinear`를 packed XNOR로 실행하면서도
`f32f_recurrent`가 FP32 A/B 상태를 유지했고, GLIM 58비트는 입력 compiler 뒤 Q3 word로
변환됐다. 496P도 Q/K/V 벡터, float matmul과 softmax를 쓴 뒤 BPC 7.00873으로 품질 실패했다.
둘 다 이번의 "매 층 raw C/J/T 직접 작동" 계약을 충족하지 않는다.

## 재현

```powershell
$env:CUDA_VISIBLE_DEVICES='0'  # 현재 CUDA ordinal 0 = 위 Ti UUID; 실행 전 UUID 재검증
$env:PYTHONDONTWRITEBYTECODE='1'
& 'D:\글림파일들\.python312\python.exe' -X utf8 `
  'D:\글림파일들\GLIM3_684_BMMA_RUNTIME_PROBE.py'
```

- 코드 SHA256: `591E75BD1A1B6341FC398065DDFAA6BF0CB91DE17297352B4FF7AA887CD14F10`
- 결과 SHA256: `D4AFF63FB6F121EB4A9D6D51C51D7F960CCF774CCF9B276BD2AABA93AB446257`
- 공식 근거: NVIDIA PTX ISA의 `m16n8k256` single-bit `xor/and + popc`, sm_80+
