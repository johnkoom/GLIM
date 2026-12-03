# GLIM4-02 PLSB 대 RWKV 공정비교 후 감사

작성일: 2026-08-26  
판정: `PLSB_SYNTHETIC_MEMORY_ACCURACY_WIN__RWKV_GPU_SPEED_WIN__NATURAL_UNVERIFIED`

## 공정 조건

- 동일 GLIM 선택비트와 train/test 표본
- 동일 81선택사건 지연
- 동일 80 epoch / 480 optimizer step / LR 0.002
- PLSB 15,547 params / RWKV time-mix 15,811 params (`+1.70%`)
- 부모 PLSB checkpoint strict replay BPC 오차 0
- 현재 비트 누출 0, 모든 값 finite, RWKV strict reload 오차 0

## 결과

| 항목 | PLSB SNN | RWKV time-mix | 승자 |
|---|---:|---:|---|
| TRUE held-out target BPC | **5.311710** | 6.547867 | PLSB `+1.236157` |
| TRUE held-out bit accuracy | **87.12%** | 83.08% | PLSB `+4.04%p` |
| 목표 직전 RESET 악화 | **+8.312822 BPC** | +0.052161 BPC | PLSB만 장기상태 사용 |
| GPU 추론 choices/s | 129,579 | **297,712** | RWKV `2.30x` |
| forward+backward 시간 | 0.3174s | **0.1889s** | RWKV `1.68x` |
| 추론 peak CUDA memory | **18.70MB** | 58.67MB | PLSB `3.14x` 적음 |
| 학습 peak CUDA memory | **35.22MB** | 58.35MB | PLSB `1.66x` 적음 |

## 왜 PLSB가 정확도에서 이겼나

RESET이 PLSB를 8.31 BPC 망가뜨렸지만 RWKV는 0.052 BPC만 변했다. 즉 이번 예산과
학습량에서 PLSB는 먼 초·중성 정보를 실제 상태에 저장해 목표에서 꺼냈고, RWKV는 주로
현재 목표의 문법경로와 이미 관측한 prefix로 예측했다.

PLSB의 이득은 단순한 출력 적합이 아니다. train BPC도 3.8597 대 5.8914로 낮고,
held-out 조합에서도 정확도 우위가 유지됐다. 이번 합성 장거리 조립과 같은 종류의 문제에는
스파이크 막전위·적응·재귀상태가 RWKV 가중평균 상태보다 표본효율이 좋았다는 판정이 맞다.

## 왜 RWKV가 속도에서 이겼나

RWKV는 입력 projection을 시간축 전체에 병렬 계산하고 작은 가중평균 scan만 직렬로 남긴다.
PLSB는 선택사건마다 spike threshold와 dense recurrent update를 수행한다. 현재 CUDA/PyTorch에선
RWKV가 2.30배 빠른 것이 구조상 자연스럽다.

PLSB 메모리는 더 적었지만, 이 값은 GPU tensor simulation 측정이다. 뉴로모픽 전력우위로
바꿔 말하면 틀리다.

## 과장 금지

- 이 시험은 초성 A와 중성 B를 기억해 미관측 조합을 만드는 합성시험이다.
- 자연어 BPC, 생성품질, Transformer/RWKV 대형모델 우위는 전부 미검증이다.
- RWKV 팔은 GLIM2 핵심 time-mix 한 몸통의 동파라미터 대조이며, 6층 20M GLIM-RWKV를
  이겼다는 뜻이 아니다.
- PLSB 학습은 여전히 surrogate BPTT다. GLIM 전용 국소학습법이 검증된 것이 아니다.
- RWKV SHUFFLE의 82.51 BPC ownership 수치는 미관측 임의 코드에 대한 붕괴라서 자연 GLIM
  소유권 크기로 해석하지 않는다.

## 객관적 승격선

승격:

- GLIM4-02 PLSB를 `장거리 GLIM 부분구조 조립용 SNN 후보`로 유지
- 동일 파라미터 RWKV time-mix보다 합성 정확도 우위
- 실제 상태 사용의 인과 증거

미승격:

- 자연어 언어모델
- RWKV 일반 우위
- 속도·전력 우위
- GLIM 전용 학습알고리즘 완성

다음 자연시험을 한다면 문자 내부 choice-clock과 문자 장기-clock을 분리한 뒤 동일
parameter/data/steps의 PLSB/RWKV/SHUFFLE를 한 번만 비교해야 한다. 현재 합성 수치만 들고
자연어 왕관을 쓰면 모형 왕관이다.

## 산출물

- `GLIM4_02_PLSB_VS_RWKV_MATCHED_CONTRACT_2026-08-26.md`
- `GLIM4_02_PLSB_VS_RWKV_MATCHED_LOCAL.py`
- `GLIM4_02_PLSB_VS_RWKV_MATCHED_AUDIT_2026-08-26.json`
- `GLIM4_02_PLSB_VS_RWKV_MATCHED_RESULT_2026-08-26.json`
- `GLIM4_02_RWKV_MATCHED_2026-08-26.pt`
