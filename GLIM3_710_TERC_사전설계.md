# GLIM3-710 TERC 사전설계

이름: **Temporal Error-Residual Crystal**.

709의 세 주소는 서로 다른 지평에서 태어났지만 모두 같은 다음글자 분포를 처음부터
다시 예측했다. 그래서 full tuple unique rate가 `0.689`에 그치고 flat768과 동률이었다.
710의 부분주소는 복사본이 아니라 **순서가 있는 오류수정 명령**이다.

## 주소 귀납

induction 6M의 top 8,192 직전-4글자 사건에 대해 exact bigram prior와 사건별 다음글자
분포의 log-ratio를 계산한다.

1. 1축 256상태가 bigram의 가장 큰 log-ratio 오류를 묶고 교정한다.
2. 그 교정 뒤 남은 log-ratio만 2축 256상태가 묶는다.
3. 두 교정 뒤 남은 log-ratio만 3축 256상태가 묶는다.

각 단계는 validation과 fit 4M을 보지 않는다. 추론 주소는 세 hard integer이고,
float signature나 embedding은 남지 않는다. fit 4M에서는 각 단계 상태가 다음글자
log-likelihood ratio 장부를 만들고 세 교정을 순서대로 더한 뒤 한 번 정규화한다.

## 대조와 문턱

- `TERC`: 순차 residual 3x256 주소.
- `SHUFFLE`, `TOKEN`: 동일 256^3 tuple/row 예산.
- `FLAT768`: 원 next-distribution을 한 번에 768상태로 묶음.
- `MHTEA`: 709의 독립 미래지평 주소.
- `EXACT_BIGRAM`, `EXACT_TOP_CONTEXT`: 공통 바닥과 8,192-row 상한.

```text
EXACT_BIGRAM - TERC >= 0.20 BPC
min(SHUFFLE,TOKEN,FLAT768,MHTEA) - TERC >= 0.10 BPC
TERC - EXACT_TOP_CONTEXT <= 0.10 BPC
full tuple unique rate >= 0.95
coverage >= 0.25, 768 rows, finite/normalization/split/provenance PASS
```

실패하면 단계 수, state 수, residual scale, smoothing을 조정하지 않는다. 통과 시에만
세 오류주소를 온라인 birth/update/death register로 실행하는 GPU 몸통을 만든다. 외부
pretrained model·weight·embedding·teacher는 없다.
