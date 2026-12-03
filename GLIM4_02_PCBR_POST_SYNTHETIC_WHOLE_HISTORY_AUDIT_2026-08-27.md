# GLIM4-02 PCBR 합성검증 후 전체 실패사 재감사

작성일: 2026-08-27  
판정: `MECHANISM_PASS__NATURAL_HYPOTHESIS_UNPROVEN`

## 봉인 결과

- TRUE full-syllable exact `1.0000`, joint BPC `0.409791`.
- SHUFFLE/TOKEN exact `0.007813 / 0.006510`, BPC `42.932866 / 43.555742`.
- anonymous sum BPC `12.758150`; PCBR 순이득 `12.348359`.
- content pair-swap와 postfix-swap exact `1.0000`.
- postfix 제거 악화 `+15.568844 BPC`.
- decoy 추가, block 역순, pair-swap state collision 모두 `0`.
- runtime relation state `4 * 58 = 232 bit`.

봉인 문은 전부 통과했다.

## 정확히 무엇이 해결됐는가

GRBE의 실패는 여러 source가 한 anonymous state에 섞여 marker-content pair가 사라진
것이었다. PCBR은 source를 주소별 cell로 분리해 다음을 구조적으로 해결했다.

```text
운반 != 결속
anonymous sum -> separated address-content cells
similarity search -> compiled direct address
```

따라서 `후치 비트가 뒤늦게 도착해도 앞 content를 causal하게 주소에 commit하고 다시
읽을 수 있는가`에는 합성 수준에서 답이 **맞음**이다.

## 아직 해결되지 않은 것

이번 시험지는 marker category 자체를 두 canonical GLIM bit의 네 조합으로 만들었다.
학습기가 정확히 그 두 bit `(6,28)`을 찾은 것은 정합성 증거지만, 자연어에서 그런 좋은
주소축이 존재한다는 증거는 아니다. SHUFFLE/TOKEN의 40 BPC대 열세도 과제가 canonical
조합을 정답으로 정의했기 때문에 커졌다.

즉 이번 결과는 다음을 뜻하지 않는다.

- 자연 한국어 particle/suffix가 4개 또는 소수 주소로 잘 분해됨.
- next-character loss만으로 subject/object/topic 같은 latent 주소가 생김.
- 일반 의미·추론을 PCBR만으로 수행할 수 있음.
- RWKV/xLSTM/Transformer보다 좋은 자연 BPC나 scaling.
- 세계 최초 관계기억.

## 전체 실패사와의 대조

- BitFlow Rule Learning은 COPY/XOR 규칙만 보였다. PCBR은 variable-layout live binding까지
  통과했다.
- PLSB는 fixed 위치 transport/composition이었다. PCBR은 block 순서와 postfix swap을
  실제로 구별했다.
- GRBE exact-BPTT도 marker-content binding을 못 만들었다. PCBR은 pair를 상태 표현의
  원시 단위로 바꿔 해결했다.
- Structural Ledger/Episode Pointer/Binary Resonance는 최근 과거를 검색했다. PCBR은
  전체 row scan 없이 주소 cell을 직접 읽는다.
- GLIM3-155는 gold SRL role과 corpus 성공횟수를 썼다. PCBR은 gold role·corpus ledger가
  없지만, 이번 marker 구조는 인공 합성이다.
- mLSTM은 matrix superposition으로 관계용량을 늘린다. PCBR은 cell을 분리해 collision을
  없애지만, 고정 cell 수를 넘는 관계는 저장하지 못한다.

## 수정된 기본 가설

폐기한 가설:

```text
shared recurrent bit state가 충분히 길고 정확하게 학습되면 결속이 자연히 생긴다.
```

새 가설:

```text
한국어 후치 GLIM path 중 일부가 작은 predictive address quotient를 이루고,
그 quotient가 앞 content를 분리 register에 commit하면,
같은 메모리에서 anonymous recurrence보다 장거리 joint loss를 줄일 수 있다.
```

이 가설의 핵심은 PCBR register가 아니라 **자연 후치에서 학습 가능한 주소 quotient가
실제로 존재하는가**다.

## 다음 실행을 열 조건

자연 GPU 모델 전에 train-only corpus applicability audit 하나만 허용한다.

1. gold SRL/형태소 label 없이 raw GLIM path와 공백/문장경계만 사용한다.
2. 후치 후보 clause를 train에서만 선택하고 독립 calibration/test에서 고정한다.
3. 같은 clause 수·주소 수의 TRUE/길이일치 SHUFFLE/TOKEN을 비교한다.
4. 주소가 고른 앞 content를 제거·교환했을 때만 예측손실이 악화돼야 한다.
5. 보수 하한 `적용질량 * matched-control 조건부 이득 >= 0.10 BPC`를 넘어야 한다.
6. 주소 충돌률, live cell overflow, 평균 read/write 수와 bytes/char를 함께 낸다.

이 하한을 못 넘으면 PCBR은 훌륭한 합성 register 테스트로만 보존하고 자연 모델은 만들지
않는다. 넘으면 그때만 자연어 TRUE/SHUFFLE/TOKEN 동조건 1회로 간다.

## 산출물

- 설계/수정 이론: `GLIM4_02_POST_GRBE_BINDING_GATE_CORRECTION_AND_PCBR_ALGEBRA_2026-08-27.md`
- 코드: `GLIM4_02_PCBR_SYNTHETIC_CAUSAL_GATE_LOCAL.py`
- 결과: `GLIM4_02_PCBR_SYNTHETIC_CAUSAL_GATE_RESULT_2026-08-27.json`
