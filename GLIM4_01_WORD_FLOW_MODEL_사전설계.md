# GLIM4-01 Word-Flow 모델 사전설계

## 01 내부 단계

```text
01A  packed bit rule learnability                    PASS
01B  GLIM 실행 bitstream의 단어 상태 구별성          이번 판
01C  정수 Boolean clause 학습 + 합법 grammar 실행     이번 판
01D  자연 말뭉치 소량 학습·생성                       이번 판
```

알고리즘과 모델 전체가 바뀌기 전에는 02로 넘기지 않는다.

## 상태와 연산

문자는 가변길이 prefix-free GLIM 실행어로 흐른다. 모델은 최근 256 raw bit를 네 개의
`uint64` lane에 그대로 보존한다. 단어 상태 감사에서는 공백·문장부호 전까지 이어진
GLIM 실행어를 `(bit_length, packed_bits)`로 누적하고, 실제 모델 상태는
`(bit_length, last_256_bits)`다.

다음 bit가 GLIM grammar에서 강제되면 확률 1로 실행한다. 두 갈래가 합법인 위치에서만
01A의 정수 Boolean clause가 예측한다. clause가 읽을 bit lag도 train 정수 2x2 계수로
선택하며, 선택된 lag는 63-bit packed query로 배선된다.

V1 스모크 뒤 로컬 문법 bit가 단어 문맥을 가리는 문제가 확인됐다. V2는 각 문자의 시작
직전 256-bit 상태를 그 문자 전체 choice에 고정해 공급하고, 현재 문자 안의 prefix는
학습 feature가 아니라 grammar node로만 처리한다. 따라서 clause가 읽는 값은 반드시
이전 문자·단어 흐름이고, node별 정수 calibration이 짧은 special code 쏠림을 막는다.

V2 10만 자 첫 실행에서 합성 01A의 `positive/negative clause 모두 필수` 조건이
자연어 문법 보정기와 맞지 않아 중단됐다. V2.1은 한 극성만 있어도 투표가 비상수면
허용하되, 더 강한 held-out 조건인 `context vote가 grammar-node-only BPC를 개선`해야
통과시킨다. 두 극성 모두 없거나 문맥 투표가 상수면 즉시 실패한다.

```text
raw history --bit select--> packed query
packed query --AND/equality clauses--> integer vote
integer vote --calibration counts--> next legal bit
```

학습값은 lag 번호, clause bit mask, vote별 zero/one count뿐이다. float/log는 untouched
BPC 보고에만 사용한다.

## 소량 자연학습 계약

- corpus: 봉인 `glim_61_corpus_cache_50m.npz`의 서로 겹치지 않는 train/cal과 val.
- arms: canonical TRUE, 빈도대 codeword SHUFFLE.
- word audit: 상위 5,000 자연 한글 단어형의 exact signature 충돌과 256-bit 상태 충돌.
- quality: legal-choice bit BPC와 원문 문자당 환산 BPC.
- generation: grammar 밖 bitstring 없이 고정 seed sampling 64문자 생성.

초기 절대 BPC나 TRUE-SHUFFLE 한 점으로 계열을 죽이지 않는다. 이번 통과선은
`word collision=0`, `weighted word coverage>=95%`, `문맥 투표 비상수`,
`TRUE가 grammar-node-only 기준보다 양수`, `generation legal·비붕괴`다. scaling 소유권은
후속 01 규모곡선에서 판정한다.
