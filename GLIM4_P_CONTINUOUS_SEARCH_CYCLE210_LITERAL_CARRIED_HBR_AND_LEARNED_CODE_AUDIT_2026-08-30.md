# GLIM4-P 연속탐색 Cycle 210 — Literal-Carried HBR와 learned code 감사

날짜: 2026-08-30  
판정: `NO_NEW_HYPOTHESIS__ONLINE_LITERAL_TOPIC_STATE_HAS_NO_NONLOCAL_OWNERSHIP_EVIDENCE`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 출발점

Cycle148은 HBR-KT가 fit 뒤 raw FORM을 버리고 `WORD ID -> block`만 읽으므로 GLIM bit가 relation state에서
소실된다고 닫았다. 가능한 수리는 word node를 없애고 canonical signed literal을 배포 중 매 step 직접
Write/Read하는 것이다.

최선형은 다음과 같다.

```text
State:       긴 segment의 raw signed-literal count와 discrete segment block
Write:       관측된 GLIM grammar-edge literal을 현재 segment count에 추가
Compose:     fixed event-block mod + suffix ring 합성
Read:        literal count로 segment block을 추론하고 현재 legal branch posterior 선택
Credit:      block-literal Dirichlet/KT codelength + next-bit NLL
LegalOutput: GLIM-C grammar node의 0/1 branch만 exact normalize
```

raw GLIM lineage가 online State/Read에 남으므로 HBR-KT의 직접 폐쇄 사유 하나는 피한다.

## 상태대수 환원

그러나 이 구조의 충분통계는 `segment -> literal histogram -> latent class -> next literal`이다.

| 표현 | 환원 |
|---|---|
| posterior block mixture | finite weighted predictive state / topic model |
| hard MAP block | discrete latent-class predictor |
| block 없이 literal count 직접 사용 | bag-of-literals Naive Bayes / co-occurrence table |
| order까지 추가 | HMM/WFA/PSR 또는 context ledger |
| word identity를 복구 | HBR-KT의 token-class lookup |

HCPI와 fragment graph보다 나은 부분은 block completion일 수 있지만, raw address/value binding이나 inverse
query가 새로 생긴 것은 아니다. Cycle112의 weighted finite / exact growing / shared rule 분해 안에 그대로 있다.

## 외부 subcharacter 양성의 정확한 범위

### Korean three-hot / KOMBO

- Korean syllable을 jamo로 factor하면 embedding parameter를 `11.4M -> 36K`로 줄이고도 번역 품질 손실이
  없다는 결과가 있다.
- KOMBO는 jamo 조립규칙을 Transformer PLM에 넣어 여러 한국어 과제와 활용형·오타에서 개선했다.
- 둘 다 dense neural contextualizer가 관계학습을 맡는다. 자모는 parameter sharing·입출력 구조의 양성이지
  비벡터 nonlocal memory의 양성이 아니다.

### Latom (ACL 2026)

Latom은 HMM posterior와 Hungarian assignment로 character마다 corpus-dependent fixed-length injective code를
배정한다. 같은 code position의 atom을 공유하게 해 token count와 bigram perplexity를 개선하며, reversible
decode는 보존한다.

논문이 직접 밝힌 범위는 `local co-occurrence patterns`와 제한된 vocabulary budget이다. main intrinsic
평가는 같은 corpus에서 codebook·tokenizer·bigram을 평가했고, unseen validation에서도 일부 조건의 개선을
보였지만 large LM pretraining은 future work다. 일부 설정에서는 random codebook이 더 좋았다.

## GLIM dual-rail로 옮길 때의 경계

```text
canonical GLIM code + learned reversible context code
```

를 함께 남겨도 learned code가 character type마다 고정이면 static codebook이다. polysemy·현재 query에 따라
바뀌는 relation address가 아니며, 고정 vocab에서는 TOKEN model이 같은 codebook lookup을 저장할 수 있다.
occurrence마다 causal code를 바꾸면 HMM/predictive latent state가 관계학습을 소유한다.

따라서 learned reversible code는 compiler/parameter 효율 연구에는 유효하지만 현재 GOAL의 새
Write/Read 불변량은 아니다.

## 기존 자연 증거와 대조

현재 local GLIM ownership은 강하다.

```text
100M LCC TRUE vs SHUFFLE/TOKEN: +0.085248 / +0.107285 BPC
```

반면 nonlocal 구조 모듈의 고유분은 작았다.

```text
HCPI module TRUE vs strongest control: +0.004244 BPC
fragment graph: 약 +0.009771/+0.012238 BPC
Boolean relation kernel canonical ownership: 최대 +0.000182 BPC
```

외부 subcharacter 연구도 이 간극을 뒤집는 nonlocal next-bit 증거를 제공하지 않는다.

## 판정

맞음: raw GLIM literal을 배포 상태에 남긴 discrete topic/count predictor는 구현 가능하고 HBR-KT보다 GOAL에
가깝다.  
틀림: online literal을 쓴다는 사실만으로 새 relation address·query가 생겼다는 주장.  
미확인: canonical literal segment block이 matched controls보다 natural nonlocal BPC `>=0.03`을 줄이는지.

이 미확인을 근거 없이 CPU 실험으로 열지 않는다. 먼저 필요한 것은 canonical proper-part가 nonlocal future와
정렬된 자연자료 증거 또는 topic/HMM과 다른 cue-carrying 상태 정리다.

## 1차 출처

- Hiraoka, *Corpus-Dependent Subcharacter Encoding via HMM-Guided Code Assignment*, ACL 2026.
- Cognetta et al., *Parameter-Efficient Korean Character-Level Language Modeling*, EACL 2023.
- Lee et al., *KOMBO: Korean Character Representation Based on the Combination Rules of Subcharacters*, Findings of ACL 2024.

## 내부 근거

- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE112_CURRENT_CONSTRAINT_CONDITIONAL_NO_GO_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE128_HBR_BLOCK_RELATION_CANDIDATE_AUDIT_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE148_HBR_KT_TOKEN_SIMULATION_CLOSURE_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE175_FORWARD_CANDIDATE_SCORING_VS_INVERSE_RELATION_READ_ASYMMETRY_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE178_EXISTING_POSITIVE_RESULT_REAUDIT_2026-08-30.md`
