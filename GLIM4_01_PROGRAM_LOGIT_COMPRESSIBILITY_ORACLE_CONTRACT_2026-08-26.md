# GLIM4-01 program-logit 압축분리 oracle 사전등록

작성일: 2026-08-26  
상태: `SEALED__ONE_ORACLE_AUDIT`

## 구조 질문 하나

봉인 `FLAT_FULL`이 학습한 11,185개 lexical output row를 GLIM code trie의 직교 branch
기저로 바꿨을 때, canonical 배치가 길이·빈도대 SHUFFLE보다 같은 1,024개 branch
coefficient로 heldout 분포를 더 정확히 보존하는가?

이 질문이 실패하면 `문자당 한 번 갱신하는 slow state + stateless GLIM decoder`도
GACTM/674~679의 반복이므로 자연실험을 열지 않는다.

## 봉인 입력

- checkpoint: `GLIM4_01_FLAT_FULL_10M_SEED4012601_20260826.pt`
- checkpoint SHA256: `a377c20a4dcad21f12845f181c64f2cbbbb884f67ff15291a7ee874439ef5f70`
- model code SHA256: `0df54c8a5183b1a090eacbe563f4685596f374e68701bb3a641f1a5825326b6c`
- validation: 같은 cache의 untouched 앞 200,000 characters
- full head 기준 BPC: `4.346696629752582`

## 변환

- 전체 prefix-free GLIM trie의 unary path는 건너뛰고 각 binary branch에 weighted Haar
  coefficient 하나를 둔다.
- root mean은 항상 보존한다.
- output weight 256차원과 bias 1차원을 한 257차원 row로 함께 변환한다.
- coefficient 선택은 heldout를 보지 않고 봉인 head의 Frobenius energy 상위 1,024개로 고정한다.
- `TRUE`: 문자 row를 canonical code leaf에 둔다.
- `SHUFFLE`: CEPS와 동일한 문자별 choice 길이·빈도대 보존 bijection에 row를 둔다.
- 두 팔은 같은 tree, coefficient 수, reconstruction, frozen body를 쓴다.

## exact gate

- full 11,185 coefficient reconstruction 최대오차 `<=1e-5`
- Haar energy 보존 상대오차 `<=1e-6`
- TRUE/SHUFFLE assignment moved rate 1, choice-length mismatch 0
- frozen full-head BPC 재현오차 `<=1e-8`

## 통과문

모두 통과해야 다음 자연실험을 연다.

1. `TRUE_1024 - FULL <= 0.10 BPC`
2. `SHUFFLE_1024 - TRUE_1024 >= 0.05 BPC`
3. retained branch-row parameter가 full output row의 `<=10%`

실패하면 K·tree·threshold를 조정하지 않는다. program layer는 closed-vocabulary lexical
head 대체축에서 내리고 exact legality와 unseen composition 범위로 제한한다.
