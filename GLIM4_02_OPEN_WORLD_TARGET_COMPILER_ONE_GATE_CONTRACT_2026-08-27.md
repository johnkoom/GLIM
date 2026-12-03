# GLIM4-02 미관측 target 조립기 단일 관문 계약

작성일: 2026-08-27  
판정 전 상태: `SEALED_ONE_NATURAL_GATE`

## 질문 하나

동일한 frozen 문맥상태에서 학습 중 한 번도 출력 정답으로 쓰지 않은 한글 음절을
canonical GLIM program이 같은 비용의 빈도·경로길이 일치 SHUFFLE보다 잘 생성하는가?

이 판은 새 의미기억, 전체 LM, Transformer 우위를 주장하지 않는다. latent 관계기억의
정보하한 뒤에도 남는 open-world compiler 소유분만 검사한다.

## 고정 자료

- cache: `glim_61_corpus_cache_50m.npz`
- holdout 선택은 train/validation 문자 빈도와 사전 고정 최소횟수만 쓴다.
- holdout 문자는 문맥입력에서 `<unk>`로 바꾸고 문맥몸통·program head 학습 loss에서 뺀다.
- 최종 loss를 보고 문자, step, learning rate, smoothing을 고르지 않는다.

## 동일 문맥몸통

- 작은 GRU 문맥몸통 하나를 처음부터 학습한다.
- holdout target을 제외한 일반 next-character loss로 고정 step만 학습한다.
- 이후 몸통을 동결하고 TRUE/SHUFFLE program head만 같은 schedule로 학습한다.
- 외부 pretrained model/weight/embedding/teacher는 쓰지 않는다.

## 출력

- 전체 11,172 한글 음절의 58-bit GLIM code로 prefix tree를 만든다.
- 양쪽 자식이 합법인 choice node만 확률을 내고 한쪽뿐인 경로는 강제 실행한다.
- 한 음절 확률은 root-to-leaf 조건부확률의 곱이다. 따라서 11,172-way joint mass가 정확히 1이다.
- TRUE와 SHUFFLE은 같은 tree, 같은 node 수, 같은 parameter 수, 같은 초기값을 쓴다.

## SHUFFLE

- 음절의 train 빈도 `floor(log2(count+1))`와 canonical choice-path 길이가 같은 칸 안에서만
  codeword를 전단사한다.
- 가능한 칸은 derangement하고 고정점·multiset·경로길이를 감사한다.
- holdout은 실제로 이동된 음절에서만 고른다.

## 사전 봉인 규모

```text
context train chars = 2,000,000
context steps       = 400
program steps       = 400
batch               = 64
sequence            = 64
hidden              = 64
holdout characters  = 64
maximum final events= 8,192
seed                = 40202901
```

optimizer/lr는 양팔 동일 AdamW `1e-3`이며, 실험 후 변경 재시험은 금지한다.

## 통과문

모두 참이어야 한다.

1. `SHUFFLE_BPC - TRUE_BPC >= 0.10` on unseen target events.
2. holdout 문자 단위 bootstrap 차이의 95% CI 하한 `> 0`.
3. TRUE가 holdout 빈도 하/상반부 모두 SHUFFLE보다 낫다.
4. legal 11,172 leaf mass 최대오차 `<= 1e-10`.
5. 같은 parameter 수, step-0 state, schedule, frozen body hash.
6. holdout target의 program-head 학습 노출 `0`, holdout 문자 identity 입력노출 `0`.
7. strict reload 뒤 BPC 오차 `<= 1e-9`.

실패하면 unseen-target predictive-program 경로를 닫고 head/hidden/LR 노브를 돌리지 않는다.
통과할 때만 다음 한 판에서 관계상태와 결합한다.

