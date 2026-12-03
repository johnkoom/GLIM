# GLIM4-02 GLIM Bitplane Skip

날짜: 2026-09-02
상태: CPU 게이트. GPU 없음.

## 질문

4-01은 최근 64비트를 **통째 키**로 쌓는다. 이번 판은 글자를 글림 v2 **58비트 프레임**으로 맞춘 뒤, 같은 슬롯 안의 비트끼리만 시차 `d`로 조회한다. 초·중·종 아이디 표가 아니다. 문자 아이디 표도 아니다.

## 연산

```text
layout = cho_len5 | cho_slot16 | jung_len4 | jung_slot10 | jong_len5 | jong_slot18
state  = 글자 t의 58비트
write  = 같은 글림비트 위치 q에 대해
         count[d, q, bit_q(t-d), bit_q(t)] += 1
read   = 비트 q의 0/1 카운트를 정수로 합친 뒤 Laplace
score  = unigram logp + 58비트 naive-Bayes, vocab 위 logsumexp
```

시차 `d ∈ {1,2,3,4,8,16}`. 슬롯을 넘는 p→q는 없다. 64비트 AND 키 없음. 임베딩 없음.

## 팔

- TRUE: canonical `encode_syllable` 58비트
- SHUFFLE: 한글 빈도대 안에서 58비트 코드를 재배정
- TOKEN: 어휘 인덱스의 58비트 이진. 글림 기하 없음

## 통과선

이 한 판의 질문은 트포머가 아니다.

- TRUE가 unigram보다 나음
- TRUE가 SHUFFLE·TOKEN보다 나음
- `d≥4`를 끄면 TRUE가 나빠짐 (먼 글림비트를 쓰는지)
- 표는 수 MB 이하

하나라도 실패하면 이 스킵 조회는 접고, 4-01 비트스트림 바닥은 유지한다.
