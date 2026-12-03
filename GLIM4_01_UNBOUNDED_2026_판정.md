# GLIM4-01 2026 무한 n 단독 PPL

날짜: 2026-09-03
판정: `NO_NEW_HYPOTHESIS`

hyp 83 이후 문헌. Barry 2026-01
`Language Modeling Without Neural Networks`
(https://nathan.rs/posts/unbounded-n-gram/).
Infini-gram이 못 내던 단독 val PPL을 Selective Back-off
Interpolation으로 연다. 몸·학습 없음.

## 숫자

Tiny Shakespeare. nanoGPT 10M 파라미터 최선 val ppl **4.69**.
무한 n-그램 k→∞ val ppl **6.06** (k=1은 4036, 복사).
단독 유한 PPL은 되지만 **작은 트포머 val을 못 이긴다.**

생성 시 1수준 중앙 n≈17글자. 저자는 긴 매칭이 드물어
“트포머보다 context가 덜 스케일한다”고 적는다.

Lngram (arXiv 2605.24869): latent 공간 n그램 =
**임베딩 키**. 목표 금지.

## 이 목표와의 교집합

무한 n 접미사 배열 = 4-01 64비트 장부 **확대**. 목표 금지.
설령 열어도 Tiny Shakespeare에서 이미 nanoGPT보다 나쁘다.
1–30M far-heldout 기울기 승리는 없다.

exact64(hyp 86) Δg +0.003과 합치면: 고정 64 정확 접미사는
모자라고, 무한 n은 잠금 밖이며 문헌상도 트포머 절편·기울기를
단독으로 안 연다.

무한 n·Lngram 재탕 금지. 양쪽 기울기는 못 이겼다.
