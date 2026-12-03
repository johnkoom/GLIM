# GLIM4-01 2025 메모리층 문헌

날짜: 2026-09-03
판정: `NO_NEW_HYPOTHESIS`

hyp 83·87·91 이후. UltraMemV2 (arXiv:2508.18756),
Sparse Delta Memory (2026), Memorizing Transformer 계열.

공통점: 긴 문맥 이득의 본체가 **임베딩/히든 조회**이거나
linear-RNN 희소 상태(뉴럴)다. Over-tokenized n그램 메모리층은
SCONE과 같은 **n그램 임베딩** 칸.

이 목표의 “임베딩 금지” 안에 들어온다. 이산 단독 last-64·고정상태
공집합(hyp 90)을 뒤집지 않는다. 구현·재탕 금지.
양쪽 기울기는 못 이겼다.
