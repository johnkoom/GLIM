# GLIM4-01 2025–2026 이산 LM 문헌

날짜: 2026-09-03
판정: `NO_NEW_HYPOTHESIS`

T64 1→10을 이산 장부만으로 이긴 최근 문헌이 있는지 봤다.
몸·학습 없음.

- Liu et al. 2024 Infini-gram: 무한 n 접미사 배열. 단독 PPL을 못
  내고 뉴럴과 λ-보간한다. 우리 k=8 치환 Δg +0.044와 같다(hyp 70, 75).
- SCONE / over-tokenized (NeurIPS 2025, arXiv:2502.01637): n그램을
  **임베딩 표**로 키운다. 목표 금지.

1–30M에서 트랜스포머 데이터 기울기를 이산 단독으로 이긴 결과는
없다. 문헌도 허용 몸 공집합(hyp 82)을 뒤집지 않는다.

추보 (hyp 87): Barry 2026이 Infini-gram 단독 PPL을 열었지만
Tiny Shakespeare val **6.06 > nanoGPT 4.69**. 무한 n은 장부
확대라 이 목표에서 금지. Lngram은 임베딩.

무한 n·n그램 임베딩 재탕 금지.
