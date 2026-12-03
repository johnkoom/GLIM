# GLIM4-P/BISR 1M CPU oracle 판정

- 판정: **BLOCKED_INPUT_CONTRACT**
- 실험 실행: 0회
- GPU 사용: 0
- 원인: 입력 캐시에 exact document boundary 배열이 없다.
- 발견 member: `chars.npy, train.npy, val.npy`
- 누락 계약: `exact train/eval document boundaries`

문자 스트림의 줄바꿈을 문서 경계로 간주하면 원래 문서 경계를 exact하게 복원했다는
보장이 없으므로 사용하지 않았다. 사전등록대로 route 탐색, 학습, 평가, 튜닝은 시작하지
않았다. 다음 실행에는 동일한 train/val 문자 위치에 대응하는 `doc_starts`, `document_ids`,
또는 `doc_offsets` 배열이 필요하다.
