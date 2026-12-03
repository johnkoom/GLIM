# GLIM4-01 Component-Tape Association 사전설계

exact word-prefix 계열은 10M에서 OOV 구조신호는 남겼지만 전체 성능과 GLIM ownership을
동시에 넘지 못했다. 첫 다른 bit에서 경로가 끊기므로, 초성은 달라도 모음 흐름이 같거나
다른 앞글자를 가진 단어 사이의 부분 구조를 읽지 못했다.

새 후보는 각 글자의 variable GLIM code에서 초성 `len+payload` 21bit와 중성
`len+payload` 14bit를 직접 꺼낸다. 단어 안의 최근 초성 3개(63bit), 중성 4개(56bit)를
두 개의 정렬된 bit tape 주소로 유지하고, 그 주소 뒤에 실제로 온 완성 GLIM codeword의
양의 PMI만 exact legal joint logit에 더한다. 문자 ID, embedding, vector attention은
주소나 연산에 쓰지 않는다.

- CHO3, JUNG4, BOTH 각각 weight `[0.125,0.25,0.5]`와 base: 고정 10후보.
- pair table은 lane마다 `2^23`, context table은 `2^20`; 8-probe exact key.
- far-held-out 앞 100K exact 512 positions에서 선택, 다음 200K 1,024 positions 판정.
- TRUE와 per-character length-matched control은 동일 codeword multiset, 필드 멀티셋,
  table, 후보와 조회계약을 쓴다.
- 10M gate: gain/ownership 각각 `>=0.10`; OOV sample 64개 이상이면 OOV ownership
  `>=0.10`; normalization `<=1e-9`; component table drop `<0.10`, load `<0.85`,
  table bytes `<=512 MiB`, hash/finite 계약 유지. 통과해야 40M으로 간다.

