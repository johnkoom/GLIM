# GLIM3-666 Fresh Three-Way Consolidation 사전설계

657–665에서 기존 102개 OOV 문자를 반복 관찰했으므로 더 이상 승격 시험지로 쓰지 않는다.
666은 기존 holdout과 겹치지 않는 새 희귀 한글을 다음 규칙으로 결과 보기 전에 봉인한다.

- ㅋ를 제외한 18개 초성별 `train>=20`, `val>=64`인 기존 미사용 문자.
- `(train frequency 오름차순, val frequency 내림차순, token id)` 앞 9개.
- 초성별 정렬 위치 `0/3/6=cal`, `1/4/7=dev`, `2/5/8=final`로 54/54/54.
- 세 집합과 기존 holdout overlap 0, 전체 holdout 162자.

cal에서 648 global alpha를 고르고 dev에서 663 shared exact-memory min-count·beta·mix를
세 팔 평균으로 선택한다. final은 그 뒤 처음 한 번만 평가하며 `predict -> score ->
observe -> update`, unmatched memory mix 0을 유지한다. smoke는 final loss를 계산하지 않는다.

final에서 TRUE body 대비 `+0.50 BPC`, TOKEN/SHUFFLE combined 대비 각각 `+0.03` paired
CI 양수, TRUE alpha>0일 때만 1x pass다. 그때만 같은 봉인 split로 4배·3시드를 연다.

## 스모크 후 봉인값

- code SHA256: `b7cf4f5e42160447efd7412e4e9909853aa88d65dffe420c2956f08b9ea88b8b`
- calibration chars SHA256: `107ba23ac04d74639bdd37354bf5ae09d11c54b697d701c3ef43d7e8e9fde8c2`
- development chars SHA256: `111c9e6f981cfd357328a27a0ce83a7a23145488b93738a01bd431fa66bd3931`
- final chars SHA256: `75d7922cbaa82e896ad80f40aab06d89f998548e36a85d86041d3193ff24ca01`
- final positions SHA256: `ed6b9d97282a2f7ec8f0414a55eca6c0b997f578edeaf987e964e9d7930305c2`
- overlap: cal/dev/final 상호 0, 기존 holdout과 0
- smoke: `FRESH_THREE_WAY_SMOKE_PASS`, final target loss 미평가
