# GLIM3-663 Compositional Cold-start Identity Consolidation 판정

## 결론

**PARTIAL — generic 전 게이트 통과, ㅋ 소유권 미달로 4배 확장 보류.**

- 648 seed648101 계약 SHA 전부 일치, shared exact-memory probability 동일,
  `predict -> score -> observe -> update`, 누출 0, finite.
- TRUE combined BPC generic `4.67676`, ㅋ `4.09981`; body 대비
  `+2.21375/+2.51625 BPC`.
- generic TRUE는 TOKEN/SHUFFLE combined보다 `+0.05159/+0.07093`; CI95 lower
  `+0.03025/+0.04771`로 전 게이트 통과.
- ㅋ TRUE는 최종 BPC가 가장 낮지만 TOKEN/SHUFFLE 우위가 `+0.01671/+0.01276`,
  CI95가 0을 포함해 승격 실패.
- ㅋ exposure 0과 1–3에서 TRUE가 TOKEN보다 `-0.31559/-0.18465`, 4+에서는
  `+0.02829`; cold body 선택이 병목이다.

구조 prior와 exact online memory의 역할 분리는 유효하다. 4배·3시드는 사전 게이트에
따라 아직 열지 않는다. 다음은 calibration만으로 family·exposure별 TRUE alpha를 고정하고
동일 shared exact-memory에 인계하여 ㅋ cold-start 손실을 제거할 수 있는지 검증한다.

코드 SHA256: `45109ee8af6160c8a4ccf08ecadab4ea8ba9f4e884f20eaec67261697ab50108`.

