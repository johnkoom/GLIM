# GLIM3-649 Compositional Open-Vocabulary Output 판정

## 결론

**전체 codebook FAIL / ㅋ 가획 출력 신호 PARK.**

- 일반 unseen target: TRUE `11.67269 BPC`; TOKEN보다 `-0.31670`, SHUFFLE보다
  `-0.51603`. 모든 게이트 실패.
- ㅋ unseen target: TRUE `10.22856 BPC`로 uniform `10.82734`보다 `0.59878` 낮음.
  TOKEN 대비 `+1.17526`, SHUFFLE 대비 `+0.42724`.
- step0 차감 학습 소유권도 ㅋ군에서 TOKEN `+0.83921`, SHUFFLE `+0.35039`로 양수.

TRUE 58-bit codebook을 전체 출력에 강제하면 known/generic 분류가 손상된다. 하지만
훈련에서 완전히 가린 초성 ㅋ target은 실제 가획 구조로 조립되는 큰 신호가 있다.
사전등록 SHUFFLE +0.50 게이트를 못 넘었으므로 649 자체는 3시드로 가지 않는다.

다음 허용 판은 dense known head를 보존하고 구조 head를 unseen ㅋ 확장 row에만 쓰는
joint hybrid 한 판이다. 649 폭·rank·학습률 튜닝은 금지한다.

코드 SHA256: `cabcfa3c854639c0348c7c90a919475b2c9b56f4a44c0a7af84d05238e84066a`.
