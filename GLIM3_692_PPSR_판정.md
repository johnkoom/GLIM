# GLIM3 692 PPSR 판정

- 판정: `KILL_PPSR_NO_LARGE_GLIM_OWNED_GAIN`
- BASE BPC: `5.6461672102`
- TRUE BPC: `5.6131665772`
- SHUFFLE BPC: `5.6039160603`
- BASE 대비 TRUE: `+0.0330006330 BPC`
- SHUFFLE 대비 TRUE: `-0.0092505168 BPC`

기술 감사(noncommutative primitive program, orthogonal operator, step0 exact,
equal parameters, finite)는 통과했다. 그러나 TRUE가 SHUFFLE에 패해 글림 조립
의미가 개선의 인과적 원인이라는 소유권 문턱을 통과하지 못했다. 이 계열은
튜닝하거나 3시드/4배 데이터로 확대하지 않는다.

