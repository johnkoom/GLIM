# GLIM4-A SDTL→RPPER TRUE 100M 통합 판정

날짜: 2026-08-30  
판정: `PASS_EXACT_SDTL_RPPER_100M__78P16MB__P95_6P53US`

## 최종 실제값

```text
live rows                    41,313,682
RPPER value artifact        38,187,806 B
SDTL address+prefix         39,968,558 B
combined                    78,156,364 B
original ELCC              504,175,185 B
combined/source                 15.5018%
source reduction                84.4982%
reduction vs TVC 105.33MB       25.7956%
```

첫 artifact의 key-order wiring 문제를 고친 뒤 동일 locked codec을 SDTL colex value order로 다시 빌드했다.
4,131만 posterior의 standalone 전수 exact를 재통과했고, SDTL manifest hash도 직접 연결됐다.

실제 통합 query는 live 32,768개(overflow 382개 포함)+absent 32,768개에서 membership과 reduced KT
numerator/denominator가 전부 source와 같았다. warm 9회 end-to-end address+posterior p50은 `6.365us`,
p95는 `6.533us`로 잠근 `15us` gate를 통과했다.

## 판정 경계

```text
맞음:
  GLIM bit exact 학습장부의 frozen 배포본을 100M 원본의 15.50%로 줄이고 microsecond read할 수 있다.

틀림:
  장부의 BPC가 좋아졌거나 의미·장거리 relation 학습법이 생겼다는 주장.

미확인:
  이 predictor 품질이 10M 이상 Transformer를 이긴다는 주장.
```

최종 판정은 `PASS_EXACT_SDTL_RPPER_100M__78P16MB__P95_6P53US`다.
