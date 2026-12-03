# GLIM4-02 재사용 관계법칙 질량 감사 계약

작성일: 2026-08-28  
상태: `SEALED_BEFORE_AUDIT`

## 질문 하나

GLIM4-01 Boosted Relation Laws에서 보인 TRUE 우위가 단순히 글자당 선택비트 수가 적어서가
아니라, canonical GLIM 관계법칙이 자연자료의 큰 부분을 실제로 더 잘 설명해서 생겼는가?

## 고정 입력

| 학습 글자 | 파일 | SHA256 |
|---:|---|---|
| 25K | `GLIM4_01_BOOSTED_RELATION_LAWS_SCALE_25K.json` | `41093C7928F5C71CC09F8D67E570D533CC78EF3ABF945F2FEDF2679E1F3D23FD` |
| 100K | `GLIM4_01_BOOSTED_RELATION_LAWS_SMALL.json` | `803CB08CDD09B233F279C3E9A73CADC14D67C7A272E6D3DF977F9C0ACB0DE701` |
| 400K | `GLIM4_01_BOOSTED_RELATION_LAWS_SCALE_400K.json` | `73446A57F8A70978C5682837795DF572E2D0D13A5CF4E47E23FFF6626F70558A` |
| 1M | `GLIM4_01_BOOSTED_RELATION_LAWS_SCALE_1M.json` | `CED96CA3C43DB2302CDFF1616BE8E7A24050A2B8F354DDCEF93EDA27D2FF1227` |

새 학습, 새 split, threshold 탐색은 하지 않는다.

## 분해식

TRUE/SHUFFLE의 글자당 선택수 `c`, 선택당 BPC `l`이면 글자 BPC는 `c*l`이다. 전체 격차를
대칭 분해한다.

```text
code-length component = mean(l_true,l_shuffle) * (c_shuffle-c_true)
predictor component   = mean(c_true,c_shuffle) * (l_shuffle-l_true)
total gap             = 두 component의 합
```

relation lane 자체의 canonical 소유분은 다음으로 잰다.

```text
ownership = TRUE relation-ablation delta - SHUFFLE relation-ablation delta
ownership fraction = ownership / TRUE relation-ablation delta
```

## 통과문

다음을 모두 만족해야 `PASS_LARGE_REUSABLE_CANONICAL_LAW_MASS`다.

1. 25K/100K/400K/1M 모두 `SHUFFLE choice-BPC - TRUE choice-BPC > 0`.
2. 400K와 1M 모두 choice-BPC 우위 `>=0.01`.
3. 400K와 1M 모두 전체 글자 BPC 우위 중 predictor component 비율 `>=0.50`.
4. 400K와 1M 모두 relation-lane canonical ownership `>=0.01 choice-BPC`.
5. 400K와 1M 모두 relation-lane 이득의 canonical ownership fraction `>=0.50`.

하나라도 실패하면 이 계열은 `큰 재사용 법칙`의 증거가 아니다. tree 수, 깊이, boosting
round를 바꾸지 않고 닫는다.

