# GLIM4-02 GTRS 단일 mechanism 뒤 전체역사 감사

작성일: 2026-08-27  
판정: `MECHANISM_PASS__NATURAL_SEMANTIC_ROUTE_CLOSED__DO_NOT_SCALE`

## 봉인 결과

| 항목 | 결과 |
|---|---:|
| TRUE 미관측 operation 정확도 | `100.0000%` |
| TRUE 미관측 BPC | `0.033157` |
| SHUFFLE 미관측 정확도 / BPC | `0.0977% / 33.077204` |
| TOKEN 미관측 정확도 / BPC | `0% / 32.8672` |
| TOKEN 관측 operation 정확도 | `100.0000%` |
| NO_TRANSPORT 정확도 | `0%` |
| ORDER_SWAP 정확도 / BPC | `0% / 17.589718` |
| RESET BPC | `13.4476` |
| ADDRESS_PERMUTE / CONTENT_PERMUTE 정확도 | `0% / 0%` |
| 관계상태 | `512 x 68 float32 = 139,264 bytes` |
| noncommuting event pairs | `5,379` |
| matrix transport 등가오차 | `0` |
| legal joint mass 최대오차 | `2.44e-15` |

모든 사전문은 통과했다. strict한 의미는 하나다.

```text
여러 주소-내용 결속을 쓴 뒤에도,
이후 bit 사건의 ordered group action이 관계축을 직접 운반하면
결속·순서·미관측 program 합성을 고정 크기 상태에서 정확히 보존할 수 있다.
```

## 실제로 고친 과거 실패

- GRBE의 `marker + source` 가산 hidden은 역할-내용 결속을 잃었다. GTRS는 주소축과
  내용축을 관계행렬로 분리해 주소/내용 치환에서 모두 붕괴했다.
- TAPES/KPS는 GLIM 작용자를 한 latent vector에 적용했다. GTRS는 이미 저장된 관계의
  내용축을 미래 사건이 직접 운반했고 ORDER_SWAP에서 붕괴했다.
- TOKEN은 관측 operation 1,540개를 저장하면 100%였지만 미관측 조합에서는 0%였다.
  TRUE는 character action table 없이 116 bit-event 규칙을 합성해 100%였다.

따라서 `관계축의 미래 운반`은 이전 단일-state 실험에 없던 실제 계산차이다.

## 왜 이것을 새 의미뇌 성공이라고 부르면 틀린가

### 1. 정답법칙을 실험이 미리 GLIM action으로 만들었다

합성 target은 바로 그 canonical bit action으로 정의됐다. TRUE 100%는 학습된 의미발견이
아니라 compiler와 relation algebra가 설계대로 닫힌다는 correctness proof다. SHUFFLE과
미관측 TOKEN이 무너진 것도 이 과제에서는 구조적으로 예정된 결과다.

### 2. transport·binding의 일반 원리는 이미 알려져 있다

관계행렬의 outer-product write는 fast-weight/TPR/VSA 계보다. 저장된 행렬을 이후
group action으로 운반하는 것은 SHiPPO의 two-sided transported memory와 가깝다. 이번
조합의 GLIM 구현은 새롭지만 일반 predictive-state 원리를 세계 최초로 발명한 증거는 아니다.

### 3. 현재 action은 학습되지 않았다

optimizer step은 0이다. 무엇을 write할지, 어느 관계를 읽을지, 자연 next-symbol error가
어느 action에 credit를 줄지는 전부 미검증이다. 즉 `State/Compose/Read`의 표현상한만
통과했고 자연 `Write/Credit/Query discovery`는 비어 있다.

### 4. 상태비용도 아직 우위가 아니다

네 결속에 139,264 byte이므로 현재 구현은 결속당 약 34KB다. 문맥길이와 무관한 것은
맞지만 Transformer보다 작거나 빠르다는 측정은 없다. component별 dihedral action은
고정 cho/jung/jong block으로 분해되므로 완전한 비환원 관계대수도 아니다.

## 기존 자연증거와 충돌검사

- bit analogical transport 자연판은 calibration에서 alpha `0`이었다.
- GAST 자연판은 적용질량 `0.027%`, gain `-0.000016 BPC`였다.
- KPS/TAPES의 generic body 이득은 컸지만 TRUE가 TOKEN을 이기지 못했다.
- program-logit 압축 oracle은 SHUFFLE이 TRUE보다 `0.058987 BPC` 좋았다.

따라서 `canonical glyph action이 자연 의미변환이다`라는 하위가설은 이미 여러 번
반증됐다. GTRS action을 그대로 자연 corpus에 붙이는 실험은 금지한다.

## 기본가설 점검

유지:

```text
의미관계는 말뭉치 흐름에서 학습해야 하고,
관계를 보존하려면 주소축과 내용축 및 이후 변환경로가 분리되어야 한다.
GLIM compiler는 합법 출력과 미관측 구성의 계산을 맡는다.
```

폐기:

```text
초중종·획 bit의 고정 작용을 자연 의미의 변환법칙으로 두면
합성 성공이 자연어로 이어진다.
```

## 다음 한 질문

다음 실험을 바로 열지 않는다. 먼저 새 후보는 외부가 정답 action을 주지 않아도
next-symbol 오차만으로 다음 세 항목을 함께 식별하는 식을 내야 한다.

1. 언제 관계를 쓸지.
2. 현재 어떤 주소로 읽을지.
3. 어떤 미래변환만 저장관계에 적용할지.

단순 learned gate를 GTRS에 붙이면 attention/fast-weight/SHiPPO controller 재탕이다.
다음 허가조건은 `GLIM compiler 때문에 그 latent discovery의 state/update/sample 수가
동일 control보다 줄어드는 구성적 불변량`이다. 이것이 없으면 GPU·자연어·스케일링은
열지 않는다.

## 산출물과 SHA256

- code: `C68AF745997AB8521B99F40C717090A6566FFC9D63058BE02DB4921F00FF7DE7`
- result: `1F0F91E55AFDF4C299D7C01559341CC9E7093A4BA7277112C907F9F8667E8FE9`
- contract: `6BFB1A960C6961E5817224055E444D9BE216134AC723C51B9DA0E7CD74B5ED33`
- pre-gate: `0B0E7CCC1E5C6F9897C4A1A124CB103E748FC28E60D48B8711E3E7A63FECC4B9`
