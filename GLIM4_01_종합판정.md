# GLIM4-01 종합판정

## 결론

`PASS_DIRECT_BITFLOW_AND_CODE_OWNERSHIP__HOLD_HIGH_PERFORMANCE`

GLIM raw bitstream은 직접 학습할 수 있고, 256-bit 상태로 상위 5,000 자연 단어형을
충돌 없이 구별했다. C2 고정-lag 숲의 장거리 split은 인과효과가 없었지만, C3 경계정렬
법칙은 `char_back>=4`를 끊을 때 네 규모 모두 유의하게 악화했다. 따라서 단어 규모
bit-flow 사용까지는 증명했다. 격리형 4-round XOR 법칙은 1M BPC를 `6.39601`까지
낮췄고, 동일 코드쌍 전역재배정 TOKEN 대조를 네 규모 모두 `0.15 BPC` 이상 이겼다.
따라서 canonical GLIM 코드 배치 소유권도 증명했다. 그러나 생성은 여전히 횡설수설이며
Transformer 경쟁 알고리즘이나 GLIM4 완성 모델로 승격할 수준은 아니다.

## 01 내부 단계

- 01A: packed integer Boolean rule이 COPY/XOR/합법 GLIM grammar를 학습. PASS.
- 01B: top-5,000 word exact signature/state collision 0, weighted coverage 1.0. PASS.
- 01C V2.1: 전역 clause가 grammar-node-only보다 문자 BPC 0.06855 악화. FAIL.
- 01C2: node별 raw-lag Boolean tree. held-out gain 양수지만 lag 65~256 causal shuffle
  `-0.000261`, CI95 `[-0.000605,+0.000082]`. WORD-FLOW FAIL.
- 01C3: 같은 256-bit tape를 문자경계 `(char_back, bit_from_end)`로 정렬. 네 규모에서
  far causal CI95 양수. WORD-FLOW PASS.
- 01D: 격리형 boosted XOR 법칙과 TOKEN 소유권 PASS, 고성능·자연생성 HOLD.

## C3 동일 모델 규모곡선

| train chars | TRUE char BPC | C2 대비 개선 | SHUFFLE char BPC | TRUE ownership | far shuffle bit BPC | CI95 low | splits / far |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 25k | 7.11885 | +0.03322 | 7.22894 | +0.11009 | +0.000566 | +0.000008 | 71 / 19 |
| 100k | 6.91911 | +0.07252 | 7.09842 | +0.17931 | +0.002400 | +0.001367 | 336 / 41 |
| 400k | 6.81034 | +0.04207 | 6.98959 | +0.17926 | +0.001053 | +0.000451 | 1,224 / 123 |
| 1M | 6.77307 | +0.07313 | 6.94394 | +0.17087 | +0.001479 | +0.000751 | 2,401 / 220 |

25k→100k, 100k→400k, 400k→1M은 각각 -0.19974, -0.10878, -0.03726 BPC다.
C2의 마지막 -0.00620 포화보다 낫지만 기울기는 계속 둔화한다. far causal 효과도
TRUE와 SHUFFLE 중 어느 쪽이 큰지 규모마다 바뀐다. 장거리 사용은 증명됐지만 그 장거리
이득 자체가 GLIM 고유하게 스케일된다는 주장은 성립하지 않는다.

## C4/C5X 법칙 합성 판정

C4는 JOINT·NEAR·WORD·FAR 독립 count 법칙을 최종 logit에서 합쳐 C3를 네 규모 모두
0.035~0.055 BPC 개선했다. 그러나 명시 WORD/FAR 제거 CI는 400k·1M에서 0을 걸쳤다.

C5는 base train을 75%로 줄인 설계 때문에 100k 7.03104로 실패했다. C5X는 최종 base를
train 100%로 유지하고 두 fold의 반대편 base 예측으로 WORD/FAR residual target을 만든다.

| train chars | C5X TRUE BPC | C4 대비 개선 | SHUFFLE BPC | TRUE ownership | WORD/FAR 제거 bit BPC | CI95 low |
|---:|---:|---:|---:|---:|---:|---:|
| 25k | 7.06514 | -0.00098 | 7.21214 | +0.14700 | +0.000611 | +0.000331 |
| 100k | 6.86081 | +0.01606 | 7.07741 | +0.21660 | +0.001797 | +0.001351 |
| 400k | 6.72020 | +0.03941 | 6.91902 | +0.19882 | +0.003682 | +0.003174 |
| 1M | 6.68100 | +0.05744 | 6.88234 | +0.20134 | +0.004699 | +0.004175 |

C5X의 residual 인과효과는 규모와 함께 단조 증가했다. 현재 01 최고 학습기다. 다만
SHUFFLE도 400k부터 residual 법칙을 배우므로 이 증가 전체를 GLIM 고유효과라 부르지 않는다.

## 모델 상태·관계 실험

- State-512/16글자: 100k 6.85758로 0.00323 개선했지만 새 9~16글자 shuffle은
  `+0.000014`, CI95 `[-0.000075,+0.000103]`. 추가 상태 미사용으로 폐기.
- adjacent XOR relation: 100k 6.83240, C5X보다 0.02842 개선. relation-only shuffle은
  TRUE `+0.04007`, CI95 `[+0.03697,+0.04317]`로 강한 인과효과.
- 같은 relation 모델 400k는 6.76059로 C5X 6.72020보다 0.04038 악화하고 relation split이
  1,920개로 폭증. 신호는 진짜지만 동일 후보풀에서 raw 법칙을 밀어내는 crowding으로 판정.

## 격리형 boosted XOR 법칙

raw C5X를 그대로 보존하고 인접 글자 동일위치 XOR/both-valid를 별도 residual lane으로
격리했다. 그 lane만 4회 Newton 법칙으로 순차 교정했으며 학습률은 고정 `0.5`다.

| train chars | TRUE BPC | SHUFFLE BPC | 소유격차 | relation 제거 bit BPC | CI95 low | weight |
|---:|---:|---:|---:|---:|---:|---:|
| 25k | 7.04558 | 7.20440 | +0.15882 | +0.002122 | +0.001357 | 0.50 |
| 100k | 6.81518 | 7.03663 | +0.22145 | +0.005323 | +0.004204 | 0.50 |
| 400k | 6.56363 | 6.80697 | +0.24333 | +0.015777 | +0.013717 | 0.75 |
| 1M | 6.39601 | 6.60912 | +0.21311 | +0.026715 | +0.024672 | 0.75 |

25k→100k→400k→1M 기울기는 `-0.23040/-0.25154/-0.16762 BPC`다. relation 제거
효과가 규모와 함께 `0.00212→0.02671 bit BPC`로 증가해 단순 저데이터 착시가 아니다.

## 전역 TOKEN 코드 대조

모델·학습기·데이터·표본 수를 고정하고 한글에 부여된 `(code,length)` 멀티셋만 전역
재배정했다. 빈도대는 보존하지 않았으며 사전 통과선은 기존 713 계약과 같은
`TOKEN-TRUE >= 0.15 BPC`다.

| train chars | TRUE BPC | TOKEN BPC | TOKEN-TRUE | 판정 |
|---:|---:|---:|---:|---|
| 25k | 7.04558 | 7.42518 | +0.37961 | PASS |
| 100k | 6.81518 | 7.28673 | +0.47155 | PASS |
| 400k | 6.56363 | 7.09696 | +0.53333 | PASS |
| 1M | 6.39601 | 6.82532 | +0.42931 | PASS |

네 점 모두 코드쌍 멀티셋 동일, 한글 이동률 1.0, 단어상태 충돌 0, finite를 통과했다.
이는 canonical GLIM 코드 배치가 예측에 기여한다는 증거다. 다만 TOKEN 대조는 임의의
토큰 언어모델 전체를 이겼다는 뜻이 아니며, GLIM 가변길이의 빈도 적합 효과도 포함한다.

## Bit analogical transport 폐기

exact bigram을 바닥으로 두고 `a XOR b` 부분주소에서 `b XOR y` 후속 bit 연산자를
운반했다. calibration은 TRUE/SHUFFLE/TOKEN 모두 결합 weight `0`을 선택했다.
TRUE calibration BPC는 alpha `0/0.125/0.25/0.5/0.75/1.0`에서 각각
`5.47967/5.52685/5.65678/6.10901/6.75152/7.50324`로 단조 악화했다. test는 exact
bigram과 같은 `6.01540`, 이득 0이다. 조회 활성률은 0.9999이므로 원인은 coverage가
아니라 “이전 XOR 관계가 다음 XOR 연산자를 운반한다”는 가설 실패다. 재튜닝·모델화 금지.

## hard-binary 상태/라우터 폐기

- Boolean MUX recurrence: COPY32 `0.49599`, XOR7_31 `0.50640`, prefix parity
  `0.50508`. 세 task 모두 동전수준으로 `KILL_BOOLEAN_MUX_RECURRENCE`.
- lossless 128-bit tape + 2-layer XNOR router: COPY32 `0.67017`, XOR7_31
  `0.49890`, MAJORITY64 `0.90552`. 사전 0.98를 모두 실패해
  `KILL_BIT_TAPE_BOOLEAN_ROUTER`.

따라서 입력·관계가 bit라는 이유로 학습 상태와 모든 weight까지 1-bit STE로 강제하는 축은
닫는다. 다음 구조는 GLIM58 bit 위치와 관계를 레이어 끝까지 보존하되, 법칙 신뢰도와
시간 누산은 학습 가능한 연속값으로 둔다. 일반 token embedding으로 GLIM 구조를 지우는
모델은 허용하지 않는다.

## GLIM64 field-conv 폐기

token embedding과 학습 output head 없이 fixed GLIM64 bit와 인접 XOR를 시간×bit-position
2D field로 유지했다. 62,407-param causal convolution을 TRUE/TOKEN 동일조건으로 두 GPU에서
학습했다.

| train | TRUE BPC | TOKEN BPC | TOKEN-TRUE | exact bigram | TRUE-bigram |
|---:|---:|---:|---:|---:|---:|
| 100k | 7.63667 | 8.67849 | +1.04182 | 6.01546 | +1.62120 |
| 400k | 7.43889 | 8.43563 | +0.99675 | 5.48239 | +1.95650 |

canonical GLIM field 소유신호는 매우 컸지만 100k→400k TRUE 개선은 `0.19778`로 사전
`0.50`을 실패했다. exact bigram은 같은 구간 `0.53307` 개선해 절대격차가 오히려
`0.33530` 커졌다. 동결 field를 exact memory residual로 결합해도 calibration이
TRUE/TOKEN 모두 alpha 0을 선택했다. 따라서 독립 GLIM bit logit을 선형 합산하는
field-conv 계열은 구조 소유는 있으나 언어 joint를 못 만들어 최종 폐기한다.

다음 알고리즘 문제는 입력 표현이나 convolution 폭이 아니라 출력 결합이다. 초성→중성→
종성을 순차 실행하고 앞 조각이 다음 조각의 법칙을 조건화하는 exact-normalized GLIM
joint grammar가 필요하다. 독립 64-bit Bernoulli/선형 후보점수는 반복하지 않는다.

## sequential joint grammar 판정

같은 field body에서 출력만 exact `flag→초→중|초→종|초,중` grammar로 바꿨다.
100k open BPC는 TRUE `7.19998`, TOKEN `8.28680`; 동일 corpus 1,817 frame exact
projection은 TRUE `7.08939`, TOKEN `7.97917`이었다. independent field보다 `0.54728`
좋고 소유격차 `0.88978`은 크지만 bigram+0.75 문턱 `6.76546`을 실패했다. 입력 소유는
있으나 고정 receptive field body가 exact 문맥 기억과 장기상태를 못 만드는 병목이 남았다.

## XNOR successor memory 판정

`[현재 GLIM64, 이전 XOR 현재]` raw XNOR top-64에서 과거 successor frame을 읽어 bigram과
섞자 `6.01540→5.70100`, `+0.31440 BPC`로 이번 연구의 첫 큰 절대성능 개선이 나왔다.
그러나 TOKEN도 `5.70433`이라 GLIM 소유분은 `0.00333`뿐이었다. test query의 `81.83%`가
128/128 exact pair match여서 실제 엔진은 generic trigram memory였다.

exact match가 없는 18.17%만 분리하면 TRUE `6.04660`, TOKEN `6.16374`, 차이
`+0.11713`, CI95 `[+0.07906,+0.15520]`로 canonical partial resonance는 실재했다.
하지만 동일 current frame을 제외한 cross-frame branch, successor-supervised 단일-bit
Pearson metric 모두 calibration alpha 0이었다. 따라서 equal/diagonal weighted-Hamming
attention은 닫는다. 다음은 64개 bit-position별 장기상태와 국소 bit-graph 상호작용을
갖는 recurrent lattice로 몸통을 전면 교체한다.

## 살아남은 사실과 죽은 주장

살아남음:

- GLIM bit flow 자체를 정수/Boolean 연산으로 학습 가능.
- 단어 규모 bit 상태가 구별 가능하고, 경계정렬된 4글자 밖 bit가 held-out 예측에 인과 기여.
- 교차적합 WORD residual 법칙의 인과효과가 25k→1M에서 단조 증가.
- 인접 글림 bit XOR 관계가 held-out 예측에 큰 인과 기여.
- TRUE가 빈도대 SHUFFLE보다 네 규모 모두 문자 BPC 우위.
- 동일 코드쌍 전역 TOKEN 재배정보다 네 규모 모두 0.15 BPC 이상 우위.

죽음:

- 고정 raw lag의 장거리 split 존재만으로 word-flow 사용을 주장하는 것.
- 경계정렬 단일 결정법칙만 키우면 Transformer급으로 간다는 주장.
- raw와 relation feature를 같은 후보풀에 넣으면 규모가 클수록 좋아진다는 주장.
- 단순 state 폭 확장이 장문맥 사용을 만든다는 주장.
- 1M 기계 PASS를 완성 언어모델이나 자연 생성으로 부르는 주장.

다음 실험은 깊이·leaf·threshold 인접조정이나 CTW/PPM 재탕이 아니다. exact successor를
안전 바닥으로 두고, canonical GLIM의 부분 비트주소와 인접 XOR 관계가 과거의 후속
비트변환을 현재 문맥으로 운반하는 `analogical transport`를 알고리즘 단계에서 먼저
검증한다. exact bigram 대비 큰 사전격차가 없으면 모델을 만들지 않는다. 새 연산과 새
완성 모델이 함께 확정될 때만 GLIM4-02로 넘긴다.

## SHA256

- `GLIM4_01_BITFLOW_RULE_LEARNING_GATE.py`: `e26e701987cd567d0ac807d9e0006fc369fbdc10e57f6bee716f18556428be29`
- `GLIM4_01_NODE_CONDITIONAL_BIT_FOREST_LOCAL.py`: `6e6cc3ae8e337a384064314dcd160ec944a16a7101e773b95c69f1507875ce7a`
- 25k: `68b20ec9a973b3e5bbad0b2a1780244b8f19aaea4d4fad4d15e7dbccffeb4c49`
- 100k: `ae47c3ff71cde780abc7cbf82c0d45007e0b26f352c8c3cb5d97349b2ec6b1bd`
- 400k: `bf450df902af3fdd366b7b0fd2f6fde74e57483fd8a7adcc2cb04bc86330dc6d`
- 1M: `01abbb104730d4e8f85f9a2fbdd968bd3a7dc9dd65636b4fc117621edc648f77`
- `GLIM4_01_WORD_FLOW_CAUSAL_ABLATION.py`: `15bbefaec254beee0605d79bd734d51e15a8f0d8575c9e9508e8414c04cad580`
- `GLIM4_01_BOUNDARY_ALIGNED_BIT_LAW_LOCAL.py`: `7f9d3f3015f353ca088a2479f513140ae40a3576ce6fcbf5b4993e1561de8d02`
- C3 25k: `65401f3f776ffaeb7633f93e3faaed1735939c454255fc9373965d3c0e664ed4`
- C3 100k: `8ec44b7cee445c32fe99b84453c73e2d6c93fe5de520a760842ee641203bea69`
- C3 400k: `6b31779bf2113ab3a987ae86d9d1d3f11ccc40b362ef333b771294463cbd38ed`
- C3 1M: `aa327a14d3356239f155c1510b7e10d6c8254a2271fbc3db23407bd374172257`
- boosted code: `00ff4cd0ce09f3b2a077bf5051762f6153695b7b2aae0c49da9600a7d737fb1e`
- boosted 25k/100k/400k/1M: `41093c7928f5c71cc09f8d67e570d533cc78ef3abf945f2fedf2679e1f3d23fd` / `803cb08cdd09b233f279c3e9a73cadc14d67c7a272e6d3df977f9c0acb0de701` / `73446a57f8a70978c5682837795df572e2d0d13a5cf4e47e23fff6626f70558a` / `ced96ca3c43db2302cdff1616be8e7a24050a2b8f354ddcef93eda27d2ff1227`
- TOKEN-control code: `2d801f1fa51dddf9e7ee7d8410d56832b24ecef2cc702eb08baccd9b8840168e`
- TOKEN-control 25k/100k/400k/1M: `bb642b2e2f2efc50d0822c7a728764ec5aac2d4a74c8b651e58567ad7b826e8c` / `b5a14add714b6f236e98e6bb1801fb2745163504f74a661cfefc20b2118ba73f` / `6d29be7a691dd33c00e489514c9ff38678241f82f19bd934cf9399c099c5521b` / `b806b208a87379bf787c52b7da725190f70646060ddfd70cf14d5d9cc1fc8007`
# 실행 비트흐름 스케일 재판정

과거 GLIM3-713/714를 새 목표로 재분류했다. 이 계열은 문자 ID나 hidden vector가 아니라
가변 GLIM 실행어의 bit stream을 직접 학습하고 합법 GLIM 언어 위에서 정규화한다.

- 100K/400K/1M/2M/4M/10M TRUE projected BPC:
  `6.326414 / 5.421521 / 4.982767 / 4.796816 / 4.540922 / 4.204930`.
- paired sampled token bigram 대비:
  `-0.540594 / -0.319451 / -0.010360 / +0.129266 / +0.362028 / +0.692630`.
- 10M `2^25` TRUE 소유권: TOKEN `+0.092157`, SHUFFLE `+0.140324 BPC`.
- 10M 전체 200K raw bitstream도 TRUE `4.316989` vs token bigram `4.777289`로 역전했다.

따라서 초기 절대 BPC만으로 raw bitflow를 닫았던 종전 판단은 철회한다. GLIM4-01의 현재
주 엔진은 executable bitflow+legal grammar다. 다만 GLIM 고유분이 아직 `0.15 BPC` 문을
모두 통과하지 않았고 완성 생성모델도 없으므로 GLIM4-02 승격은 금지한다.

# Recurrent bit lattice와 bilinear metric 추가 판정

- recurrent bit lattice closed TRUE `7.385026`, TOKEN `8.316719`; 이전 sequential joint보다
  `0.295641 BPC` 악화되어 기각했다.
- full predictive `128->64` operator와 `W W^T` bilinear resonance는 TRUE/TOKEN 모두
  calibration alpha `0`; exact-memory floor `5.700997`에서 개선 `0`으로 기각했다.
# Parallel Role Tapes 판정

raw 실행 tape와 초·중·종 persistent 64-bit tape를 병렬로 둔 후보는 1M에서 부모
`5.248023`을 `5.238246`으로 낮춰 `+0.009777 BPC`만 얻었다. 사전등록 `+0.10`에 크게
미달했고 role table도 포화됐다. tape 폭·tag·alpha 조정 없이 기각한다.
# 40M 실행 비트흐름과 128-bit 문맥 판정

- 40M raw full-200K: TRUE `3.888265`, TOKEN `4.000916`, SHUFFLE `3.947927`, bigram
  `4.740827`; bigram 우위 `+0.852562 BPC`.
- 40M exact legal grammar sample-1024: TRUE `3.824234`, TOKEN `3.987041`, SHUFFLE
  `3.909736`, bigram `4.840289`; bigram 우위 `+1.016055 BPC`.
- 128-bit hierarchical suffix는 10M 무포화에서 order64 대비 `+0.047989 BPC`뿐이고
  TOKEN 이득이 더 커 기각했다.

현재 GLIM4-01 주 엔진은 order64 가변 실행 bitflow + exact legal GLIM grammar다.
# GLIM4-01 완성모델

40M TRUE bitflow를 사용 row `45,538,162`개의 sparse checkpoint로 봉인했다.

- checkpoint `737,155,368 bytes`, SHA256
  `c297f54d0deda71b5204583a23bd20dba70f4c22ae1680a85bdb54b2c93c0cf4`.
- full/sparse/strict-load BPC 모두 `3.8882645478574647`, 오차 `0`.
- 64자 sample/greedy 생성, 합법문자·정규화·finite 모두 통과.
- 판정 `PASS_GLIM4_01_EXECUTABLE_GRAMMAR_MODEL`.

Transformer 승리 비교는 없고 greedy 반복이 있으므로 super algorithm 주장은 보류한다.
GLIM4-02 번호는 사용하지 않는다.
