# GLIM3-648 SOCC 사전설계

## 발명 질문

647에서 TRUE 주소는 임의 주소보다 압도적으로 덜 망가졌지만, raw 100% 주입은
UNK보다 불안정했다. 학습에 없던 음절의 입력을 `UNK embedding`과 `GLIM composition`
사이에서 보정하면 절대 utility와 GLIM 소유권을 동시에 살릴 수 있는가?

## 알고리즘

```text
e_alpha(x_oov) = (1-alpha) * e_UNK + alpha * e_address(x_oov)
alpha in {0,.02,.05,.10,.20,.35,.50,.75,1.0}
```

TRUE·TOKEN·빈도대 SHUFFLE는 동일 모델·주소 투영·scalar alpha 하나를 쓴다. 첫 10M
통계로 고정한 heldout 문자를 빈도 교차로 calibration/test 두 집합으로 나눈다.
calibration 문자 target으로 팔별 alpha 하나를 고정한 뒤, 한 번도 보지 않은 test
문자에 적용한다. test target은 alpha 선택에 쓰지 않는다.

## 사망 게이트

40M pool·1,200 step 1시드에서 일반 OOV군과 ㅋ 가획군이 각각 모두 만족해야
3시드로 간다.

```text
TRUE selected alpha > 0
TRUE gain over alpha0 >= 0.05 BPC, paired CI lower > 0
TRUE gain - TOKEN gain >= 0.03 BPC, paired CI lower > 0
TRUE gain - SHUFFLE gain >= 0.03 BPC, paired CI lower > 0
```

alpha0는 원래 UNK와 bit-exact, alpha1은 raw 주소와 bit-exact해야 한다. 외부
pretrained model·weight·embedding·teacher는 없다. OOV 입력 뒤 next-known-char만 주장한다.
