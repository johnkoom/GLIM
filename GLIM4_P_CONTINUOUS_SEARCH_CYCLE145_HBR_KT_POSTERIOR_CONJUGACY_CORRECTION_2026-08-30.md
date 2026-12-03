# GLIM4-P 연속탐색 Cycle 145 — HBR-KT posterior conjugacy 교정

작성일: 2026-08-30  
후보: `GLIM4-P/HBR-KT`  
판정: `POSTERIOR_REPAIRED__READY_LATER_WITHDRAWN_BY_CYCLE148`

## 적발한 오류

Cycle143의 원래 식은 fitted CONTEXT word degree만 사용했다.

```text
p_old(w|b) = (k_w+1/2)/(e_b+n_b/2)
```

이는 합이 1인 고정 class distribution이지만 현재 prefix에서 같은 word가 나온 횟수 `a_w`를 posterior에
반영하지 않는다. 따라서 “exact posterior predictive”라는 명칭은 틀렸다.

한 WORD block 안에 `w1,w2`, fit count가 둘 다 0이라고 하자. prefix A=`w1`, B=`w2`이면 원래 식은
두 history에서 `p_old(w1)=1/2`로 같다. KT conjugacy는

```text
p(w1|A) = (0+1+1/2)/(0+1+2/2) = 3/4
p(w1|B) = (0+0+1/2)/(0+1+2/2) = 1/4
```

를 요구한다. 즉 원래 Read는 관측 증거 보존과 필요한 history 구별성을 하나 잃었다.

## 교정된 posterior Read

현재 prefix의 fit-known word count를 `a_w`, WORD-block count를
`c_b=sum_(z_W(w)=b) a_w`, `m=sum_b c_b`라 한다.

SEGMENT-block posterior `omega_a(h)`에서는 word identity likelihood가 모든 `a`에 공통이라 소거된다.
따라서 Cycle143의 `R_a(h)`는 그대로다.

다음 WORD-block과 WORD predictive는 다음으로 교정한다.

```text
p(b|a,h) = (e_ab+c_b+1/2)/(e_a+m+B_W/2)

p(w|b,h) = (k_w+a_w+1/2)/(e_b+c_b+n_b/2)

q(w|h) = sum_a omega_a(h) p(z_W(w)|a,h) p(w|z_W(w),h)
```

정규화는 직접 닫힌다.

```text
sum_(w:z_W(w)=b) (k_w+a_w+1/2) = e_b+c_b+n_b/2
sum_b p(b|a,h) = 1
sum_a omega_a(h) = 1
therefore sum_w q(w|h) = 1
```

## sparse executable-trie 합

fitted numerator를 미리 저장한다.

```text
T[v,b] = sum_(w below v,z_W(w)=b) (k_w+1/2)

A[v,b,h] = sum_(w below v,z_W(w)=b) a_w

F_b(h) = [sum_a omega_a(h)
          * (e_ab+c_b+1/2)/(e_a+m+B_W/2)]
          / (e_b+c_b+n_b/2)

M(v|h) = sum_b F_b(h) [T[v,b]+A[v,b,h]]
```

`A`는 현재 segment의 최대 63개 fit-known events만 순회해 sparse하게 만든다. 따라서 모든 known word를
전수 호출하지 않으면서 교정된 `q`의 subtree mass와 exact 동일하다.

## State·Compose 교정

Cycle143의 `tail`을 WORD-block ID로 두면 같은 block 안의 `a_w`를 복원할 수 없다. 다음으로 고친다.

```text
tail(X) = last min(number of closed word events,63)
          elements of {fit-known WORD ID, OOV}
```

`active`에서 `a_w,c_b,m`을 결정적으로 재생한다. 길이는 여전히 최대 63이고

```text
r(A++B) = (r_A+r_B) mod 64
tail(A++B) = suffix_63(tail_A ++ tail_B)
```

이므로 Cycle132의 Compose 증명은 변하지 않는다. block ID보다 word ID 폭이 크므로 operational-state
bits와 RAM에는 그 실제 폭을 센다.

## 실패사·공학 경계

이 교정은 새 knob가 아니라 KT posterior가 요구하는 빠진 sufficient statistic 복원이다. exact follower
row를 추가하지 않고 현재 bounded prefix 안의 최대 63개 word count만 쓴다. 따라서 FCG/장부로 돌아가지
않는다.

반면 HBR branch가 반복 word cache 이득만 먹을 위험은 커졌다. natural 판정에서는 반드시 다음을 같이
보고한다.

```text
full HBR-KT
block-only ablation: a_w를 block 안에서 균등 c_b/n_b로 분산
last-4 history
TRUE / SHUFFLE / TOKEN
```

GLIM 소유권은 full-vs-ablation 이득이 아니라 동일 full law의 TRUE가 두 control을 이기는 차이만이다.
block-only ablation은 이득의 출처를 반복 cache와 block relation으로 분리하는 진단이며 성공관문을
대체하지 않는다.

## 판정

Cycle143의 원래 `p(w|b)`와 WORD-block tail은 철회한다. 위 교정 뒤 KT conjugacy, history 구별성,
normalization, bounded Compose가 동시에 닫힌다. 아직 code/run은 0회이므로 결과 뒤 수리가 아니다.
Cycle144 toy는 이 교정식을 권위식으로 사용하고 READY 상태를 유지한다.
