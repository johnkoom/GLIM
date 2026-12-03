# GLIM4-P 연속탐색 Cycle 86 — 자연 인증술어 ownership 삼중조건 감사

작성일: 2026-08-29  
대상: `GLIM4-P/RAPI`  
상태: `NO_KNOWN_NATURAL_CERTIFICATE_MEETS_OWNERSHIP_NONLOCAL_MASS_INTERSECTION`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 질문과 비용 분리

글림비트로 큰 장부를 조회하면서 학습 parameter를 작게 만드는 것은 가능하다.

```text
Theta = 공유 규칙·술어·가중치 parameter
W(n)  = 현재 문맥의 작업장부·인덱스·증명 cache
D     = 학습 corpus 또는 외부 저장소
```

자모 분해를 쓴 EACL 2023 결과는 embedding/decoder parameter를 11.4M에서 36k로
99.6% 줄이면서 번역 품질을 유지했다. 따라서 **자모의 조립규칙이 parameter sharing을
크게 만든다**는 명제는 실증 근거가 있다.

근거: https://aclanthology.org/2023.eacl-main.172/

그러나 이는 vector 모델의 입력·출력층 결과이며, `W(n)`의 문맥정보 하한이나 전체 저장비용을
줄였다는 결과가 아니다. exact 문맥을 서로 다르게 읽어야 하면 구별 가능한 문맥 수만큼
장부 bit가 필요하다. 글림은 그 장부의 **주소와 반복 규칙**을 싸게 만들 수 있지만,
고유한 사건·관계 자체를 무조건 없애지는 못한다.

## 자연 closed certificate 수기 감사

RAPI 술어는 `(E,D,H,w)`가 함께 닫혀야 한다.

```text
E: raw GLIM proper-part에서 술어를 만든다
D: 그 술어가 필요로 한 raw proper-part를 복구한다
H: 미래의 legal NextChoice까지 유한·비순환 인과경로를 갖는다
w: 정규화된 다음 선택 확률에 직접 기여한다
```

추가로 `GLIM proper-part necessity`, `nonlocal`, `자연 적용질량 >= 5%`,
matched `TRUE-SHUFFLE/TOKEN >= 0.03 BPC`를 동시에 요구한다.

### 후보 A — 용언 어간의 모음조화와 `-아/-어`

```text
E: 마지막 어간 중성의 모음 부류를 읽는다
D: 판단에 필요했던 중성 부류를 복구한다
H: 뒤따르는 -아/-어 첫 모음을 예측한다
```

raw 자모 proper-part가 선택 원인이므로 GLIM ownership은 성립 가능하다. 같은 길이에서
중성만 바뀌어 suffix choice가 달라지므로 비동형 상태도 만들 수 있다.

하지만 현대국어 규칙은 특정 모음초성 용언 접사에 한정되고 생산성이 약해지는 중이다.
논문 corpus도 형태 주석으로 어간·접사 경계를 받았다. 따라서 raw 무주석 RAPI oracle이
아니며, 비국소 일반 문맥주소가 아니라 이미 봉인된 GLIM-C 형태·음운 규칙 계열이다.

근거: https://doi.org/10.1017/S0952675724000071

판정: `OWNED_BUT_LOCAL_AND_BOUNDARY_SUPERVISED`.

### 후보 B — 주체높임 `-시-`

주어 쪽 높임 대상과 술어의 `-시-`는 비국소 관계 후보지만, 최근 분석은 단순 통사적
주어 일치보다 담화의 인간 지시자와 pragmatic proximity가 표적을 정한다고 본다.

근거: https://doi.org/10.3765/plsa.v8i1.5534

`-시-`라는 고정 문자열은 TOKEN도 그대로 식별한다. 더 중요한 인간성·사회관계·근접성은
자모 proper-part만으로 복구되지 않는다. 자모 일부만으로 술어를 만들면 동음·부분일치가
대량의 거짓 grounding을 낳는다.

판정: `NONLOCAL_BUT_NOT_GLIM_OWNED`.

### 후보 C — 의성·의태어의 모음조화

반복 음절 사이의 밝고 어두운 모음 부류는 자모 proper-part에 직접 있고 한 음절 밖까지
결합하므로 ownership과 짧은 nonlocal composition 후보가 된다.

그러나 corpus 연구는 손으로 고른 100개 4음절 중첩 의태어에서 음운-의미 대응이
범주적이지 않고 느슨하다고 보고했다. 전체 자연언어 적용질량 5%와 예측소유권 0.03 BPC를
지지하지 못한다.

근거: https://doi.org/10.17959/sppm.2018.24.1.29

판정: `OWNED_AND_COMPOSITIONAL_BUT_NARROW_AND_GRADIENT`.

## 도출된 삼중조건

현재 자연후보는 다음 셋 중 둘까지만 만족한다.

```text
1. GLIM proper-part가 인과적으로 필요하다.
2. 단어 내부의 국소 정규화가 아닌 비국소 관계다.
3. 일반 corpus에서 gate를 넘길 적용질량과 예측이득이 있다.
```

- 모음 접사교체: `1`, 일부 조립성은 있으나 `2·3` 미확인/실패
- 높임 관계: `2`, 적용질량 가능성은 있으나 `1` 실패
- 의태어 조화: `1·2`, `3` 미확인/근거 부족

이는 불가능성 정리가 아니라 **현재까지 알려진 자연 oracle의 교집합이 비었다**는
감사결과다. 이 때문에 RAPI를 코드로 옮기면 기존 형태규칙이나 lexical ledger를 재발명할
가능성이 높다.

## 판정

`NO_READY_CANDIDATE__PARAMETER_ECONOMY_CONFIRMED_AS_POSSIBLE_BUT_TOTAL_MEMORY_AND_NATURAL_ORACLE_UNRESOLVED`.

다음 탐색은 `GLIM proper-part necessity + nonlocal + >=5% mass`를 동시에 갖는 현상을
찾거나, 자연언어의 고유 사건 leaf를 저장하지 않고도 legal next-choice만 보존하는
lossy sufficient-state 정리를 도출하는 방향으로 제한한다.
