# B70 kernel 해석 레드팀

2026-10-03. CONTRACT/kernel/proof/RESULT/WATCH와 앞서 확인한 B31/B42/B51/B52/B59·9/13 transport 계보를 대조했다. 읽기 감사이며 추가 CPU 검사·자연 학습·GPU·원본 수정 없음. 새 승인·전수감사 관문을 추가하지 않는다.

**판정: COMPONENT_PASS라는 제한된 주장은 맞음. 자연 관계 발견·시작 위치 문제 해결·② 관문 진전 성과로 읽으면 틀림.**

## 맞는 내용

- directed many-to-one field 치환은 당시 9/13 가역 swap 순열과 달리 균일분포도 변경한다. 같은 부모에 적용한 두 operator 순서와 downstream Credit은 B59 순서 불변 additive potential과 구분된다. 이는 확인한 조상 계약과의 좁은 차이이며 transport/chain rule 자체의 세계 최초 인증은 아니다.
- `apply`는 source의 η 질량을 합법 target으로 옮긴다. source/target 집합이 서로 겹치지 않고 target 내부도 일대일이어서 NumPy 누적 연산의 중복 target 문제는 이 한 operator에 없다. 두 단계 η≤.5이면 양수 부모에서 Q≥.25P가 성립한다. 비한글·EOS identity는 구현에서 한글 index 범위 밖에 작용하지 않는 것으로 정의됐다.
- `gradient`는 각 단계의 방향 미분에 downstream operator들을 적용한 뒤 최종 `counts/Q`와 내적한다. signed delta에도 `apply`가 선형으로 작동하므로 이 경로는 수학적으로 맞다. 명시적 세 상태 미분과 일치하고 유한차분 최대 오차 5.7530e−8도 기록됐다.
- 67,032개 방향 치환은 6 operator×11,172음절의 Unicode 참조 대조, 33,522 dense/point 검사는 3 field×11,174 출력이다. 전체 임의 프로그램/부모 검사의 수로 확대하지 않는다. 두 tails는 대표 슬롯이며 실제 자연 원문의 전체 Unicode 평가를 한 것은 아니다.

## 크게 읽으면 틀리는 내용

1. **162 후보 선택은 공급된 규칙의 부품 점검이다.** registry는 사람이 준 a→b,b→c 두 edge와 두 순서다. counts(400,275,325)는 공급된 forward(.5,.5)의 출력과 정확히 맞는다. 최종우도 선택과 NULL η0 동작은 확인했지만, 관계 edge/source 조건/언어적 역할을 자연 관측에서 스스로 발견한 증거가 아니다. identity/single을 포함한 후보 공간의 양성이지 독립 평가·새 문서 전이 양성도 아니다.
2. **B69 적용량 0은 아직 해결하지 않았다.** 현재 `active`는 caller가 주는 Boolean이고, source 조건 학습기·완료어절/경계 parser·q0 carrier가 없다. 공백 뒤 시작에서도 이 kernel을 호출할 수 있다는 가능성과 실제 호출·적용량·예측 개선을 구분한다. B69의 pair oracle을 이 합성의 상한으로 쓰는 것은 틀리지만, 상한에서 벗어났다는 사실 자체도 자연 이득은 아니다.
3. **22B는 전체 알고리즘 비용이 아니다.** 실행 packet 22B, codebook array 89,376B, 여섯 operator source/target map 48,608B는 논리 payload다. inverse dictionary·fragments·후보 metadata/clone·부모확률·임시 array·학습 evidence·변환/색인/host 비용은 미포함이다. 두 단계 최대3 parent 항은 검사한 동일필드 연쇄의 값이며 임의 graph/depth의 최대치가 아니다. 자연 후보 탐색 비용·총비용 우위는 미측정이다.

## 구현·계측의 적용 범위

이번 고정 fixture에서 눈에 띄는 계약 불일치는 발견하지 못했다. 하지만 parent의 길이·finite/nonnegative/정규화와 point index의 범위는 caller 전제다. 특히 `read(-1)`은 Python 음수 index를 수용한다. descriptor에는 field/role/η 검사가 있지만 일반 외부입력 API 검증까지 완료했다는 주장은 하지 않는다. 현재 정해진 합법 ordinal fixture의 PASS를 무효화하는 문제로 보지는 않는다.

WATCH의 실행시간은 1.684046초, peak working set은 **33,120,256B**다. **56,242,176B는 sampled private/peak pagefile**이며 working set/RSS라고 부르면 틀림. 두 값 모두 128MiB 상한 안이다. 이 실행 비용은 162 공급 후보 부품검사의 비용으로, 자연 LM 추론/학습 성능 비교값이 아니다.

**채택:** 합법 directed transport·역순 차이·최종 Credit의 제한된 kernel 자산. **보류:** 자연 relation/source/query 발견, B69 시작 위치 적용 해결, 독립 문서 전이, canonical 소유권·총비용·② 완료. 새 부품은 확보했지만 단계 숫자를 올릴 근거는 없다. 목표는 활성 유지한다.
