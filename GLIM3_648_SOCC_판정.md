# GLIM3-648 Safe OOV Composition Calibrator 판정

## 결론

**PROMOTE — GLIM 고유 OOV 입력 조립 알고리즘.**

학습에서 완전히 가린 음절의 embedding을 `UNK↔주소` 사이 scalar 하나로 보정했다.
calibration/test 문자는 겹치지 않으며 test target은 alpha 선택에 쓰지 않았다.

### 재현

| 규모 | 완전 통과 | 일반 OOV TRUE gain | ㅋ 가획 TRUE gain |
|---|---:|---:|---:|
| 1배 10M/300step | 2/3 | `+0.10439` | `+0.16986` |
| 4배 40M/1200step | **3/3** | **`+0.19607`** | **`+0.11572`** |

4배에서 TRUE alpha는 `0.10/0.20/0.20`, TOKEN과 빈도대 SHUFFLE alpha는 3시드
모두 `0`. 따라서 4배의 전체 gain이 그대로 GLIM 소유권이며 모든 개별 paired
CI 하한이 양수였다.

세 팔은 225,216 trainable parameter, 초기값, body와 joint head가 동일하다.
alpha0=UNK와 alpha1=raw endpoint 최대 오차 0, cal/test 문자·위치 overlap 0,
train raw heldout 노출 0, 외부 pretrained model/weight/embedding/teacher 0이다.

## 주장 경계

승격 범위는 **unseen Hangul input 뒤 next-known-character**다. 전체 LM BPC나 unseen
target 생성은 아직 아니다. 다음 판은 같은 원리를 OOV 출력에 확장한다.

코드 SHA256: `27554f39d043ac52029167e1b41b878762658a2467f38d6bd621115213fa660d`.
