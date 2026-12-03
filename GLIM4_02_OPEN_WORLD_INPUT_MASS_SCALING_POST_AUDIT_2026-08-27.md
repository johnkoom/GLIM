# GLIM4-02 미관측 입력 기회질량 실험 뒤 전체역사·기본가설 감사

작성일: 2026-08-27  
판정: `KEEP_OOV_AS_ROBUSTNESS_FEATURE__CLOSE_AS_PRIMARY_SCALING_ENGINE`

## 봉인 결과

| train prefix | 다음 2M의 미관측 한글 token | type | 전체 문자 질량 | 낙관적 uniform proxy |
|---:|---:|---:|---:|---:|
| 1M | 1,154 | 227 | `0.0577%` | `0.007759 BPC` |
| 10M | 112 | 31 | `0.0056%` | `0.000753 BPC` |
| 40M | 10 | 9 | `0.0005%` | `0.000067 BPC` |
| 100M | 14 | 4 | `0.0007%` | `0.000094 BPC` |

100M의 네 사전문은 모두 실패했다. 100M proxy는 10M의 `0.125x`라 데이터가 커질수록
이 슬롯은 커지는 것이 아니라 거의 소멸했다.

## 원인

648/667은 의도적으로 감춘 입력 음절에서 canonical GLIM compiler가 TOKEN/SHUFFLE보다
잘 작동한다는 능력시험이었다. 이번 감사는 그 능력이 자연 연속 corpus에서 얼마나 자주
필요한지를 분리했다. 능력은 실재하지만 100M 다음 2M에서 사건이 14번뿐이라 전체 LM의
품질·기울기를 뒤집을 적용량이 없다.

이는 unseen-target 실패와도 구별된다.

- unseen input: 표면 GLIM program이 주어지므로 조립 가능하지만 자연 적용질량이 작다.
- unseen target: 표면이 아직 주어지지 않아 glyph structure로 lexical identity를 발명할 수 없다.

## 전체 역사와 합친 판정

1. 닫힌 어휘에서는 복호 가능한 GLIM code와 문자 ID가 정보동형이며 compiler simulation이
   가능하다.
2. 미관측 입력은 GLIM의 진짜 소유 슬롯이지만 현재 자연 corpus의 주력 성능축은 아니다.
3. 미관측 출력은 의미주소 부재로 실패했다.
4. legal joint output과 forced path compiler는 정확성·강건성·일부 계산절약을 주지만 의미
   predictive state를 대신하지 않는다.
5. 따라서 `GLIM OOV 조립을 키우면 Transformer 대비 데이터 slope가 뒤집힌다`는 경로를 닫는다.

## 기본가설 재감사

유지:

```text
GLIM은 raw executable stream, 합법 공동출력, 미관측 입력 조립을 정확히 담당한다.
말뭉치 의미관계는 별도 predictive engine이 학습해야 한다.
```

폐기:

```text
미관측 한글 조립의 국소 대격차가 자연 대규모 LM의 전체 품질·스케일 기울기로 확대된다.
```

현재 남은 병목은 다시 하나다. 자연언어 관계를 압축하는 일반 engine의 새 불변량이 없으면,
GLIM compiler만으로 최종 목표의 품질축을 달성할 수 없다. OOV threshold나 평가창을 바꿔
재시험하지 않는다.

## 증거

- result SHA256: `6AEA066A49995084BDA4CCF0C0BA76AE07A4BC585E08E4D7314D0D28430B31F5`
- code SHA256: `F063B675A5EF10B52235E6EDE455E41BD85D4C940511D19697AF98FCB5CA1AF1`
- contract SHA256: `AE1FECC1CB7CCC626FA7E9A48C3B53726C3637A23F84DCF655926C281E57AD42`
- `GLIM3_648/667` 계보
- `GLIM4_02_OPEN_WORLD_TARGET_COMPILER_POST_EXPERIMENT_WHOLE_HISTORY_AUDIT_2026-08-27.md`
- `GLIM4_02_RELATION_MEMORY_TRILEMMA_AND_NEXT_CANDIDATE_GATE_2026-08-27.md`

