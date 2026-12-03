import json,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
def load(n):return json.loads((HERE/n).read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
r=load('RESULT.json');a=load('INDEPENDENT_AUDIT.json');assert a['status']=='PASS'
assert all(sha(Path(p))==h for p,h in load('START.json')['protected'].items())
w=[load('WATCH_01_diagnose.json'),load('WATCH_02_audit.json')];seconds=sum(x['seconds'] for x in w)
assert seconds<120 and all(x['exit_code']==0 and x['stopped_for'] is None for x in w)
table='\n'.join(f"| {'최초 분할' if i==0 else '재현 분할'} | {v['summary']['locked_gain_bpc']:.6f} | {v['summary']['child_cal_tuned_gain_vs_locked_parent']:.6f} | {v['summary']['oracle_child_gain_vs_locked_parent']:.6f} | {v['summary']['both_oracle_gain']:.6f} |" for i,v in enumerate(r['records']))
etas='\n'.join(f"| {'최초' if i==0 else '재현'} | {' / '.join(f'{x:.5f}' for x in v['models']['CHILD_RUN']['locked_eta'])} | {' / '.join(f'{x:.5f}' for x in v['models']['CHILD_RUN']['optimized']['CAL_ALL']['eta'])} | {' / '.join(f'{x:.5f}' for x in v['models']['CHILD_RUN']['optimized']['TEST_RAW']['eta'])} |" for i,v in enumerate(r['records']))
report=f'''# 고정된 관계분포에서 사용량 조정만으로 얻을 수 있는 개선의 범위

2026-09-12. 사후 CPU 진단·독립 최적화 검증 완료.

**재현 분할에서는 현재 관계분포·기준선·세 진행상태를 고정할 때, 정답을 보고 사용량을 최적으로 골라도 추가 개선은 최대0.009530BPC였다. 사용량 노브만으로 현재0.01문턱을 넘기는 경로는 이 조건에서 성립하지 않는다.**

## 검사한 범위

최초 progress-relation과독립문서재현의최대모델카운트,STRONG의최종설정,글자조건,
RUN2/3/4+범주는고정했다. 기존선택grid뿐아니라각범주의연속사용량0~1전체에서최솟값을찾았다.
확률은 q+eta*d이며범주별음의로그손실은볼록하다. 미분끝점과0지점을검사해최적값을구했다.
원문BPC상한에는원문만최적화한값을사용하고,EOS를포함한학습목적최적값도별도로계산했다.

원래두분할의TRAIN/CAL/TEST만읽었다. 재학습·새문서추가·후보채택은없었다.
TEST최적화는oracle,즉정답을본낙관적상한이다. 배포가능한새성능이나단계통과로쓰지않는다.
CAL연속최적화도이미공개된시험을둘러싼사후진단이며확증결과가아니다.

## 실제 수치

모든값은원문BPC개선이다. 마지막열만parent와child둘다각자oracle최적화한차이이며,
나머지열의비교대상은원래잠긴PARENT다.

| 자료 | 원래 선택 | CAL에서child사용량연속선택 | TEST oracle child 상한 | 양쪽각자oracle차이 |
|---|---:|---:|---:|---:|
{table}

최초분할에는사용량을더잘고르면남는여지가있었다. 그러나재현분할에서는CAL선택도0.008513,
정답oracle도0.009530에그쳤다. 같은수정이두자료에서큰효과로연결된다는근거는아니다.
양쪽분포를각자oracle최적화한차이역시사후분포family비교이지실제학습가능한개선의보장은아니다.

| 자료 | 잠긴child eta:2/3/4+ | CAL최적 eta | TEST원문oracle eta |
|---|---|---|---|
{etas}

OOF와최종CAL의공통beta설정은두분할모두64→16으로바뀌었다. 이는학습시예측조건과최종조건이
다르다는관측이다. 이차이만이실패원인이라는인과실험은하지않았다. 최초분할의계수선택여유와
재현분할의더작은최적여유를함께남긴다.

## 판단과 다음 설계에 주는 제약

- 확인: 고정된현재분포에서세사용량만바꾸는경로는재현TEST에서0.01을넘지못한다.
- 확인: 원래등록grid보다넓은연속0~1에서도같은제약이다. 단순grid미세화로우회할수없다.
- 미확인: 다른학습절차가만든관계분포,새입력관계,다른데이터의상한까지같다는주장은없다.
- 다음가설은사용량수치조정보다학습되는관계분포의내용/공유구조를바꾸는지명시해야한다.
  현재한글길이구간을조금씩늘리는무한탐색으로대체하지않는다.

해당조건의수치최적화진단이며GLIM전체불가능성판정이나새영구봉인이아니다.
이번계산으로문턱을낮추거나②완료처리하지않는다.

## 독립 검증·비용

주계산은기존실행기의확률성분과미분이분법80회,감사는별도Counter/양수혼합식과
golden-section72회로계산했다. 독립확률성분135,016개와최적화36개를대조했다.
최대성분오차{a['max_component_error']:.3g},점수bits오차{a['max_score_bits_error']:.3g},
최솟값bits차이{a['max_minimum_bits_error']:.3g}. 미분의경계조건/내부0점/이차미분비음수를확인했다.
정규화는원래독립감사와동일한고정분포의볼록혼합을사용한다.

CPU child외부경과{seconds:.3f}초,peak commit최대{max(x['peak_pagefile_bytes'] for x in w):,}B로
각60초/192MiB·합120초한도안이다. 원본16파일보호해시불변. GPU/외부모델/자동후속없음.
보고서·완료메타데이터시간은별도다.

## 순차 단계도

| 단계 | 목표 | 달성률 | 상태 | 이번 변화 |
|---|---|---:|---|---|
| ① | 비트 표현·합법 입출력 | 100% · 4/4 | 완료 | 유지 |
| ② 📍 | 관계 학습·문맥별 선택 | 83% · 5/6 | 진행 중 | 같은분포의사용량조정여유확인,충족항목증가없음 |
| ③ | 통합 관계 알고리즘 | 0% | 대기 | 없음 |
| ④ | GLIM 구조·연산 이점 | 0% | 대기 | 없음 |
| ⑤ | 일반 예측기·확장성 | 0% | 대기 | 없음 |
| ⑥ | Transformer 초과 | 0% | 대기 | 없음 |

근거: [계약](D:/글림파일들/_glim_gate_capacity_audit_20260912/CONTRACT.md), [원시 결과](D:/글림파일들/_glim_gate_capacity_audit_20260912/RESULT.json), [독립 최적화 감사](D:/글림파일들/_glim_gate_capacity_audit_20260912/INDEPENDENT_AUDIT.json).
'''
path=ROOT/'GLIM_사용량조정_개선상한_분해감사_2026-09-12.md'
with path.open('x',encoding='utf8') as f:f.write(report)
artifacts={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in HERE.iterdir() if p.is_file()};size=sum(x['bytes'] for x in artifacts.values());assert size<16*1024**2
completion=dict(status='COMPLETE_POSTHOC_GATE_CAPACITY',scientific='LIMIT_IN_FIXED_FAMILY',adopted_new_model=False,stage2_percent=83,
                experiment_child_seconds=seconds,report=str(path),report_sha256=sha(path),artifacts=artifacts,artifact_bytes_before_completion=size)
with (HERE/'COMPLETION.json').open('x',encoding='utf8') as f:json.dump(completion,f,ensure_ascii=False,indent=2)
print(json.dumps(dict(report=str(path),seconds=seconds,bytes=size),ensure_ascii=False))
