"""Record completed evidence without another model evaluation."""
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent


def read(name):
    return json.loads((HERE/name).read_text(encoding='utf8'))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    r,l,a,c,s=[read(n) for n in ('RESULT.json','MODEL_LOCK.json','INDEPENDENT_AUDIT.json','COST_AUDIT.json','START.json')]
    assert r['positive_gate'] and r['null_gate'] and a['status']=='PASS' and c['status']=='PASS'
    for path,digest in s['protected'].items(): assert sha(Path(path))==digest
    assert sha(HERE/'run.py')==s['run_sha256']==r['source_sha256']
    assert sha(HERE/'CONTRACT.md')==s['contract_sha256']
    assert sha(HERE/'MODEL_LOCK.json')==r['model_lock_sha256']
    traces=[read(f'WATCH_{i:02d}_{name}.json') for i,name in ((1,'run'),(2,'run'),(3,'audit'),(4,'cost_audit'))]
    seconds=sum(t['seconds'] for t in traces)
    assert seconds<180
    assert traces[0]['stopped_for']=='MEMORY_LIMIT'
    assert all(t['exit_code']==0 and t['stopped_for'] is None for t in traces[1:])
    assert all(max(t['peak_working_set_bytes'],t['peak_pagefile_bytes'])<=192*1024**2 for t in traces[1:])
    table=[]
    for n in (64,256,1024,4096):
        rows=[x for x in r['rows'] if x['n']==n and x['dataset'].startswith('SIGNAL')]
        base=sum(x['raw_target_bits']['base'] for x in rows)/3
        pair=sum(x['selected_target_bits']['pair'] for x in rows)/3
        table.append(f'| {n:,} | {base:.6f} | {pair:.6f} | {base-pair:.6f} |')
    costs=[]
    for n in ('64','4096'):
        b=c['benchmarks'][n]
        vals=[b[key]['median']['total']*1000 for key in ('bitset','numpy_int64','numpy_float32','numpy_float64')]
        costs.append('| '+n+' | '+' | '.join(f'{v:.3f}' for v in vals)+' |')
    resources=[]
    for name,t in zip(('첫 준비 실패','본 실행','독립 감사','사후 비용 대조'),traces):
        resources.append(f"| {name} | {t['seconds']:.3f} | {t['peak_working_set_bytes']/1024**2:.3f} | {t['peak_pagefile_bytes']/1024**2:.3f} |")
    report=f'''# 결합 조건 학습: 합성 관계 발견 PASS, 강한 비용 비교군 대비 우위 없음

2026-09-09. CPU 학습·동결 시험·독립 감사 완료. **하나씩 보면 무관한 두 비트 조건의 결합을 실제로 선택했고, 무관한 자료에서는 사용을 억제했다.** 학습 부품의 제한적 양성이다. 측정한 강한 행렬 집계 대비 packed 비용 우위는 확인되지 않았다.

## 무엇을 배웠나

11,172개 합법 음절의 canonical58 열에서 상수와 동일 열을 제거하면45개가 남았다. 두 과거 글자의45×45=2,025개 조건 쌍을 조사한다. 각 쌍은00/01/10/11의4분기별로 완성된 다음 문자 가/나의 빈도를 센다. 출력 비트를 독립으로 곱하지 않는다.

학습 자료의 손실이 가장 낮은 조건 쌍을 고르고, 별도 CAL에서 기본 빈도 모델과 비교해 사용할지 결정했다. 조건을 하나씩 평가하는 SINGLE은90개 후보를 본다. PAIR는 단일 후보의 이득을 먼저 요구하지 않고 결합 후보를 직접 평가한다. 서로 다른 후보 수와4분기/2분기 표현력을 갖는 의도적인 원인 대조이며 같은 용량 비교가 아니다.

생성기는 두 과거 글자의 비트29의 XOR에10% 독립 잡음을 넣었다. 학습기에는 비트29나 XOR 정답 규칙을 주지 않았다. 학습 함수는 모든45개 열을 받았고, 정답 관계를2,025개 후보 사이에서 선택했다. 생성 조건은 의도적으로 이 후보 언어로 표현 가능하게 만들었다. 자유 자연문장의 규칙 발견 성공으로 해석하지 않는다.

조건 결합을 예측 우도로 학습한다는 아이디어는 기존 feature induction 연구에도 있다. 이번 코드는 범주형4분기 조건 탐색기이며 새 학습 이론으로 명명하지 않는다. [Della Pietra 등의 원논문](https://arxiv.org/abs/cmp-lg/9506014) · [McCallum의 조건부 결합 학습](https://arxiv.org/abs/1212.2504)

## 입력과 학습 곡선

SIGNAL과NULL 각각3개 seed, 각 train4,096/CAL1,024/TEST2,048개 사례다. 총43,008개 사례이며 각 사례의 과거2글자와 목표1글자는129,024자에 해당한다. 채점은 목표 문자만 하므로 아래는 **목표당 bits**이며 전체 원문 BPC가 아니다. 한 조건·seed의 train/CAL/TEST 간 같은 과거 글자쌍 중복은0이다. 다른 조건·seed끼리의 중복까지0이라고 주장하지 않는다.

64/256/1,024/4,096개의 중첩 학습 prefix에서 각각 재학습했다. 모든 조건 선택을 잠근 뒤 TEST를 생성했다. 각 seed 내 네 규모는 같은 TEST를 사용한다. 규모별 독립 시험4개로 세지 않는다.

| SIGNAL 학습 사례 수 | BASE 및 선택된 SINGLE 평균 | 선택된 PAIR 평균 | 개선량 |
|---|---:|---:|---:|
{chr(10).join(table)}

SIGNAL의12개 조건·규모에서 모두 두 위치의비트29를 골랐다. SINGLE은 CAL에서 모두BASE로 돌아갔다. 최대 규모에서 세seed별 개선은0.531261/0.520542/0.525768 bits로 사전0.05 기준을 모두 넘었다.

PAIR 평균은 자료량 증가에 따라 좋아지지만 후반 개선은 작아진다. 개별seed에는 작은 역행도 있다. 잡음이 있는 고정 생성법의 학습 곡선이며, 초기 열세 뒤 역전하는 사례나 Transformer 대비 기울기 검증이 아니다.

NULL의12개 조건·규모에서는 PAIR가 모두BASE를 선택했다. 원시 PAIR를 강제로 쓰면 작은N64에서1.159~1.272 bits까지 나빠졌다. 별도자료의 선택 절차가 이번 범위에서 이 거짓 결합을 거른 것이다. 미래 모든NULL에서 오선택률0이라는 보장은 아니다.

## 글림 표현과 범용 계산의 구분

같은 canonical 조건을 음절ID별 boolean 표로 제공한 SAME_FEATURE_LOOKUP에서도 전 학습 조건의 후보 카운트와 승자가 같았다. 이것은 구조를 제공받은 일반 번호도 같은 학습을 수행함을 확인하는 대조다. 구조를 지운SHUFFLE이 아니며 자모15·번호14의 별도 학습 품질 비교도 아니다. 이번 양성을58비트 배치만의 고유 이득으로 세지 않는다.

최근 공동 집계 실험은 주어진 조건의 합을 읽었다. 이번에는2,025개 후보를 오차로 비교해 조건을 고른다. 다만 후보 공간 전체를 열거하므로 탐색 후보 수 자체를 줄인 것은 아니다. 비트 집계는 많은 관측의 카운트를 한꺼번에 계산한다. 선택된 조건의4분기 학습은 이미 본 사건을 동일한 미래 상태로 병합하는 predictive quotient 주장이 아니다.

## 실제 비용: 준비를 포함한 강한 비교

최초 등록 비교의N4,096에서는 bitset7.245ms, NumPy int64 45.006ms, Python scalar704.282ms였다. 이 수치만으로 행렬 방식 전체를 이겼다고 하면 부정확하다. 원시결과를 본 뒤float32/float64 BLAS 대조를 추가했다. 입력·후보·모델·TEST는 고정했고 비용만 추가 감사했다.

이번 범위의0/1 합은4,096 이하여서 두 실수형으로 정확히 표현된다. 실제 전체 후보 카운트와 승자도 일치했다. dtype변환·입력 열 준비·빈도 집계·학습 손실 계산을 포함하여, 각3회 회전 순서 중앙값을 비교했다. 코드북 전체 생성0.041초와 입력 생성은 공통 일회성 비용으로 별도다.

| 학습 사례 수 | packed bitset ms | NumPy int64 ms | NumPy float32 ms | NumPy float64 ms |
|---|---:|---:|---:|---:|
{chr(10).join(costs)}

N4,096에서bitset8.296ms와float32 7.903ms는 가깝고bitset이 조금 느렸다. N64에서는bitset1.320ms, float64 0.563ms로 더 느렸다. 이3회 측정으로 미세한 보편 순위를 확정하지 않는다. **정수 행렬 대비 큰 속도 차이는 있었지만 강한 비교군 대비 packed 우위를 입증하지 못했다.** 이것은 후보 탐색 단계 시간이며 전체 LM 추론·생성 속도가 아니다.

학습N4,096의입력u/v/y 배열 합2,981,888B, 후보 카운트129,600B, packed 사건열 객체52,836B다. 실험용 전체 코드북89,376B, 동일 조건 제공용 int64 lookup배열4,021,920B다. 학습된 한SIGNAL 모델의예시직렬화524B와 Python객체4,750B는 학습 데이터·후보 검색용 임시공간·공통encoder소스12,440B·실행기를 포함하지 않는다. 구성요소별 수치이며 backend별 peak나 공정한 총배포 크기 우위를 뜻하지 않는다.

## 검증과 실행 복구

본 실행에서 scalar/NumPy와777,600개 후보 카운트 셀을 비교해 불일치0, 동일 조건 shard합성과lookup대조도 불일치0이었다. 독립 감사기는학습기를import하지 않고 별도bincount와확률식으로397,440개 histogram셀과442,368개 확률값,모든CAL선택·시험손실을 재계산했다. 총bits차이는0이다. 추가BLAS감사129,600개 카운트도일치했다. 결과저장·재로딩후채점,두출력합1·양수,기존보호파일해시불변을확인했다.

첫실행은 NumPy import중메모리한도를넘어 학습시작기록이생기기전에종료됐다. 해당기록을보존하고 연산스레드를1개로제한한뒤 같은메모리한도로완료했다. 모델·자료·문턱은바꾸지않았다. 따라서 모든시도가자원한도를통과했다고표현하면안된다.

| 과정 | 외부경과초 | peak WS MiB | peak commit MiB |
|---|---:|---:|---:|
{chr(10).join(resources)}

실패포함 실험child누적 **{seconds:.3f}초**, 재실행이후각과정192MiB이내다. 이보고서·완료기록을쓰는metadata과정은별도WATCH에남긴다. 입력·실험산출물은8MiB상한아래이며 전력은미측정이다.

## 분야별 상태와 다음 검증

| 분야 | 이번 결과 |
|---|---|
| 원문글자코드에서결합조건선택 | 지정한합성입력에서구현·학습PASS |
| 무관한결합의사용억제 | 지정한NULL12조건에서BASE선택 |
| 정확집계·확률·합성 | 독립감사PASS |
| 자료증가에따른목표손실 | 평균개선·후반포화관측 |
| 강한비교군대비탐색비용우위 | 미확인;검사한중앙값은float32쪽이빠름 |
| 자연원문및58비트추가효과 | 이번검증범위밖 |

이번에다음으로가져갈부품은 **단일조건의낮은이득만보고결합을버리지않고,완성문자분포의손실로조건쌍을선택하는절차**다. 다음질문은실제문장에서도강한문자문맥기준선의오류를이결합이줄이는가다. 그때는전체원문·미등록문자·EOS와새로운문서분할,구조제거/자모대조를포함해자연진단을별도계약으로정한다. 같은XOR의규모·잡음만바꾸어자연성과로내놓지않는다.

근거: [사전계약](D:/글림파일들/_glim_pair_condition_20260909/CONTRACT.md), [실측](D:/글림파일들/_glim_pair_condition_20260909/RESULT.json), [모델잠금](D:/글림파일들/_glim_pair_condition_20260909/MODEL_LOCK.json), [독립감사](D:/글림파일들/_glim_pair_condition_20260909/INDEPENDENT_AUDIT.json), [사후비용대조](D:/글림파일들/_glim_pair_condition_20260909/COST_AUDIT.json), [준비수정기록](D:/글림파일들/_glim_pair_condition_20260909/IMPLEMENTATION_NOTES.md).
'''
    report_path=ROOT/'GLIM_결합조건_학습_CPU결과_2026-09-09.md'
    with report_path.open('x',encoding='utf8') as f: f.write(report)
    permanent=ROOT/'GLIM_새알고리즘_발명전_성공실패_영구감사_2026-08-27.md'
    section='## 18. 2026-09-09 추가 — 개별 이득 없는 결합 조건의 합성 학습'
    assert section not in permanent.read_text(encoding='utf8')
    with permanent.open('a',encoding='utf8') as f:
        f.write(f'''\n\n{section}

계속 연구 요청에서 두 과거 한글의 canonical 비트 조건을 결합해 완성 출력 문자 가/나의4분기 빈도를 배우는 작은CPU부품을 구현했다. 합법음절 전체에서상수/동일열을제거한45열의2,025쌍을학습손실로고르고 CAL에서BASE와선택한다. 일반조건학습이며 feature induction과같은기존계보와구분된세계최초연산으로주장하지않는다. GLIM3-285P max-min전이/348P교사역할장부/RPNI/quotient/suffix계열은재실행하지않았다.

생성기가지정한비트29 XOR+10%잡음 SIGNAL과무관한NULL 각각3seed, train4096/CAL1024/TEST2048사례를사용했다. train64/256/1024/4096에서따로학습하고모든모델잠금뒤TEST생성. 같은조건·seed의train/CAL/TEST간정확과거글자쌍중복0. 전체원문BPC가아닌목표문자당bits다.

SIGNAL PAIR평균은0.510123→0.485205→0.474570→0.474052bits, 최대규모BASE/SINGLE0.999909였다.12개SIGNAL학습모두정답조건을선택했고,12개NULL선택은모두BASE였다. 고정된합성조건언어의양성이며자연학습/초기열세후역전/Transformer기울기증거가아니다. 동일canonical조건을음절IDlookup으로제공해도카운트·승자가같으므로58비트독점품질이득으로세지않는다.

첫속도비교의NumPy int64가약한대조일수있어,결과후동일입력에float32/float64 BLAS를추가했다. N4096의준비·집계·점수화합중앙시간bitset8.296ms/int6447.598ms/float327.903ms/float6410.131ms. 정확카운트는동일하다. 강한비교군대비packed속도우위는확인되지않았다.

독립감사397,440histogram셀/442,368확률값·전체선택·점수차이0. 첫NumPy import의commit381,030,400B초과로중단후스레드1설정으로동일192MiB한도에서복구했다. 실패포함실험child누적{seconds:.3f}초. 기존encoder·목표·앞선결과해시불변. 판정은학습부품LIMITED_SIGNAL,강한비교군대비비용우위없음이다. 다음질문은자연문장에결합조건을적용할때강한문자문맥기준선보다개선되는가다.

권위기록: [결과보고서](D:/글림파일들/GLIM_결합조건_학습_CPU결과_2026-09-09.md), `_glim_pair_condition_20260909/RESULT.json`, `INDEPENDENT_AUDIT.json`, `COST_AUDIT.json`, `COMPLETION.json`.
''')
    artifacts={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in HERE.iterdir()
               if p.is_file() and not p.name.startswith('WATCH_05_') and p.name!='COMPLETION.json'}
    total=sum(info['bytes'] for info in artifacts.values())
    assert total<8*1024**2
    completion=dict(status='COMPLETE_PAIR_CONDITION_DIAGNOSTIC',scientific='LIMITED_SIGNAL',
                    stronger_backend_speed_win=False,resource_initial_failure_recovered=True,
                    experiment_child_seconds_including_failed_attempt=seconds,
                    metadata_watch_separate=True,protected_hashes_unchanged=True,
                    report=str(report_path),report_sha256=sha(report_path),artifacts=artifacts,
                    artifact_bytes_before_completion_excluding_active_metadata_watch=total,
                    audit_sha256=sha(HERE/'INDEPENDENT_AUDIT.json'),
                    result_sha256=sha(HERE/'RESULT.json'))
    with (HERE/'COMPLETION.json').open('x',encoding='utf8') as f: json.dump(completion,f,indent=2)
    print(json.dumps({k:v for k,v in completion.items() if k!='artifacts'},ensure_ascii=False))


if __name__=='__main__': main()
