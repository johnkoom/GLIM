"""Metadata and report only. No fitting or predictive evaluation."""
import json,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
def load(n):return json.loads((HERE/n).read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(n,obj):
    with (HERE/n).open('x',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,separators=(',',':'))
res=load('RESULT.json');lock=load('MODEL_LOCK.json');audit=load('INDEPENDENT_AUDIT.json');manifest=load('MANIFEST.json')
assert audit['status']=='PASS'
last=res['scales'][-1];s=lock['scales']['65536'];common=load('COMMON_COUNTS.json')['65536']
write('DEPLOY_STRONG.json',dict(counts=common,config=s['cal_config']['config']))
write('DEPLOY_EXPERT.json',{k:s['expert'][k] for k in ('mode','indices','bits','counts','totals')})
strongbytes=(HERE/'DEPLOY_STRONG.json').stat().st_size;expertbytes=(HERE/'DEPLOY_EXPERT.json').stat().st_size;codebytes=(HERE/'TRUE58_CODEBOOK.bin').stat().st_size
cost={}
for name,g in s['gates'].items():
    value=dict(mode=name,eta=g['eta'],alpha=g['alpha'])
    if name=='HASH':value.update(thresholds=s['hash_thresholds'],seed=97402,multiplier=1099511628211)
    write('DEPLOY_GATE_'+name+'.json',value);gb=(HERE/('DEPLOY_GATE_'+name+'.json')).stat().st_size
    cost[name]=dict(gate_bytes=gb,total_model_bytes=strongbytes+expertbytes+codebytes+gb)
write('STATE_COSTS.json',dict(strong_bytes=strongbytes,expert_bytes=expertbytes,codebook_bytes=codebytes,models=cost,
     note='Actual compact JSON and uint64 codebook; runtime, source code, temporary training data and interpreter are separate. No inference benchmark.'))
watches=[load(f'WATCH_{i:02d}_{name}.json') for i,name in ((1,'prepare'),(2,'run'),(3,'audit'))]
seconds=sum(x['seconds'] for x in watches)
assert seconds<=360 and all(x['exit_code']==0 and not x['stopped_for'] for x in watches)
for p,h in load('START.json')['protected'].items():assert sha(Path(p))==h
table='\n'.join(f"| {x['actual_train_chars']:,} | {x['scores']['STRONG']['bpc']:.6f} | {x['scores']['GLOBAL']['bpc']:.6f} | {x['scores']['RUN']['bpc']:.6f} | {x['comparisons']['GLOBAL']['gain_bpc']:+.6f} |" for x in res['scales'])
comparisons='\n'.join(f"| {name} | {last['scores'][name]['bpc']:.6f} | {last['comparisons'][name]['gain_bpc']:+.6f} | [{last['comparisons'][name]['ci95'][0]:+.6f}, {last['comparisons'][name]['ci95'][1]:+.6f}] | {'PASS' if last['comparisons'][name]['pass_gate'] else '효과 크기 미달'} |" for name in ('STRONG','GLOBAL','FREQ','HASH'))
learning='\n'.join(f"| {st['actual_train_chars']:,} | {st['gates']['GLOBAL']['eta'][0]} | {' / '.join(map(str,st['gates']['RUN']['eta']))} | {st['oof_config']['config']['beta']} / {st['cal_config']['config']['beta']} |" for st in lock['scales'].values())
data='\n'.join(f"| {name} | {len(v['documents'])} | {v['paragraphs']} | {v['raw_scalars']:,} |" for name,v in manifest['splits'].items())
report=f'''# 진행 상태 선택: 새 문서에서 작은 추가 개선을 확인

2026-09-10. CPU 진단·독립 감사 완료. **같은 비트 보조 분포라도 과거 한글열의 진행 상태에 따라 사용량을 배우면, 전역 사용량보다 새 문서의 오류가 작아졌다. 최대 추가 개선은 0.008856BPC로 사전 0.01 효과 문턱에는 미달했다.**

## 이번에 바꾼 것

이전 오류 감사에서 제안한 진행 상태 선택만 바꿨다. canonical58 bit10/bit15의 네 갈래는 이전 발견대로 고정하고, 새 자료로 완성 문자 빈도를 다시 학습했다. 조건 비트 탐색은 하지 않았다. 강한 확률 보정 STRONG과 이 보조 분포는 모든 비교에서 같다.

GLOBAL은 한 가지 사용량, RUN은 연속 과거 한글 2/3/4+에 각각 사용량을 배운다. FREQ는 학습 문맥 관측 0/1~3/4+회에 세 가지 사용량, HASH는 과거 글자만 누적하는 hash의 세 갈래에 사용량을 배운다. RUN/FREQ/HASH는 같은 수의 선택 계수를 가진다. HASH는 RUN의 TRAIN 비율에 기대 비율을 맞춘 대조이며 정확 빈도 일치 shuffle은 아니다.

연속 한글 수는 형태소·품사나 실제 단어 길이가 아니다. 공백·숫자·기호 등에서 리셋되는 과거 상태다. 현재 정답이나 미래 글자를 읽지 않는다. 직전 두 글자가 모두 한글인 기존 적용 범위는 유지했다. 새 학습에서 '2 뒤 켜기/3 뒤 끄기'를 규칙으로 하드코딩하지 않았다.

## 새 자료와 선택 순서

| 분할 | 문서 | 문단 | 원문 글자 |
|---|---:|---:|---:|
{data}

국립국어원 뉴스 archive의 같은 member에서 새 salt로 골랐다. 지정한 이전 selector/soft-rules/natural-pair/residual-condition 문서ID 및 정확 비공백 문단, 새 분할 사이의 동일 자료 중복은 0이다. 전체 과거 실험과 유사문장까지 모두 제거한 것은 아니다. 원문 정규화 없이 태그·비한글을 포함했다. 원문 BPC 분모는 16,923자이고 EOS145개 비용은 별도로 기록했다.

TRAIN 문서 짝/홀 두 fold에서 다른 쪽으로 만든 빈도만으로 예측했다. 이 OOF 손실로 공통 STRONG 설정을 먼저 고르고, 그 위에서 eta를 선택했다. 전체TRAIN refit 후 CAL에서 공통 STRONG 설정과 모든 방식에 동일한 축소 계수 alpha를 골랐다. alpha는 이번에 모두1이었다. 네 규모 모델 전체를 잠근 뒤 TEST를 열었다.

HASH의 분할 비율은 TRAIN의 입력 길이 분포만 사용한다. OOF 정답 정보를 사용한 목표 선택은 없지만, fold 전체 입력에서 만든 공통 비율이라는 범위를 남긴다. FREQ의 OOF 관측 횟수는 각 fit fold 기준이다.

## 실제 BPC

| 학습 글자 | STRONG | GLOBAL | RUN | GLOBAL 대비 추가 개선 |
|---|---:|---:|---:|---:|
{table}

네 규모 모두 GLOBAL 대비 점수와 탐색적 문서 구간이 양수였다. 개선량은 0.003617→0.007960→0.009857→0.008856BPC로, 마지막까지 단조롭게 커지지는 않았다. 네 규모는 같은 TEST15문서를 쓴다. 네 번의 독립 재현이나 같은 계산비용의 스케일 법칙으로 해석하지 않는다. 최대 규모에서 공통 CAL beta도 64에서16으로 바뀌었다.

최대 RUN의 전체 원문 BPC는 **5.295453**이다. 다음 개선량은 비교 대상에서 RUN을 뺀 값이다. 문서 bootstrap2,000회, seed97403, 다중비교 보정 없음.

| 비교 대상 | BPC | RUN 개선 BPC | 95%문서 구간 | 사전 0.01 및 하한>0 |
|---|---:|---:|---|---|
{comparisons}

주 비교 GLOBAL은 작은 양성이지만 사전 효과 크기 미달이다. STRONG과 FREQ 대비 PASS는 해당 비교에서 보존한다. HASH 대비도 양수지만 효과 크기는 미달했다. 이를 전체 계열 실패나 모든 비교의 성공으로 뭉뚱그리지 않는다.

## 학습기가 실제로 고른 사용량

| 학습 글자 | GLOBAL eta | RUN eta: 2 / 3 / 4+ | OOF beta / CAL beta |
|---|---:|---|---|
{learning}

최대 규모에서 두 글자 뒤 25%, 세 글자 뒤0%, 네 글자 이상 뒤6.25%를 골랐다. 이는 보조 **backoff 분포 내부의 혼합량**이다. 전체 예측의 25%를 무조건 바꾼다는 뜻이 아니다. 관측한 두 글자 후속 카운트가 함께 남아 실제 전체 확률의 변화량은 문맥 빈도에 따라 더 작아진다.

이전 시험에서 관측한 위치별 방향과 새 TRAIN이 고른 사용량이 부합했고, 새 TEST에서 전역 사용량보다 개선됐다. 이번 분포·학습 절차에서 진행 상태를 쓰는 효과는 확인됐다. 그러나 형태소 관계 학습이나 58비트만의 우위로 확대할 근거는 아니다. 이번에는 JAMO/ID/SHUFFLE 표현을 독립 학습한 대조가 없다.

최대 RUN의 GLOBAL 대비 절약량은 두 글자 뒤 +110.160184bits, 세 글자 뒤 +49.062952bits, 네 글자 이상 뒤 −9.360027bits였다. 0/1 뒤는 변경0이다. 상태별 선택도 모든 위치를 동시에 개선한 것은 아니다.

## 검증·비용

학습 코드와 별개의 reference Counter·scalar 입력 상태·양수 혼합식으로 전체 선택과 평가를 감사했다. 56개 eta/alpha 선택, OOF/CAL 공통 설정, 카운트 refit, 고정 분기 shard 합산, 새 분할·fold 중복, 문서 합계·bootstrap를 확인했다. TEST 확률341,360개 최대차이2.22e−16, 총bits 최대차이2.55e−11, 전체 Unicode 정규화 최대오차9.99e−16이었다. 정규화는 관측 출력 전체와 미관측 한글/기타 두 동일확률 집단의 정확 합으로 계산했다.

CPU child 외부 경과는 준비 {watches[0]['seconds']:.3f}초, 주실행 {watches[1]['seconds']:.3f}초, 독립 감사 {watches[2]['seconds']:.3f}초, 합 **{seconds:.3f}초**다. 준비 peak commit {watches[0]['peak_pagefile_bytes']:,}B는512MiB, 주실행 {watches[1]['peak_pagefile_bytes']:,}B와 감사 {watches[2]['peak_pagefile_bytes']:,}B는192MiB 한도 내다. 보고서·배포상태 직렬화의 메타데이터 작업은 별도다.

실제 압축 없는 compact JSON 배포 STRONG은 {strongbytes:,}B, 공통 추가 전문가 {expertbytes:,}B, 실제uint64 코드북 {codebytes:,}B다. GLOBAL gate {cost['GLOBAL']['gate_bytes']}B, RUN gate {cost['RUN']['gate_bytes']}B이며, 공통 장부·전문가·코드북·gate를 합친 RUN은 {cost['RUN']['total_model_bytes']:,}B다. 계수만으로 총메모리를 주장하지 않는다. 코드/해석기·입력·학습 임시공간은 별도이고 실행 메모리는 watchdog에 남겼다. 생성 처리량·전력·같은 품질의 비용 우위는 측정하지 않았다.

기존 목표·encoder·이전 결과 보호 해시 불변. GPU·외부 모델·봉인 계열 재실행 없음.

## 남길 판단

| 분야 | 상태 |
|---|---|
| 진행 상태 갱신·OOF 사용량 학습 | 구현·독립 검증 완료 |
| 새 문서의 추가 예측 효과 | 작지만 양수 |
| 사전 주 효과 문턱 | 0.008856으로0.01 미달 |
| 임의 분할·문맥 빈도와 구분 | 이번 표본에서 두 대조보다 개선 |
| 새 관계분포 발견·58비트 고유 효과 | 이번 실험 범위에 포함하지 않음 |

이 부품은 보존할 근거가 생겼다. 다음 설계의 근거는 '비트 수를 늘리기'보다 **문맥 상태에 따라 공유할 관계를 선택하기**다. 이번에는 같은 네 분포를 얼마나 쓸지만 배웠으므로, 상태마다 실제로 다른 관계를 학습하는 것이 더 나은지는 별도 질문이다. 기존 분포와 선택만으로 얻은 개선을 새 관계 학습의 성과로 바꾸어 기록하지 않는다.

근거: [사전 계약](D:/글림파일들/_glim_progress_gate_20260910/CONTRACT.md), [분할](D:/글림파일들/_glim_progress_gate_20260910/MANIFEST.json), [모델 잠금](D:/글림파일들/_glim_progress_gate_20260910/MODEL_LOCK.json), [실측 결과](D:/글림파일들/_glim_progress_gate_20260910/RESULT.json), [독립 감사](D:/글림파일들/_glim_progress_gate_20260910/INDEPENDENT_AUDIT.json), [상태 비용](D:/글림파일들/_glim_progress_gate_20260910/STATE_COSTS.json).
'''
reportpath=ROOT/'GLIM_진행상태_사용량학습_자연CPU결과_2026-09-10.md'
with reportpath.open('x',encoding='utf8') as f:f.write(report)
artifacts={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in HERE.iterdir() if p.is_file()}
size=sum(x['bytes'] for x in artifacts.values());assert size<32*1024**2
write('COMPLETION.json',dict(status='COMPLETE_PROGRESS_GATE_CPU',scientific='LIMITED_SIGNAL',primary_gate=last['comparisons']['GLOBAL']['pass_gate'],
     gain_over_global_bpc=last['comparisons']['GLOBAL']['gain_bpc'],gain_over_strong_bpc=last['comparisons']['STRONG']['gain_bpc'],
     experiment_child_seconds=seconds,metadata_time_separate=True,source_unchanged=True,report=str(reportpath),report_sha256=sha(reportpath),
     artifacts=artifacts,artifact_bytes_before_completion=size))
print(json.dumps(dict(report=str(reportpath),costs=cost,seconds=seconds,bytes=size),ensure_ascii=False))
