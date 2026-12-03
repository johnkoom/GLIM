import hashlib,json,math
from collections import defaultdict
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
load=lambda n:json.loads((HERE/n).read_text(encoding='utf8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
r=load('RESULT.json');a=load('INDEPENDENT_AUDIT.json');m=load('MANIFEST.json');lock=load('MODEL_LOCK.json')
assert a['status']=='PASS_INDEPENDENT_STATES_FEATURES_CREDIT_SELECTION_PROBABILITIES'
for p,h in m['protected'].items():assert sha(Path(p))==h
for p,h in m['prior_input_hashes'].items():assert sha(Path(p))==h
for p,h in load('EXECUTION_START.json')['code_hashes'].items():assert sha(HERE/p)==h
assert sha(HERE/'CONTRACT.md')==m['contract_sha256']
assert sha(HERE/'FIT.jsonl')==m['fit_sha256'] and sha(HERE/'TEST.jsonl')==m['test_sha256']
ws=[load(f'WATCH_0{i}_{n}.json') for i,n in [(1,'prepare'),(2,'run'),(3,'audit')]]
assert all(w['exit_code']==0 and not w['stopped_for'] for w in ws)
seconds=sum(w['seconds'] for w in ws);peak=max(w['peak_working_set_bytes'] for w in ws[1:]);commit=max(w['peak_pagefile_bytes'] for w in ws[1:])
assert seconds<240 and max(peak,commit)<256*1024**2 and ws[0]['peak_pagefile_bytes']<512*1024**2
ds=load('DOCUMENT_SCORES.json')
docgains={name:{d:v['BASE']['raw']-v[name]['raw'] for d,v in ds.items()} for name in r['raw_bpc']}
docsigns={n:{'positive':sum(v>1e-9 for v in xs.values()),'negative':sum(v< -1e-9 for v in xs.values()),'zero':sum(abs(v)<=1e-9 for v in xs.values())} for n,xs in docgains.items()}
groups=defaultdict(lambda:{'raw_events':0,'saved_bits_vs_base':0.0})
mapstats=[]
for mapping in lock['wrong_query_maps']:
    changed=sum(int(k)!=v for k,v in mapping.items())
    mapstats.append({'characters':len(mapping),'changed_characters':changed,'changed_fraction':changed/len(mapping)})
qevents=moved=0
for e in load('TEST_PROBABILITIES.json'):
    if e['y']==0x110000:continue
    if e['features']:
        qevents+=1;moved+=lock['wrong_query_maps'][-1].get(str(e['h'][1]),e['h'][1])!=e['h'][1]
    j=e['choices']['QUERY_MATCH']
    if j:
        v=e['features'][j-1];k=f'role_{j-1}_matchbin_{v[4]}'
        groups[k]['raw_events']+=1
        groups[k]['saved_bits_vs_base']+=math.log2(e['probabilities']['QUERY_MATCH']/e['probabilities']['BASE'])
unseen=r['seen_unseen']['unseen'];seen=r['seen_unseen']['seen']
ue=unseen['QUERY_MATCH']-unseen['BASE'];se=seen['QUERY_MATCH']-seen['BASE'];total=ue+se
assert abs(sum(v['saved_bits_vs_base'] for v in groups.values())+total)<1e-7
diag={'seen_added_bits':se,'unseen_added_bits':ue,'total_added_bits':total,'unseen_fraction_of_net_added_bits':ue/total,
      'selected_query_bins_roles':dict(groups),'document_gains_vs_base':docgains,'document_signs':docsigns,
      'wrong_query_maps':mapstats,'test_hh_raw_events':qevents,'test_hh_raw_query_changed':moved}
(HERE/'DIAGNOSIS.json').write_text(json.dumps(diag,ensure_ascii=False,indent=2),encoding='utf8')
rows='\n'.join(f"| {n} | {v:.9f} | {r['raw_bpc']['BASE']-v:+.9f} |" for n,v in r['raw_bpc'].items())
grouprows='\n'.join(f"| {n} | {v['raw_events']} | {v['saved_bits_vs_base']:+.6f} |" for n,v in sorted(groups.items()))
table='''| 단계 | 목표 | 달성률 | 상태 |
|---|---|---:|---|
| ① | 비트 표현·합법 입출력 | 100% · 4/4 | 현재 범위 완료 |
| ② 📍 | 관계 학습·문맥별 선택 | 83% · 5/6 | 진행 중 |
| ③ | 통합 관계 알고리즘 | 0% | 대기 |
| ④ | GLIM 구조·연산 이점 | 0% | 대기 |
| ⑤ | 일반 예측기·확장성 | 0% | 대기 |
| ⑥ | Transformer 초과 | 0% | 대기 |'''
report=ROOT/'GLIM_현재문맥_후속적합성_공유선택_학습진단_2026-09-15.md'
report.write_text(f'''# 현재 문맥과 공유 후보의 후속 적합성 학습 진단

2026-09-15 · **{r['status']}** · 독립 검산 PASS · 실행 완료.

## 결과

현재 문맥의 후속 경험을 공유 선택에 연결한 QUERY_MATCH는 새 문서에서 BASE보다
{-r['gains_query_match']['BASE']:.9f} BPC 나빴다. 기존 AGREEMENT보다는
{r['gains_query_match']['AGREEMENT']:.9f} BPC 좋아졌지만, 엉뚱한 문맥을 연결한 WRONG_QUERY보다
{-r['gains_query_match']['WRONG_QUERY']:.9f} BPC 나빴다. 현재 후보를 채택하지 않는다.
정확 문맥의 과거 성적으로 선택하는 EXACT의 {r['raw_bpc']['BASE']-r['raw_bpc']['EXACT']:.9f} BPC
개선은 별도로 보존한다. 지난 새 TEST의 +0.002123198과 같은 방향이지만 주요 문턱과는 구별한다.

| 선택 방식 | 원문 BPC | BASE 대비 개선 |
|---|---:|---:|
{rows}

낮을수록 좋은 BPC다. EOS는 모든 방식 {r['eos_bits']['BASE']:.9f} bits로 동일.
사전 QUERY_MATCH 기준: BASE 대비+0.01, AGREEMENT 대비+0.005, WRONG_QUERY 대비+0.005를
모두 요구했으나 세 조건 모두 미달. TEST를 본 뒤 문턱·seed·선택식을 바꾸지 않았다.

## 무엇을 바꾸었나

기존 BASE+6 GLIM 역할 생략 공유 분포와 OOF 문서 분할은 동일하다. 독립 검산으로9개
확률 상태 파일이 이전 실험과 byte 동일함을 확인했다. 선택기에 추가된 정보만 다르다.
현재 두 글자 문맥 h=(a,b)에 대해, b 뒤의 과거 완성글자 출력분포에서 h 자체의 관측을 빼서
질의 기준분포를 만들었다. donor에서도 h 관측을 뺐다. 서로 다른 학습 문서 집단 A/B에서
질의A와 donorB, 질의B와 donorA의 겹침을 구하고 두 값 중 작은 값을 구간화했다.
최소4사건, 겹침구간0/1/2/3 및 학습 문턱은 사전에 고정했다.

WRONG_QUERY는 학습집단 내 관측량 log2 구간별로 b를 다른 완성글자로 순환 치환한다.
OOF0/OOF1/FINAL 변경 글자 수는 각각
{', '.join(str(x['changed_characters'])+'/'+str(x['characters']) for x in mapstats)}.
TEST HH 원문 {qevents}사건 중 {moved}사건에서 실제로 다른 글자를 연결했다.
이 대조는 대략적인 빈도 구간을 맞춘 것으로 정확 표본수·특징분포·정보량까지 같지는 않다.
따라서 대조를 이겼더라도 그것만으로 GLIM 고유 이득을 주장할 수 없었을 것이다.
앞글자 역할 생략 donor는 동일 b를 공유해 질의 기준분포의 일부일 수 있다.
A/B 문서 분리로 같은 사건의 직접 비교는 막았지만 이 구조적 겹침은 남는다.

OOF의 실제 절약 bits로 공유 score를 배웠고, 주후보 관측cell {r['all_cells']['QUERY_MATCH']}개 중
{r['positive_cells']['QUERY_MATCH']}개가 양수였다. WRONG_QUERY는 {r['all_cells']['WRONG_QUERY']}개 중
{r['positive_cells']['WRONG_QUERY']}개, AGREEMENT는204개 중9개. 세 방식 모두 최대384개cell 용량.
SUPPORT는95개 중5개, GLOBAL은BASE, EXACT는167문맥을 골랐다. beta는 BASE OOF가 고른64다.

## 손실 위치와 해석

| 문맥 | 원문 사건 수 | QUERY_MATCH 추가 손실 bits |
|---|---:|---:|
| FIT에서 본 문맥 | {seen['events']} | {se:.6f} |
| FIT에서 못 본 문맥 | {unseen['events']} | {ue:.6f} |

총 추가손실 {total:.6f} bits 중 {ue/total*100:.2f}%가 FIT 미관측 문맥에서 나왔다.
이는 사건수 보정이나 인과적 원인 추정이 아닌 순손실 기여 분해다.
QUERY_MATCH 문서별 개선 {docsigns['QUERY_MATCH']['positive']}개/악화 {docsigns['QUERY_MATCH']['negative']}개/
동률 {docsigns['QUERY_MATCH']['zero']}개. EXACT는 미관측 문맥에서 BASE를 유지한다.

주후보의 선택 역할·적합성 구간별 사후 분해(후속 후보나 문턱을 고르는 데 사용하지 않음):

| 역할/구간 | 적용 원문 사건 | BASE 대비 절약 bits |
|---|---:|---:|
{grouprows}

**맞는 해석:** 이 조건에서는 현재 마지막 글자의 후속 적합성까지 넣어도 공유 선택의
새 문맥 손해를 제거하지 못했다. 정확 문맥의 성적에 근거한 선택은 두 새 문서 묶음에서 작은
양성을 보였다. 기존 역할 생략 집단을 유지한 채 신뢰도 구간을 추가하는 방향의 우선순위를 낮춘다.

**틀린 해석:** 이 결과로 모든 문맥 관계 학습이나 글림 비트의 가능성이 부정되었다고 할 수 없다.
확인한 것은 고정6개 역할 생략 후보와 이 겹침/선택 절차의 성능이다.

**남은 질문:** 비슷한 자모라는 이유로 먼저 묶는 대신, 여러 문맥에서 반복되는 동일 후속 예측
관계를 학습자료만으로 먼저 찾아낼 수 있는가? 그 다음 비트 구조가 그 관계를 짧게 표현하거나
다른 문맥에 적용하는 데 기여하는지 확인할 필요가 있다. 다음 진단은 이 질문에 대한
관측 가능성과 대조를 먼저 구체화하고, 기존 선택 문턱의 미세 조정은 반복하지 않는다.

## 입력·검산·비용

FIT은 기존51문서66,248자. 새 TEST는 {r['test_documents']}문서/{r['raw_characters']:,}자/
{m['test_paragraphs']}문단. 이전 연속 연구 {m['excluded_documents']}문서/
{m['excluded_paragraphs']}개 정확문단을 제외했고 문서/정확문단 중복0이다.
해당 목록 밖 모든 과거 GLIM 자료의 미노출까지 보장하는 것은 아니다.
source member SHA256: {m['member_sha256']}.
TEST SHA256: {m['test_sha256']}.
정답에 대한 학습기 접근은 MODEL_LOCK 이후. prepare는 원문 선택·해시를 위해 원천을 읽었다.

독립 Counter/Unicode주소/Fraction 계산으로9개 상태, OOF {a['oof_events']:,}사건,
credit 문서cell {a['credit_doc_cells']:,}개, TEST 특징 {a['test_features']:,}개와
확률 {a['test_probabilities']:,}개 및 선택·문서 점수를 검산했다.
최대 확률오차 {a['max_probability_error']:.3g}, credit오차 {a['max_credit_bits_error']:.3g},
OOF 총오차 {a['max_oof_total_bits_error']:.3g}. 기존 입력/encoder/목표/코드 불변.
잘못된 질의 mapping도 독립 재구성했으며, 주실행의 특징·학습 함수를 감사에 재사용하지 않았다.

준비·학습·감사 경과 합 {seconds:.6f}초, 준비 peak commit {ws[0]['peak_pagefile_bytes']:,} B,
학습·감사 peak working set {peak:,} B / commit {commit:,} B.
준비512MiB, 나머지256MiB, 누적240초 한도 내 완료. GPU/외부 모델/튜닝 재실행 없음.
통계/선택표 비용을 보존한 부품 진단이며 속도·압축·표현 고유성·일반LM 비교는 측정하지 않았다.

근거: [계약](D:/글림파일들/_glim_query_compatibility_20260915/CONTRACT.md),
[결과](D:/글림파일들/_glim_query_compatibility_20260915/RESULT.json),
[독립 감사](D:/글림파일들/_glim_query_compatibility_20260915/INDEPENDENT_AUDIT.json),
[분해](D:/글림파일들/_glim_query_compatibility_20260915/DIAGNOSIS.json).

## 순차 단계

{table}

준비·반례·작은 비교 양성을 주요 채택 문턱 충족으로 세지 않는다. 전체 달성률 평균 없음.
''',encoding='utf8')
done={'status':'COMPLETE_QUERY_COMPATIBILITY_LEARNING','scientific_status':r['status'],'report':str(report),
      'report_sha256':sha(report),'elapsed_child_seconds':seconds,'stage2_percent':83,
      'artifacts':{p.name:sha(p) for p in HERE.iterdir() if p.is_file() and p.name!='COMPLETION.json'}}
(HERE/'COMPLETION.json').write_text(json.dumps(done,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps({'seconds':seconds,'seen_added':se,'unseen_added':ue,'unseen_percent':ue/total*100,'document_signs':docsigns,
                 'groups':dict(groups),'maps':mapstats,'changed_events':moved,'hh_events':qevents},ensure_ascii=False))
