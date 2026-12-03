import hashlib,json,math,struct
from pathlib import Path
from collections import Counter
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
load=lambda n:json.loads((HERE/n).read_text(encoding='utf8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
r=load('RESULT.json');m=load('MANIFEST.json');a=load('INDEPENDENT_AUDIT.json');lock=load('MODEL_LOCK.json');start=load('START.json')
assert a['status']=='PASS_INDEPENDENT_ALL_CANDIDATE_PREQUENTIAL_REPLAY'
for group in [m['protected'],m['prior_input_hashes']]:
    for p,h in group.items():assert sha(Path(p))==h
for p,h in start['code'].items():assert sha(HERE/p)==h
assert sha(HERE/'CONTRACT.md')==start['contract']==m['contract_sha256']
assert sha(HERE/'MANIFEST.json')==start['manifest'] and sha(HERE/'TEST.jsonl')==m['test_sha256']
ws=[load(f'WATCH_0{i}_{n}.json') for i,n in [(1,'prepare'),(2,'run'),(3,'audit')]]
assert all(w['exit_code']==0 and not w['stopped_for'] for w in ws)
seconds=sum(w['seconds'] for w in ws);peak=max(w['peak_working_set_bytes'] for w in ws[1:]);commit=max(w['peak_pagefile_bytes'] for w in ws[1:])
assert seconds<240 and max(peak,commit)<256*1024**2 and ws[0]['peak_pagefile_bytes']<512*1024**2
warm=load('WARM_STATE.json');final=load('FINAL_STATE.json');choices=load('DOCUMENT_CHOICES.json');ds=load('DOCUMENT_SCORES.json')
use={n:Counter(x['choices'][n] for x in choices) for n in ['TRUE','SHUFFLE']}
switches={n:sum(x['choices'][n]!=y['choices'][n] for x,y in zip(choices,choices[1:])) for n in use}
hist={}
for phase,state in [('warm',warm),('final',final)]:
    hist[phase]={n:[{'index':i,'pair':lock['pairs'][i],'extra_bits_vs_base':state['scores'][n][i]} for i in sorted(range(64),key=lambda i:(state['scores'][n][i],i))[:5]] for n in use}
# Read-only hindsight diagnosis: never used for model selection or claimed as achieved performance.
saved={n:[0.]*64 for n in use};outputs=load('PREDICTIONS.json')
with (HERE/'BANK_TRACE.bin').open('rb') as f:
    f.seek(1024*sum(warm['hh'].values()))
    for e in outputs:
        if not all(0xac00<=c<=0xd7a3 for c in e['h']):continue
        ps=struct.unpack('<128d',f.read(1024))
        if e['y']==0x110000:continue
        for ni,n in enumerate(['TRUE','SHUFFLE']):
            for j in range(64):saved[n][j]+=math.log2(ps[ni*64+j]/e['probabilities']['BASE'])
    assert not f.read(1)
oracle={}
for n in use:
    j=max(range(64),key=lambda i:(saved[n][i],-i))
    oracle[n]={'candidate':j,'pair':lock['pairs'][j],'raw_bpc':r['raw_bpc']['BASE']-saved[n][j]/r['raw_characters'],
               'gain_over_fixed_true':r['raw_bpc']['FIXED_TRUE']-(r['raw_bpc']['BASE']-saved[n][j]/r['raw_characters'])}
true={int(c):v for c,v in lock['true_codes'].items()};mask=(1<<11172)-1;signatures={}
for bit in lock['active_bits']:
    pattern=sum(((true[c]>>bit)&1)<<k for k,c in enumerate(sorted(true)))
    signatures[bit]=min(pattern,mask^pattern)
partitions=len({(signatures[i],signatures[j]) for i,j in lock['pairs']})
payload={n:sum(len(co) for candidate in final['groups'][n] for co in candidate) for n in use}
fixedpayload=sum(len(co) for co in final['groups']['TRUE'][0])
dg={n:{d:v[n]['raw']-v['ADAPT_TRUE']['raw'] for d,v in ds.items()} for n in r['raw_bpc'] if n!='ADAPT_TRUE'}
signs={n:{'positive':sum(x>1e-9 for x in vs.values()),'negative':sum(x< -1e-9 for x in vs.values()),'zero':sum(abs(x)<=1e-9 for x in vs.values())} for n,vs in dg.items()}
diag={'candidate_usage':use,'document_boundary_switches':switches,'ranking':hist,'hindsight_fixed_candidate_oracle':oracle,
      'unique_canonical_partitions_up_to_branch_relabeling':partitions,'candidate_count_cells':payload,'fixed_true_count_cells':fixedpayload,
      'document_signs':signs,'document_gain_bits':dg,'warm_state_json_bytes':(HERE/'WARM_STATE.json').stat().st_size,
      'final_state_json_bytes':(HERE/'FINAL_STATE.json').stat().st_size,'candidate_trace_bytes':(HERE/'BANK_TRACE.bin').stat().st_size}
(HERE/'DIAGNOSIS.json').write_text(json.dumps(diag,ensure_ascii=False,indent=2),encoding='utf8')
rows='\n'.join(f"| {n} | {v:.9f} | {v-r['raw_bpc']['ADAPT_TRUE']:+.9f} |" for n,v in r['raw_bpc'].items())
rankrows='\n'.join(f"| {x['index']} | {tuple(x['pair'])} | {x['extra_bits_vs_base']:.6f} |" for x in hist['final']['TRUE'])
report=ROOT/'GLIM_흐름중_비트분기_선택학습_진단_2026-09-18.md'
report.write_text(f'''# 흐름 중 비트 분기 선택 학습

2026-09-18 · **{r['status']}** · 독립 검산 PASS · 실행 완료.

## 결과

64개의 비트쌍 후보를 관측 전 예측 성적으로 경쟁시켰으나, 새19문서 모두 기존(10,15)을 선택했다.
ADAPT_TRUE=FIXED_TRUE=LOCK_TRUE로 점수가 완전히 같았다. 분기를 자동선택하는 학습은
실행됐지만 기존 분기를 바꿔 성능을 개선하지는 못했다. 새 문서16,759자에서 BASE대비
{r['gains_adapt_true']['BASE']:.9f}BPC의 기존 관계학습 양성은 유지됐다.
SHUFFLE대비 {r['gains_adapt_true']['ADAPT_SHUFFLE']:.9f}BPC로+.01문턱미달.
고정분기대비+.01, 계속선택대비+.005 모두미달. ②83%유지.

| 방식 | 원문 BPC | ADAPT_TRUE 대비 추가 손실 |
|---|---:|---:|
{rows}

EOS는 모두 {r['eos_bits']['BASE']:.9f}bits. 원문/비한글/미등록출력/EOS는 기존 양수 정규화식 유지.
이 시험의 동적 선택 성공과 기존 비트 부품의 양성을 구분한다.

## 실제 학습 경로

각 후보는 이전글자와 현재글자의 두 비트로4개 문맥집단을 만든다. 완성출력 카운트와
BASE대비 관계후보의 신뢰도를 각 글자 관측후 갱신한다. 이 확률식은 이전stream과 같다.
후보 전체의 실제 예측 손실을 누적하고 문서가 시작되기 전에 그때까지의 최소손실 후보를 고른다.
BASE도 선택지에 포함하며 동률이면 BASE를 우선한다. 문서 안에서 주소는 고정하고 통계는 계속 학습한다.
현재 문서 정답을 본 뒤 그 문서의 주소를 고르지 않았다.

64쌍은 합법 canonical코드에서 비상수인 위치쌍을 사전hash순서로 정한63개와 기존(10,15)이다.
동등한0/1분기 이름 바꿈을 제외하면 실제 서로 다른 분할은 {partitions}개다.
TRUE와SHUFFLE은 같은64후보를 학습했다. SHUFFLE의 문자코드 치환은 이전 seed 그대로다.
이것은 한정된 후보 중 과거 예측오차로 선택하는 범용 학습이며 모든 비트 조합 탐색,
임의논리 생성, 새로운 수학의 발명을 뜻하지 않는다.

## 선택이 바뀌었나

warm 종료 TRUE승자는 index0=(10,15). 새19문서에서 TRUE의 문서간 주소변경은 {switches['TRUE']}회,
SHUFFLE은 {switches['SHUFFLE']}회였다. TRUE는모두0, SHUFFLE 사용횟수는 {dict(use['SHUFFLE'])}.
새 문서까지 포함한 누적 TRUE 성적 상위5개(낮을수록 좋음):

| 후보 | 비트쌍 | BASE대비 누적 추가 bits |
|---|---|---:|
{rankrows}

선택이 바뀌지 않은 것을 업데이트 코드가 실행되지 않았다고 해석하지 않는다.
매관측의 카운트·credit·score와 매문서의 선택을 독립 구현으로 검산했다.

사후 원인분해로 새 TEST만 보고64개 중 하나를 고정할 경우의 oracle도 계산했다.
TRUE oracle 후보 {oracle['TRUE']['candidate']}={tuple(oracle['TRUE']['pair'])},
BPC {oracle['TRUE']['raw_bpc']:.9f}, 기존고정대비 {oracle['TRUE']['gain_over_fixed_true']:+.9f}.
이는 새정답으로 고른 진단값이지 달성한 모델 성능이나 이후 채택값이 아니다.
이 유한64후보의 단일고정선택 범위에만 해당하며 문맥별 선택/추가비트/연속혼합 전체의 상한은 아니다.

## 입력과 한계

기존26문서32,355자/32,633사건 warm을 같은 순서로 사용했다. 기존fixed후보의 warm카운트가
이전실험과 같음을 검증했다. 동일시드후보bank를 추가로 학습했으므로 전체 상태는 이전보다 크다.
새자료는 같은뉴스원천에서 이전 {m['excluded_documents']}문서/{m['excluded_paragraphs']}정확문단을제외한
19문서16,759자/154문단/16,913사건이다. 제외목록기준문서/비공백정확문단중복0.
TEST SHA256: {m['test_sha256']}.
원천member SHA256: {m['member_sha256']}.
모든과거GLIM자료의미노출보장은아니며 기존평가파일은중복제외용읽기로만사용했다.
MODEL_LOCK후새TEST파싱. 각정답은채점후이후학습에만사용하는prequential계약이다.
고정모델held-out BPC와직접비교하지않는다. 한글58bit완성프레임단위로갱신한다.

TRUE와SHUFFLE의분기빈도는같지않다. 한 seed, 작은뉴스문서집합의부품결과다.
문서별BASE대비양수 {signs['BASE']['positive']}/음수 {signs['BASE']['negative']},
SHUFFLE대비양수 {signs['ADAPT_SHUFFLE']['positive']}/음수 {signs['ADAPT_SHUFFLE']['negative']}.
문서간학습이이어져독립적인19회고정모델시험은아니다.

## 비용과 검산

최종 TRUE64후보의분기출력 Counter항목 {payload['TRUE']:,}개, SHUFFLE {payload['SHUFFLE']:,}개,
기존 TRUE단일후보 항목 {fixedpayload:,}개. BASE공유장부/코드북/credit/점수/메타데이터는별도다.
전체bank상태JSON warm {diag['warm_state_json_bytes']:,}B → final {diag['final_state_json_bytes']:,}B.
검산용128후보확률trace {diag['candidate_trace_bytes']:,}B는배포모델아닌추가검증자료다.
같은예측이라면현재추가탐색비용의성능상보상은없다. 처리속도우위나동총예산효율을주장하지않는다.

독립원문Counter/Unicode역할조립/양수분해확률로 전체후보확률 {a['bank_probabilities_checked']:,}개,
보고예측 {a['reported_probabilities_checked']:,}개, 문서선택 {a['document_choices_checked']}개,
warm/final카운트·credit·score를대조했다. 최대확률오차 {a['max_probability_error']:.3g},
credit/누적score오차 {a['max_credit_score_error']:.3g}, 문서bits오차 {a['max_document_bits_error']:.3g}.
11,172canonical코드검증/기존fixed warm카운트동일/입력중복/보호hash 통과.
준비·실행·감사 {seconds:.6f}초, 준비peakcommit {ws[0]['peak_pagefile_bytes']:,}B(512MiB),
나머지peakworking {peak:,}B/commit {commit:,}B(256MiB), 누적240초내. GPU/외부모델/재튜닝없음.

## 남은 질문과 순차 단계

확인한 것은 전 문서에 하나의 비트쌍을 고르는 선택법이다. 관계를 문맥별로 다르게 만들거나
부분관계를 합성하는 알고리즘까지 검증한 것은 아니다. 같은 후보bank의 선택주기/누적신뢰도
노브를 조정하기 전에 그 표현 범위를 바꾸는 새 가설이 필요한지 판단해야 한다.

| 단계 | 목표 | 달성률 | 상태 |
|---|---|---:|---|
| ① | 비트 표현·합법 입출력 | 100% · 4/4 | 현재 범위 완료 |
| ② 📍 | 관계 학습·문맥별 선택 | 83% · 5/6 | 자동분기선택 추가효과 없음 |
| ③ | 통합 관계 알고리즘 | 0% | 대기 |
| ④ | 비트 구조·연산 이점 | 0% | 대기 |
| ⑤ | 일반 예측기·확장성 | 0% | 대기 |
| ⑥ | Transformer 초과 | 0% | 대기 |

근거: [계약](D:/글림파일들/_glim_learned_bit_routes_20260918/CONTRACT.md),
[결과](D:/글림파일들/_glim_learned_bit_routes_20260918/RESULT.json),
[독립 감사](D:/글림파일들/_glim_learned_bit_routes_20260918/INDEPENDENT_AUDIT.json).
''',encoding='utf8')
done={'status':'COMPLETE_LEARNED_BIT_ROUTE_DIAGNOSTIC','scientific_status':r['status'],'report':str(report),'report_sha256':sha(report),
      'elapsed_child_seconds':seconds,'stage2_percent':83,'artifacts':{p.name:sha(p) for p in HERE.iterdir() if p.is_file() and p.name!='COMPLETION.json'}}
(HERE/'COMPLETION.json').write_text(json.dumps(done,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps({'seconds':seconds,'usage':use,'switches':switches,'oracle':oracle,'distinct_partitions':partitions,'counter_cells':payload,
                 'fixed_cells':fixedpayload,'state_bytes':diag['final_state_json_bytes'],'document_signs':signs},ensure_ascii=False))
