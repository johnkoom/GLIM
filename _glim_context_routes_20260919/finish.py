import hashlib,json,math,struct
from collections import Counter,defaultdict
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
load=lambda n:json.loads((HERE/n).read_text(encoding='utf8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
r=load('RESULT.json');m=load('MANIFEST.json');a=load('INDEPENDENT_AUDIT.json');lock=load('MODEL_LOCK.json');start=load('START.json')
assert a['status']=='PASS_INDEPENDENT_ALL_CANDIDATE_PREQUENTIAL_REPLAY' and a['conditional_scores_and_choices_checked']
for group in [m['protected'],m['prior_input_hashes']]:
    for p,h in group.items():assert sha(Path(p))==h
for p,h in start['code'].items():assert sha(HERE/p)==h
assert sha(HERE/'MANIFEST.json')==start['manifest'] and sha(HERE/'CONTRACT.md')==start['contract']==m['contract_sha256']
assert sha(HERE/'TEST.jsonl')==m['test_sha256']
ws=[load(f'WATCH_0{i}_{n}.json') for i,n in [(1,'prepare'),(2,'run'),(3,'audit')]]
assert all(w['exit_code']==0 and not w['stopped_for'] for w in ws)
seconds=sum(w['seconds'] for w in ws);peak=max(w['peak_working_set_bytes'] for w in ws[1:]);commit=max(w['peak_pagefile_bytes'] for w in ws[1:])
assert seconds<240 and max(peak,commit)<256*1024**2 and ws[0]['peak_pagefile_bytes']<512*1024**2
warm=load('WARM_STATE.json');final=load('FINAL_STATE.json');choices=load('DOCUMENT_CHOICES.json');ds=load('DOCUMENT_SCORES.json');outputs=load('PREDICTIONS.json')
codes={n:{int(c):v for c,v in lock[field].items()} for n,field in [('TRUE','true_codes'),('SHUFFLE','shuffle_codes')]}
use={n:[Counter(x['context_choices'][n][b] for x in choices) for b in range(4)] for n in codes}
switches={n:[sum(x['context_choices'][n][b]!=y['context_choices'][n][b] for x,y in zip(choices,choices[1:])) for b in range(4)] for n in codes}
effect=[{'raw_events':0,'saved_bits_vs_fixed':0.,'saved_bits_vs_global':0.} for _ in range(4)]
oracle_saved={n:[[0.]*64 for _ in range(4)] for n in codes}
with (HERE/'BANK_TRACE.bin').open('rb') as trace:
    trace.seek(1024*sum(warm['hh'].values()))
    for e in outputs:
        h=e['h']
        if not all(0xac00<=c<=0xd7a3 for c in h):continue
        ps=struct.unpack('<128d',trace.read(1024))
        if e['y']==0x110000:continue
        for ni,(n,code) in enumerate(codes.items()):
            b=2*((code[h[0]]>>10)&1)+((code[h[1]]>>15)&1)
            for j in range(64):oracle_saved[n][b][j]+=math.log2(ps[ni*64+j]/e['probabilities']['BASE'])
            if n=='TRUE':
                effect[b]['raw_events']+=1
                effect[b]['saved_bits_vs_fixed']+=math.log2(e['probabilities']['CONTEXT_TRUE']/e['probabilities']['FIXED_TRUE'])
                effect[b]['saved_bits_vs_global']+=math.log2(e['probabilities']['CONTEXT_TRUE']/e['probabilities']['GLOBAL_TRUE'])
    assert not trace.read(1)
oracle={}
for n,rows in oracle_saved.items():
    selected=[];saved=0.
    for row in rows:
        j=max(range(64),key=lambda i:(row[i],-i));j=j if row[j]>0 else -1;selected.append(j);saved+=row[j] if j>=0 else 0.
    value=r['raw_bpc']['BASE']-saved/r['raw_characters']
    oracle[n]={'choices':selected,'pairs':[lock['pairs'][j] if j>=0 else None for j in selected],'raw_bpc':value,
               'gain_vs_global_true':r['raw_bpc']['GLOBAL_TRUE']-value,'gap_vs_achieved_context_true':r['raw_bpc']['CONTEXT_TRUE']-value}
assert abs(sum(v['saved_bits_vs_fixed'] for v in effect)-r['gains_context_true']['FIXED_TRUE']*r['raw_characters'])<1e-7
gains={n:{d:v[n]['raw']-v['CONTEXT_TRUE']['raw'] for d,v in ds.items()} for n in r['raw_bpc'] if n!='CONTEXT_TRUE'}
signs={n:{'positive':sum(v>1e-9 for v in vs.values()),'negative':sum(v< -1e-9 for v in vs.values()),'zero':sum(abs(v)<=1e-9 for v in vs.values())} for n,vs in gains.items()}
old=ROOT/'_glim_learned_bit_routes_20260918/WARM_STATE.json'
diag={'context_candidate_usage':use,'condition_switches':switches,'context_effects':effect,'hindsight_static_condition_oracle':oracle,'document_signs':signs,'document_gain_bits':gains,
      'additional_condition_scores':2*4*64,'warm_state_json_bytes':(HERE/'WARM_STATE.json').stat().st_size,'warm_extra_json_bytes_vs_global':(HERE/'WARM_STATE.json').stat().st_size-old.stat().st_size,
      'final_state_json_bytes':(HERE/'FINAL_STATE.json').stat().st_size,'trace_bytes':(HERE/'BANK_TRACE.bin').stat().st_size}
(HERE/'DIAGNOSIS.json').write_text(json.dumps(diag,ensure_ascii=False,indent=2),encoding='utf8')
score_rows='\n'.join(f"| {n} | {v:.9f} | {v-r['raw_bpc']['CONTEXT_TRUE']:+.9f} |" for n,v in r['raw_bpc'].items())
condition_rows='\n'.join(f"| {b} | {tuple(r['warm_pairs'][b]) if r['warm_pairs'][b] else 'BASE'} | {dict(use['TRUE'][b])} | {switches['TRUE'][b]} | {v['raw_events']} | {v['saved_bits_vs_fixed']:+.6f} |" for b,v in enumerate(effect))
report=ROOT/'GLIM_문맥별_비트관계_선택조합_진단_2026-09-19.md'
report.write_text(f'''# 문맥별 비트 관계 선택 조합

2026-09-19 · **{r['status']}** · 작은 비교 양성 보존 · 독립 검산 PASS · 실행 완료.

## 결과

문맥마다 다른 비트관계를 선택하는 CONTEXT_TRUE는 새17문서16,427자에서
기존단일고정/전역선택보다 {r['gains_context_true']['GLOBAL_TRUE']:.9f} BPC 개선됐다.
BASE보다 {r['gains_context_true']['BASE']:.9f}, 동일조건선택SHUFFLE보다
{r['gains_context_true']['CONTEXT_SHUFFLE']:.9f} BPC 개선.
문맥별선택의양성은있지만 FIXED/GLOBAL/SHUFFLE대비각+.01의주요효과문턱은미달이다.
warm때선택을고정한LOCK_CONTEXT_TRUE보다 {r['gains_context_true']['LOCK_CONTEXT_TRUE']:.9f}
BPC 개선됐으나 추가갱신문턱+.005에도미달했다. 결과후문턱을낮추지않는다.

| 방식 | 원문 BPC | CONTEXT_TRUE 대비 추가 손실 |
|---|---:|---:|
{score_rows}

EOS는전부 {r['eos_bits']['BASE']:.9f}bits. 원문BPC/EOS를구분하고비한글/미등록출력도포함한다.
GLOBAL_TRUE=FIXED_TRUE였고 GLOBAL_SHUFFLE는이전처럼candidate40을선택했다.

## 무엇을 학습·조합했나

고정조건은이전두한글의bit10/bit15로만드는4종류다. 각조건에서64개후보의관측전예측성적을
따로누적하고문서시작전에조건별승자를선택한다. 글자도착전해당조건의선택된후보로확률을읽고,
도착후모든후보의출력빈도·신뢰도·전체성적·조건별성적을갱신한다.
현재문서정답으로그문서의선택을바꾸지않는다. 독립감사에서모든조건score와선택을검증했다.

64후보분포자체는이전과그대로다. 조건마다별도출력장부를새로학습한16분기모델이아니며,
문맥에따라어느기존후보분포를읽을지조합한것이다. 조건분할비트도아직고정이다.
한번의예측은한후보의정규화공동출력을사용하므로확률곱의정규화문제나독립출력bit조립문제는없다.
임의관계프로그램생성·새수학·장기의미기억의완성을주장하지않는다.

## 어느 조건에서 이득이 났나

아래조건은10/15두비트값으로정해진0~3주소다. 사용후보번호는MODEL_LOCK의64쌍목록을가리킨다.

| 조건 | warm때 비트쌍 | 새문서별 후보 사용횟수 | 문서간 변경 | 원문 HH사건 | 고정 대비 절약bits |
|---|---|---|---:|---:|---:|
{condition_rows}

조건별서로다른관계가실제로선택되었다. 시험종료시TRUE선택은 {r['final_context_choices']['TRUE']}.
문서별GLOBAL_TRUE대비양수 {signs['GLOBAL_TRUE']['positive']}개/음수 {signs['GLOBAL_TRUE']['negative']}개/
동률 {signs['GLOBAL_TRUE']['zero']}개, CONTEXT_SHUFFLE대비양수 {signs['CONTEXT_SHUFFLE']['positive']}개/
음수 {signs['CONTEXT_SHUFFLE']['negative']}개. 문서간학습이이어져독립적인17회시험은아니다.

## 사후 선택 여지 진단

새TEST정답으로4조건마다고정후보하나를최적으로고른TRUE oracle 선택은
{oracle['TRUE']['choices']} (비트쌍 {oracle['TRUE']['pairs']})다.
BPC {oracle['TRUE']['raw_bpc']:.9f}, GLOBAL_TRUE대비 +{oracle['TRUE']['gain_vs_global_true']:.9f},
실제CONTEXT_TRUE보다 {oracle['TRUE']['gap_vs_achieved_context_true']:.9f} BPC 좋다.
이값은TEST정답으로고른사후진단이며채택값/실현성능으로사용하지않았다.
고정된4조건·유한64후보·조건당시험전체에한선택이라는범위의최적값일뿐,
문서마다선택변경/새조건/더많은bit/다른관계분포전체의상한이아니다.

## 입력·비용·검산

warm은이전과동일26문서32,355자/32,633사건. 이전bank의global/직전글자/정확문맥/
HH/후보카운트/credit/전역score가모두동일함을확인했다. 추가된것은조건score다.
기존 {m['excluded_documents']}문서/{m['excluded_paragraphs']}비공백정확문단을제외한새17문서,
16,427자/146문단/16,573사건에서평가했다. 문서/비공백정확문단중복0.
TEST SHA256: {m['test_sha256']}.
원천member SHA256: {m['member_sha256']}.
이는제외목록기준의새자료이며모든역사적자료미노출을보장하지않는다. 이전평가파일은중복제외용읽기.
MODEL_LOCK후새TEST파싱. 정답은채점후이후학습에사용하는prequential검사이며동결held-out과다르다.
한글58bit완성프레임단위갱신, bit당상태전이학습이아니다.

조건부선택을위해TRUE/SHUFFLE합계512개score를추가했다. 전역선택은각64개,
조건별선택은각256개score다. 출력장부는bank공유라추가출력Counter는없다.
warm상태JSON {diag['warm_state_json_bytes']:,}B (이전전역선택warm보다 {diag['warm_extra_json_bytes_vs_global']:,}B증가),
최종상태JSON {diag['final_state_json_bytes']:,}B. 후보확률trace {diag['trace_bytes']:,}B는검산용이다.
단일fixed보다64후보탐색장부비용은여전히크며동총예산우위를주장하지않는다.
TRUE/SHUFFLE의조건점유빈도는다르고치환seed도하나라구조고유성확정에는제약이있다.

독립원문Counter/Unicode역할분해/양수확률식으로후보확률 {a['bank_probabilities_checked']:,}개,
보고예측 {a['reported_probabilities_checked']:,}개,문서전선택17회/각4조건score/최종장부검산.
최대확률오차 {a['max_probability_error']:.3g},credit·score {a['max_credit_score_error']:.3g},
문서bits {a['max_document_bits_error']:.3g}. 11,172canonical코드/입력제외/보호hash통과.
준비·실행·감사 {seconds:.6f}초. 준비peakcommit {ws[0]['peak_pagefile_bytes']:,}B(512MiB),
나머지peakworking {peak:,}B/commit {commit:,}B(256MiB),누적240초내.
GPU/외부모델/후보·seed·문턱재튜닝없음.

## 판단과 순차 단계

맞는해석: 전체문맥에하나를고를때없던추가이득이문맥별관계선택에서작게발생했다.
틀린확대: 작은차이로문맥별관계알고리즘완성·GLIM고유성·주요채택문턱충족을선언하는것.
다음설계는이익이난조건과사후선택여지를보존하고,더많은선택노브보다관계분포자체에
현재문맥을어떻게반영할지구분해야한다. 이번관측만으로특정다음후보의성공을전제하지않는다.

| 단계 | 목표 | 달성률 | 상태 |
|---|---|---:|---|
| ① | 비트 표현·합법 입출력 | 100% · 4/4 | 현재 범위 완료 |
| ② 📍 | 관계 학습·문맥별 선택 | 83% · 5/6 | 조건부선택 작은양성, 채택미달 |
| ③ | 통합 관계 알고리즘 | 0% | 대기 |
| ④ | 비트 구조·연산 이점 | 0% | 대기 |
| ⑤ | 일반 예측기·확장성 | 0% | 대기 |
| ⑥ | Transformer 초과 | 0% | 대기 |

근거: [계약](D:/글림파일들/_glim_context_routes_20260919/CONTRACT.md),
[결과](D:/글림파일들/_glim_context_routes_20260919/RESULT.json),
[독립감사](D:/글림파일들/_glim_context_routes_20260919/INDEPENDENT_AUDIT.json).
''',encoding='utf8')
done={'status':'COMPLETE_CONTEXT_ROUTE_DIAGNOSTIC','scientific_status':r['status'],'report':str(report),'report_sha256':sha(report),
      'elapsed_child_seconds':seconds,'stage2_percent':83,'artifacts':{p.name:sha(p) for p in HERE.iterdir() if p.is_file() and p.name!='COMPLETION.json'}}
(HERE/'COMPLETION.json').write_text(json.dumps(done,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps({'seconds':seconds,'usage':use,'switches':switches,'effect':effect,'oracle':oracle,'signs':signs,'extra_warm_bytes':diag['warm_extra_json_bytes_vs_global'],'final_bytes':diag['final_state_json_bytes']},ensure_ascii=False))
