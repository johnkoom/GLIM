import hashlib,json,math
from collections import defaultdict
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
load=lambda n:json.loads((HERE/n).read_text(encoding='utf8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
r=load('RESULT.json');audit=load('INDEPENDENT_AUDIT.json');manifest=load('MANIFEST.json');lock=load('MODEL_LOCK.json')
assert audit['status']=='PASS_INDEPENDENT_STATES_FEATURES_CREDIT_SELECTION_PROBABILITIES'
for p,h in manifest['protected'].items():assert sha(Path(p))==h
for p,h in manifest['prior_input_hashes'].items():assert sha(Path(p))==h
for p,h in load('EXECUTION_START.json')['code_hashes'].items():assert sha(HERE/p)==h
assert sha(HERE/'TEST.jsonl')==manifest['test_sha256'] and sha(HERE/'FIT.jsonl')==manifest['fit_sha256']
assert sha(HERE/'CONTRACT.md')==manifest['contract_sha256']
ws=[load(f'WATCH_0{i}_{name}.json') for i,name in [(1,'prepare'),(2,'run'),(3,'audit')]]
assert all(w['exit_code']==0 and not w['stopped_for'] for w in ws)
seconds=sum(w['seconds'] for w in ws);peak=max(w['peak_working_set_bytes'] for w in ws[1:]);commit=max(w['peak_pagefile_bytes'] for w in ws[1:])
assert seconds<240 and max(peak,commit)<256*1024**2 and ws[0]['peak_pagefile_bytes']<512*1024**2
selected=defaultdict(lambda:{'raw_events':0,'saved_bits_vs_base':0.0})
for e in load('TEST_PROBABILITIES.json'):
    j=e['choices']['AGREEMENT']
    if j and e['y']!=0x110000:
        k='agreement_bin_'+str(e['features'][j-1][3]);selected[k]['raw_events']+=1
        selected[k]['saved_bits_vs_base']+=math.log2(e['probabilities']['AGREEMENT']/e['probabilities']['BASE'])
unseen=r['seen_unseen']['unseen'];seen=r['seen_unseen']['seen']
unseen_extra=unseen['AGREEMENT']-unseen['BASE'];seen_extra=seen['AGREEMENT']-seen['BASE'];total_extra=unseen_extra+seen_extra
ds=load('DOCUMENT_SCORES.json');dg={d:v['BASE']['raw']-v['AGREEMENT']['raw'] for d,v in ds.items()}
diagnosis={'seen_added_bits':seen_extra,'unseen_added_bits':unseen_extra,'total_added_bits':total_extra,
 'unseen_fraction_of_net_added_bits':unseen_extra/total_extra if total_extra else None,
 'selected_agreement_bins':dict(selected),'document_positive':sum(v>1e-9 for v in dg.values()),
 'document_negative':sum(v< -1e-9 for v in dg.values()),'document_zero':sum(abs(v)<=1e-9 for v in dg.values()),
 'document_saved_bits':dg}
(HERE/'DIAGNOSIS.json').write_text(json.dumps(diagnosis,ensure_ascii=False,indent=2),encoding='utf8')
report=ROOT/'GLIM_문서집단_후속일치도_공유선택_학습진단_2026-09-14.md'
rows='\n'.join(f"| {n} | {r['raw_bpc'][n]:.9f} | {r['raw_bpc']['BASE']-r['raw_bpc'][n]:+.9f} |" for n in r['raw_bpc'])
binrows='\n'.join(f"| {k} | {v['raw_events']} | {v['saved_bits_vs_base']:.6f} |" for k,v in sorted(selected.items()))
body=f'''# 문서 집단 후속 일치도로 공유 부품을 선택한 학습 진단

2026-09-14 · **{r['status']}** · 독립 검산 PASS.

## 결과

여러 문서의 donor 후속 일치도·관측량을 특징으로 학습한 AGREEMENT는 새 문서에서
BASE보다 {-r['gains_agreement']['BASE']:.9f}BPC, 관측량만 보는 SUPPORT보다
{-r['gains_agreement']['SUPPORT']:.9f}BPC 나빴다. 이번 공유 선택 후보는 채택하지 않는다.
정확 문맥의 OOF 성적을 쓰는 EXACT는 BASE보다
{r['raw_bpc']['BASE']-r['raw_bpc']['EXACT']:.9f}BPC 좋아 작은 비교 양성으로 보존한다.

| 모델 | 원문 BPC | BASE 대비 개선 |
|---|---:|---:|
{rows}

EOS는 전부 {r['eos_bits']['BASE']:.9f}bits로 동일하다.
사전 문턱 AGREEMENT의 BASE 대비+0.01/SUPPORT 대비+0.005BPC는 모두 미달했다.

## 독립 문서와 제한

FIT은 기존51문서66,248자다. 새 TEST는 같은 뉴스 원천의 {r['test_documents']}문서
{r['raw_characters']:,}자/{manifest['test_paragraphs']}문단이고, 이전 연속 연구의
{manifest['excluded_documents']}문서/{manifest['excluded_paragraphs']}개 정확문단을 제외했다.
문서·정확문단 중복0, 원문/HTML/구분자/EOS 보존. 이전 최종평가 파일은 제외목록을 만들 때만
읽었으며 그 자료로 후보를 재평가하지 않았다. 모든 역사적 GLIM 파일의 미노출까지 보장하는 것은 아니다.
새 TEST의 내용은 MODEL_LOCK 작성 후 주학습기에서 처음 파싱했다.

TEST SHA256: {manifest['test_sha256']}.
source member SHA256: {manifest['member_sha256']}.
새 문서1분할의 부품 검사이고 새 장르/대규모/Transformer 비교가 아니다.

## 무엇을 바꿨나

고정 BASE+6필드공유의 확률식은 그대로 뒀다. 각 후보의 donor를 서로 겹치지 않는
학습 문서 집단 A/B로 나누고 자기 문맥의 출력 카운트를 뺐다.
두 집단의 완성 후속 분포가 얼마나 겹치는지 계산했다. 작은 집단의 불확실성을 구분하고,
초중종 역할/자기 문맥 관측량/donor 관측량/일치도 구간을 조건으로 사용했다.
현재 정답은 이 입력 특징에 들어가지 않는다.

FIT 문서2fold OOF의 실제 BASE 대비 절약 bits를 특징셀/문서별로 학습했다.
32사건/4문서 이상이며 문서2/3 이상에서 절약이 양수인 셀만 공유를 허용했다.
지지량과 일치도를 넣은 AGREEMENT는 204개 관측셀 중9개,
지지량만 넣은 SUPPORT는95개 중5개에서 양수 score를 배웠다.
GLOBAL은 OOF에서 BASE를 선택했다. EXACT는 정확 문맥167개에 공유 선택을 학습했다.
beta는 BASE OOF에서64를 선택했고 새 TEST에서 바꾸지 않았다.

일치도는 부동소수점 문턱 오차를 피하려고 정수 질량으로 비교했다.
독립 감사는 Fraction의 정확 유리수로 같은 구간을 검산했다.
일치도 구간은 0=한 집단 donor4사건 미만,1=<0.25,2=[0.25,0.5),3=>=0.5다.
반복성은 공유 대상 문맥에 대한 적합성의 충분조건으로 가정하지 않고, 예측오차로 검증했다.

## 손해가 발생한 위치

| 문맥 | 원문 사건 | AGREEMENT 추가 bits |
|---|---:|---:|
| FIT에서 본 문맥 | {seen['events']} | {seen_extra:.6f} |
| FIT에서 못 본 문맥 | {unseen['events']} | {unseen_extra:.6f} |

순추가손실 {total_extra:.6f}bits 중 {diagnosis['unseen_fraction_of_net_added_bits']*100:.2f}%가
FIT 미관측 문맥에서 나왔다. 이 비율은 서로 다른 사건 수를 보정한 원인 효과가 아니라
총손실 기여 분해다. EXACT는 미관측 문맥에서 BASE로 돌아가며 이 구간 손해가 없었다.
AGREEMENT는903개 HH사건, SUPPORT는929개, EXACT는714개에 공유를 적용했다.

AGREEMENT가 고른 일치도 구간의 사후 기여(새 후보 선택에는 사용하지 않음):

| 구간 | 적용 원문 사건 | BASE 대비 절약 bits |
|---|---:|---:|
{binrows}

문서별 AGREEMENT의 BASE 대비 양수 {diagnosis['document_positive']}개/음수
{diagnosis['document_negative']}개/동률 {diagnosis['document_zero']}개다.
현재의 관측량·일치도 구간만으로 새 문맥의 유익한 공유를 잘 구분하지 못했다.
이는 donor 일치도가 언제나 무용하다는 증거가 아니며, 표본/구간/조건/선택 학습 중
어느 부분이 유일한 원인인지는 분리되지 않았다.

## 정확성과 비용

독립 원문 Counter/Unicode 역할 주소/양수 혼합식으로9개 분포 상태를 다시 만들었다.
OOF {audit['oof_events']:,}사건, 문서별 특징셀 credit {audit['credit_doc_cells']:,}개,
TEST 특징 {audit['test_features']:,}개/확률 {audit['test_probabilities']:,}개와 선택·문서 점수를 확인했다.
최대 credit bits 오차 {audit['max_credit_bits_error']:.3g}, OOF 총 bits 오차
{audit['max_oof_total_bits_error']:.3g}, 확률오차 {audit['max_probability_error']:.3g}.
보호 입력/encoder/목표/코드 해시 불변. 주실행의 특징/학습 함수를 감사에 재사용하지 않았다.

준비/학습/감사 경과 합 {seconds:.6f}초. 준비 peak commit
{ws[0]['peak_pagefile_bytes']:,}B(512MiB 제한), 학습/감사 최대 working set {peak:,}B,
commit {commit:,}B(256MiB 제한), 누적240초 이내 완료했다.
코드북·여러 카운트 장부·선택표를 모두 보존한 진단이며 압축/속도 우위를 주장하지 않는다.
GPU/외부 모델/재실행 없음. 같은 비트 특징의 자모 구현은 검산이며 표현별 독립 학습 우위가 아니다.

근거: [CONTRACT.md](D:/글림파일들/_glim_donor_agreement_20260914/CONTRACT.md),
[RESULT.json](D:/글림파일들/_glim_donor_agreement_20260914/RESULT.json),
[INDEPENDENT_AUDIT.json](D:/글림파일들/_glim_donor_agreement_20260914/INDEPENDENT_AUDIT.json).

## 순차 단계

| 단계 | 목표 | 달성률 | 상태 |
|---|---|---:|---|
| ① | 비트 표현·합법 입출력 | 100% | 현재 범위 완료 |
| ② 📍 | 관계 학습·문맥별 선택 | 83% | 새 문서 공유 선택 후보 미달 |
| ③ | 통합 관계 알고리즘 | 0% | 대기 |
| ④ | GLIM 구조·연산 이점 | 0% | 대기 |
| ⑤ | 일반 예측기·확장성 | 0% | 대기 |
| ⑥ | Transformer 초과 | 0% | 대기 |
'''
report.write_text(body,encoding='utf8')
done={'status':'COMPLETE_DONOR_AGREEMENT_LEARNING','scientific_status':r['status'],'report':str(report),
      'report_sha256':sha(report),'elapsed_child_seconds':seconds,'stage2_percent':83,
      'artifacts':{p.name:sha(p) for p in HERE.iterdir() if p.is_file() and p.name!='COMPLETION.json'}}
(HERE/'COMPLETION.json').write_text(json.dumps(done,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps({'status':done['status'],'seconds':seconds,'diagnosis':{k:v for k,v in diagnosis.items() if k!='document_saved_bits'}},ensure_ascii=False))
