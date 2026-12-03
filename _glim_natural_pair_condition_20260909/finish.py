"""Serialize measured state and record the completed experiment, without refitting."""
import hashlib
import json
import sys
from pathlib import Path
import core as c
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent


def read(n):return json.loads((HERE/n).read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(n,v):
    data=json.dumps(v,ensure_ascii=False,separators=(',',':')).encode('utf8')
    with (HERE/n).open('xb') as f:f.write(data)
    return len(data)


def deep(o,seen=None):
    if seen is None:seen=set()
    if id(o) in seen:return 0
    seen.add(id(o));n=sys.getsizeof(o)
    if isinstance(o,dict):n+=sum(deep(k,seen)+deep(v,seen) for k,v in o.items())
    elif isinstance(o,(list,tuple)):n+=sum(deep(v,seen) for v in o)
    return n


def main():
    r,l,a,d,s,manifest=[read(n) for n in ('RESULT.json','MODEL_LOCK.json','INDEPENDENT_AUDIT.json','POSTHOC_RESULT.json','START.json','MANIFEST.json')]
    assert a['status']=='PASS' and d['primary_results_unchanged']
    for path,digest in s['protected'].items():assert sha(Path(path))==digest
    for name,digest in s['code'].items():assert sha(HERE/name)==digest
    assert sha(HERE/'MODEL_LOCK.json')==r['model_lock_sha256']
    common=read('COMMON_COUNTS.json')['65536'];last=l['scales']['65536']
    shared=dict(counts=common,beta=last['beta'],prior_hangul_mass=.5,global_prior_strength=8,
                class_strength=32,previous_strength=16,expert_strength=32,eos=c.EOS,output_count=c.U)
    shared_bytes=write('DEPLOY_COMMON.json',shared)
    costs={}
    with c.np.load(HERE/'CODEBOOKS.npz') as z:
        for arm in c.ARMS:
            with (HERE/(arm+'_CODEBOOK.bin')).open('xb') as f:f.write(z[arm].tobytes())
        for name,m in last['models'].items():
            model={k:m[k] for k in ('mode','indices','bits','counts','totals','lam')}
            b=write('DEPLOY_'+name+'.json',model);arm=name.rsplit('_',1)[0]
            costs[name]=dict(additional_state_bytes=b,codebook_bytes=z[arm].nbytes,
                             total_with_shared_bytes=shared_bytes+b+z[arm].nbytes,
                             model_python_objects_bytes=deep(model),arm_fit_seconds=m['arm_fit_seconds'])
    rr,_=c.prefix(c.rows(HERE/'TRAIN.jsonl'),65536);ev,_,_=c.events(rr);base=c.Base(ev)
    costdata=dict(common_serialized_bytes=shared_bytes,common_runtime_python_graph_bytes=deep(base.__dict__),
                  training_event_array_bytes=ev.nbytes,models=costs,
                  note='common code/runtime/source inputs and search temporaries are separate; no equal-quality efficiency verdict')
    write('STATE_COSTS.json',costdata)
    traces=[read(f'WATCH_{i:02d}_{name}.json') for i,name in ((1,'prepare'),(2,'run'),(3,'audit'),(4,'diagnose'))]
    seconds=sum(t['seconds'] for t in traces)
    assert seconds<300 and all(t['exit_code']==0 and t['stopped_for'] is None for t in traces)
    assert all(max(t['peak_working_set_bytes'],t['peak_pagefile_bytes'])<=(512 if i==0 else 192)*1024**2 for i,t in enumerate(traces))
    scales=[]
    for row in r['scales']:
        sc=row['scores'];scales.append(f"| {row['actual_train_chars']:,} | {sc['TOKEN2']['bpc']:.6f} | {sc['TRUE58_SINGLE']['bpc']:.6f} | {sc['TRUE58_PAIR']['bpc']:.6f} | {row['true_pair_comparisons']['TOKEN2']['gain_bpc']:.6f} |")
    final=r['scales'][-1];table=[]
    for name in r['names']:
        lam='—' if name=='TOKEN2' else f"{last['models'][name]['lam']:g}"
        total=shared_bytes if name=='TOKEN2' else costs[name]['total_with_shared_bytes']
        table.append(f"| {name} | {final['scores'][name]['bpc']:.6f} | {lam} | {total:,} |")
    comparisons=[]
    for name,cmp in final['true_pair_comparisons'].items():
        lo,hi=cmp['ci95'];comparisons.append(f"| {name} | {cmp['gain_bpc']:+.6f} | [{lo:+.6f}, {hi:+.6f}] | {'PASS' if cmp['pass_gate'] else '문턱 미달'} |")
    post=[]
    for row in d['scales']:
        vals=row['scores'];post.append(f"| {l['scales'][str(row['target'])]['actual_train_chars']:,} | {vals['TRUE58_PAIR']:.6f} | {vals['NO_CONDITION']:.6f} | {vals['GLOBAL_PRIOR']:.6f} |")
    positions=[]
    labels=dict(outside_HH='적용 밖',seen_pair_target='관측한 문맥·후속',seen_context_unseen_target='본 문맥·못 본 후속',unseen_context_seen_prev='못 본 문맥·본 직전 문자',unseen_output='미등록 출력',unseen_prev='미등록 직전 문자')
    for name,row in d['scales'][-1]['position_decomposition'].items():
        positions.append(f"| {labels[name]} | {row['positions']:,} | {row['true_gain_whole_bpc']:+.6f} |")
    resources=[]
    for label,t in zip(('원문 준비','학습·보정·시험','독립 감사','사후 원인 분리'),traces):
        resources.append(f"| {label} | {t['seconds']:.3f} | {t['peak_working_set_bytes']/1024**2:.3f} | {t['peak_pagefile_bytes']/1024**2:.3f} |")
    data=[]
    for split,info in manifest['splits'].items():
        data.append(f"| {split} | {len(info['documents'])} | {info['paragraphs']} | {info['raw_scalars']:,} |")
    report=f'''# 자연 문장의 결합 조건: 예측 개선과 확률 보정 효과의 분리

2026-09-09. CPU 실행과 독립 감사 완료. **이번 두 글자 문맥 기준선 대비 전체 원문 예측은 네 규모 모두 개선됐다. 결합 조건이 단일 조건보다 더 주는 이득은 작았고, 개선의 상당 부분은 입력 조건 없이도 남았다.** 판정은 제한적 자연 예측 양성이다.

## 무엇을 구현했나

앞 두 한글의 비트 조건을 각각 하나씩 골라00/01/10/11의 네 경우를 구분하고, 각 경우의 완성된 후속 문자 빈도를 학습했다. 글자 내부 비트의 확률을 독립으로 곱하지 않는다. 학습 자료에서 전문가 자체의 예측 손실이 가장 낮은 조건을 선택하고 CAL에서 사용 비중을 정했다.

공통 기준선TOKEN2는 실제 앞 두 글자의 후속 빈도를 사용하며, 표본이 부족하면 직전 문자→문맥 종류→전체 빈도 순으로 확률을 보정한다. 후보는 이미 관측한 글자쌍의 후속 카운트를 유지하고, 부족한 문맥에 쓰는 기본 분포 일부를 학습한 조건 분포로 바꾼다. 따라서 바뀐 부품은 기록된 사건 자체보다 희소 문맥의 예측 보정이다.

기본 prior는 합법 한글에 질량1/2를 주므로, 이전 자연 soft-rules의 매우 약한 미등록 한글 prior를 그대로 재사용하지 않았다. 단, 아래 사후 대조가 보여주듯 현재TOKEN2도 모든 보정법을 최적화한 기준선은 아니다.

## 새 원문과 동결 시험

| 분할 | 문서 | 문단 | 원문 글자 |
|---|---:|---:|---:|
{chr(10).join(data)}

기존 selector 및 자연 soft-rules에서 사용한 문서·정확 비공백 문단을 제외했다. 새 분할 사이와 지정한 기존 입력 사이의 정확 중복은0이다. 같은 뉴스 출처의 유사 주제나 모든 과거 실행과의 중복까지 제거한 것은 아니다. 문서 내용 해시로 분할했으며, 학습 규모는 문서를 자르지 않고 목표 글자 수를 넘는 경계까지 채웠다.

전체 원문을 정규화 없이 평가했다. 공백·기호·비한글·미등록 문자와 문단 종료를 포함한 확률 공간이다. BPC의 분모는TEST원문16,735자이며 EOS143개 비용은 별도다. 원문에 있던 '<'/'>'578자도 포함한다. 과거 두 글자가 모두 한글인 적용 위치는{r['test_eligible_raw_chars']:,}자이며 나머지는 기준선과 같다.

모든 후보·규모의 beta/lambda를 CAL에서 고르고 MODEL_LOCK.json을 쓴 다음 TEST를 열었다. 같은16개 시험 문서를 네 규모에서 사용하므로 네 번의 독립 재현으로 세지 않는다. 학습 데이터 순서는 한 개이며 seed 반복은 없다.

## 학습량에 따른 전체 원문 BPC

| 실제 학습 글자 | TOKEN2 | TRUE58 SINGLE | TRUE58 PAIR | PAIR의 TOKEN2 대비 이득 |
|---|---:|---:|---:|---:|
{chr(10).join(scales)}

기준선 대비 개선은약0.040→0.066BPC로 커졌다. 이 학습 경로에서의 관측은 보존한다. 처음부터 기준선보다 좋았던 곡선이며 초기 열세 뒤 역전 사례는 아니다. 데이터량 축의 관측으로, 같은 계산예산의 학습 곡선이나 Transformer 대비 스케일 법칙으로 바꾸지 않는다.

## 최대 규모의 대조

| 방식 | 전체 원문 BPC | CAL 사용량lambda | 실제 공통상태+추가상태+코드북 bytes |
|---|---:|---:|---:|
{chr(10).join(table)}

모든 규모의 기준선beta는CAL에서64를 골랐다. TRUE58과SHUFFLE58은45열에서2,025쌍, JAMO15는15열에서225쌍, ID14는14열에서196쌍을 별도로 학습했다. 후보 수와 분기·파일 비용이 달라 같은 용량 비교는 아니다. ID14에는 한글 음절의 산술 조립 순서가 남고, SHUFFLE은음절-코드 대응을 섞은 뒤 원래 역할을 복원하지 않는다.

최대 규모 TRUE58 SINGLE은 직전 글자의비트15를 골랐다. PAIR는 그 조건에 더 앞 글자의비트10을 더했다. 둘 다 현재58비트 배치의 종성 필드 내부다. 이것은 선택된 코드 조건의 위치 설명이며 특정 문법·의미 역할을 발견했다는 뜻은 아니다.

최대 규모의EOS비용은 모든 방식에서{final['scores']['TOKEN2']['eos_bits']:.6f}bits로 같았다. 코드북은 실제 구현에서 각 음절을uint64로 저장한89,376B이며 압축 가능한 이론적 최솟값으로 대체하지 않았다. 공통 상태 파일은{shared_bytes:,}B, 그 런타임Python객체 그래프는{costdata['common_runtime_python_graph_bytes']:,}B다. 공통 코드·실행기·입력·탐색 임시공간은 별도다. 같은 품질의 비용 우위를 측정한 비교가 아니다.

문서 단위 paired bootstrap2,000회의95%구간이다. 양수는TRUE58 PAIR의 개선이다. 이번 문턱은0.01BPC 이상이며 구간하단이0보다 큰 경우다. 다중비교 보정은 하지 않았고16개 뉴스 문서의 탐색적 결과다.

| 비교 대상 | TRUE58 PAIR 개선BPC | 95%구간 | 사전 문턱 |
|---|---:|---|---|
{chr(10).join(comparisons)}

작은 첫 규모에서는ID14와SHUFFLE 대비0.01BPC 문턱을 통과했다. 최대 규모에서 그 추가 이득은 줄어 문턱에 미달했다. PAIR의SINGLE 대비 추가 이득은 어느 규모에서도 사전문턱을 통과하지 않았다. 최대 규모에서는 구간도0을 포함한다. TOKEN2 대비 양성과 두 조건 결합의 추가 양성을 분리해야 한다.

## 사후 원인 분리

주 결과를 본 뒤, 조건 없이도 비슷한 개선이 나는지 추가 확인했다. 원래TRUE58 PAIR의beta/lambda를 그대로 사용했고 다시 보정하지 않았다. NO_CONDITION은 네 분기 카운트를 합쳐 과거 비트 조건을 제거한다. GLOBAL_PRIOR는 조건 전문가 대신 전체 문자 빈도P0를 쓴다. 둘 다같은HH과거 위치에만 적용한다. **이 표는 사후 진단이며 사전등록된 독립 성공으로 세지 않는다.**

| 실제 학습 글자 | TRUE58 PAIR | 조건 제거 | 전체 빈도P0 보정 |
|---|---:|---:|---:|
{chr(10).join(post)}

최대 규모에서 조건을 제거해도TOKEN2 대비 개선의 **{d['scales'][-1]['retained_gain_fraction']*100:.2f}%**가 남았다. 조건을 사용한 추가 개선은0.007713BPC, 사후 문서bootstrap구간[0.005075,0.010435]다. 조건 자체의 신호가0이라고 할 근거는 없지만 전체0.065534BPC를 조건 학습 효과로 귀속하면 과장이다.

더 단순한GLOBAL_PRIOR는 첫 세 규모에서TRUE58 PAIR보다 좋았다. 최대 규모에서는TRUE58 PAIR가0.005396BPC 좋았으나 사후구간[-0.005808,0.015019]은0을 포함한다. 다음 자연 검증에서는 이러한 보정 기준선을 처음부터 포함해야 한다. 이 표에 맞춰현재모델을재선택하지않았다.

최대 규모의 개선을 위치별로 분해하면 다음과 같다. 각 값의 분모는 전체16,735자이며 합계는0.065534다.

| 위치 | 글자 수 | 전체BPC 개선 기여 |
|---|---:|---:|
{chr(10).join(positions)}

이미 관측한 문맥·후속에서는손실이늘었고, 본문맥의못본후속및새문맥에서이득이났다. 미등록출력14자의기여는0.001456BPC로전체개선의작은부분이다. 이번에는미등록한글prior하나만으로설명되는개선은아니지만, 희소관측의확률보정이주요설명이다.

현재후보는전문가자체TRAIN손실로선택한다. 기준선에결합한뒤의최종오류감소로조건을직접선택하는절차는아니다. 이것은현재선택목표의정확한범위이며, 실패의유일한원인으로입증한것은아니다.

## 검증·비용·완료 상태

독립감사기는실험학습기를import하지않고 원문에서공통빈도와모든후보승자를재구축했다. {a['candidate_histogram_cells_recomputed']:,}개후보histogram셀, {a['probability_values_checked']:,}개CAL/TEST확률값을재계산했다. 최대확률차이{a['max_probability_error']:.3g}, 총bits차이{a['max_total_bits_error']:.3g}, Unicode전체확률합오차{a['max_full_unicode_mass_error']:.3g}로통과했다. 고정조건의shard합성, 코드북왕복, 문서별손실·bootstrap, 원문·모델잠금·보호파일해시도확인했다.

후보탐색은직전합성진단에서동일카운트를확인한범주형집계를NumPy bincount로계산했다. 이실행은packed커널속도실험이아니다. 최대학습규모의SINGLE+PAIR탐색은TRUE58 {last['models']['TRUE58_PAIR']['arm_fit_seconds']:.3f}초, JAMO15 {last['models']['JAMO15_PAIR']['arm_fit_seconds']:.3f}초였다. 후보수가다르므로이를58비트전체모델의추론속도로해석하지않는다. 저장된평가시간은공통상태재구성과여러모델의확률배열계산을포함하며모델별온라인지연은미측정이다.

| 과정 | 외부경과초 | peak WS MiB | peak commit MiB |
|---|---:|---:|---:|
{chr(10).join(resources)}

네실험child합{seconds:.3f}초. 원문준비512MiB, 나머지192MiB한도내완료했다. 보고서·상태직렬화·완료기록의metadata과정은별도WATCH에남긴다. 전력과Transformer비교는이번범위밖이다.

| 분야 | 이번 판정 |
|---|---|
| 자연문장 전체확률과 조건선택 구현 | 구현·독립감사완료 |
| 등록TOKEN2대비 예측 | 네규모에서제한적양성 |
| 단일조건보다 두조건결합의 추가효과 | 사전문턱미달 |
| 입력조건의 기여 | 사후작은신호, 대부분보정효과 |
| 58비트배치의 추가효과 | 규모·대조에따라다름, 안정적우위로채택하지않음 |
| 다음검증대상 | 단순보정대조를포함한실제오류감소기준의조건선택 |

이번묶음은완료한다. 코드·시험지·문턱을변경해현재결과를확대해석하지않는다. 다음작업은더단순한보정을처음부터대조군에넣고, 조건선택이그위에실질적인개선을더하는지확인하는질문으로좁힌다.

근거: [사전계약](D:/글림파일들/_glim_natural_pair_condition_20260909/CONTRACT.md), [분할출처](D:/글림파일들/_glim_natural_pair_condition_20260909/MANIFEST.json), [실측](D:/글림파일들/_glim_natural_pair_condition_20260909/RESULT.json), [독립감사](D:/글림파일들/_glim_natural_pair_condition_20260909/INDEPENDENT_AUDIT.json), [사후진단계약](D:/글림파일들/_glim_natural_pair_condition_20260909/POSTHOC_CONTRACT.md), [사후원인분리](D:/글림파일들/_glim_natural_pair_condition_20260909/POSTHOC_RESULT.json), [상태비용](D:/글림파일들/_glim_natural_pair_condition_20260909/STATE_COSTS.json).
'''
    report_path=ROOT/'GLIM_자연문장_결합조건_학습_CPU결과_2026-09-09.md'
    with report_path.open('x',encoding='utf8') as f:f.write(report)
    permanent=ROOT/'GLIM_새알고리즘_발명전_성공실패_영구감사_2026-08-27.md'
    section='## 19. 2026-09-09 추가 — 자연 문장의 결합 조건과 확률 보정'
    assert section not in permanent.read_text(encoding='utf8')
    with permanent.open('a',encoding='utf8') as f:f.write(f'''\n\n{section}

직전 실제문장 비교 제안에 대한 ㄱㄱ에 따라 새로운 뉴스50/10/16문서, TRAIN66,358/CAL17,966/TEST16,735자로 자연CPU진단을 완료했다. 이전selector및soft-rules입력과정확문서/문단중복을제거했고문서경계prefix4규모를사용했다. 문단EOS·비한글·미등록출력을포함한Unicode전체확률이며모델잠금뒤TEST를열었다.

두과거문자의조건을2분기SINGLE/4분기PAIR로학습하고실제글자쌍의카운트는보존한채희소문맥의backoff에조건분포를보탰다. TRUE58/JAMO15/ID14/SHUFFLE58이별도로조건과CAL사용량을배웠다. 기초TOKEN2도CAL에서beta4/16/64를비교했다. 출력비트를독립으로곱하거나기존suffix/quotient봉인후보를재실행하지않았다.

TRUE58 PAIR의TOKEN2대비전체BPC이득은0.039590/0.040062/0.051544/0.065534였다. 최대규모TOKEN2 5.181810→TRUE58 PAIR5.116276,95%문서구간[0.051850,0.086068]로등록대조양성. 그러나SINGLE대비추가0.002172구간[-0.000589,0.004421]은문턱미달이었다. 첫규모의ID/SHUFFLE대비양성을보존하지만최대규모58배치추가효과는문턱미달이다. 한분할·한학습순서이므로재현스케일법칙이아니다.

주결과후beta/lambda고정원인분리에서입력조건을없애도최대규모개선의88.23%가남았다. 조건사용추가0.007713은작은사후신호다. 전체빈도P0만보태는대조가첫세규모에서는더좋았고,최대규모TRUE58과의차이0.005396은구간이0을포함했다. 사후대조는주모델/TEST재선택에사용하지않았고확인적승리로세지않는다. 따라서자연양성은남기되대부분의이득을결합조건자체에귀속하지않는다.

독립감사27,356,400histogram셀·1,260,288확률값 재계산,최대확률차이3.33e-16/총bits차이4.47e-9/전체확률합오차2.22e-16. 원문·보호파일불변. 준비/학습/독립감사/원인분리child합{seconds:.3f}초,준비512MiB및나머지192MiB한도내. 판정LIMITED_SIGNAL. 다음질문은더단순한보정을처음부터대조군에포함하고조건선택이추가오류를줄이는가다.

권위기록: [자연 결합조건 결과](D:/글림파일들/GLIM_자연문장_결합조건_학습_CPU결과_2026-09-09.md), `_glim_natural_pair_condition_20260909/RESULT.json`, `INDEPENDENT_AUDIT.json`, `POSTHOC_RESULT.json`, `COMPLETION.json`.
''')
    artifacts={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in HERE.iterdir()
               if p.is_file() and not p.name.startswith('WATCH_05_') and p.name!='COMPLETION.json'}
    total=sum(v['bytes'] for v in artifacts.values());assert total<32*1024**2
    out=dict(status='COMPLETE_NATURAL_PAIR_CONDITION_DIAGNOSTIC',scientific='LIMITED_SIGNAL',
             primary_token2_gain_pass=True,pair_over_single_primary_gate=False,
             posthoc_generic_smoothing_explains_most_gain=True,protected_hashes_unchanged=True,
             experiment_child_seconds=seconds,metadata_watch_separate=True,
             report=str(report_path),report_sha256=sha(report_path),artifacts=artifacts,
             artifact_bytes_before_completion_excluding_active_metadata_watch=total,
             result_sha256=sha(HERE/'RESULT.json'),audit_sha256=sha(HERE/'INDEPENDENT_AUDIT.json'))
    write('COMPLETION.json',out)
    print(json.dumps({k:v for k,v in out.items() if k!='artifacts'},ensure_ascii=False))
    print(json.dumps(costdata,ensure_ascii=False))


if __name__=='__main__':main()
