"""Write completed evidence and state accounting without new model selection."""
import hashlib
import json
import sys
from pathlib import Path
import base as b
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent


def read(n):return json.loads((HERE/n).read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(n,v):
    data=json.dumps(v,ensure_ascii=False,separators=(',',':')).encode('utf8')
    with (HERE/n).open('xb') as f:f.write(data)
    return len(data)
def deep(o,seen=None):
    if seen is None:seen=set()
    if id(o) in seen:return 0
    seen.add(id(o));size=sys.getsizeof(o)
    if isinstance(o,dict):size+=sum(deep(k,seen)+deep(v,seen) for k,v in o.items())
    elif isinstance(o,(list,tuple)):size+=sum(deep(v,seen) for v in o)
    return size


def main():
    result,lock,audit,start,manifest=[read(n) for n in ('RESULT.json','MODEL_LOCK.json','INDEPENDENT_AUDIT.json','START.json','MANIFEST.json')]
    assert audit['status']=='PASS'
    for p,digest in start['protected'].items():assert sha(Path(p))==digest
    for n,digest in start['code'].items():assert sha(HERE/n)==digest
    assert sha(HERE/'MODEL_LOCK.json')==result['model_lock_sha256']
    state=lock['scales']['65536'];common=read('COMMON_COUNTS.json')['65536']
    shared=dict(counts=common,config=state['final_baseline']['config'],weak_config=state['final_baseline']['weak_config'],
                unicode_outputs=b.U,eos=b.EOS,prior_hangul_mass=.5,prior_strength=8,class_strength=32,prev_strength=16,branch_strength=32)
    shared_bytes=write('DEPLOY_COMMON.json',shared);costs={}
    with b.np.load(HERE/'CODEBOOKS.npz') as z:
        for arm in lock['columns']:
            with (HERE/(arm+'_CODEBOOK.bin')).open('xb') as f:f.write(z[arm].tobytes())
        for name,m in state['models'].items():
            model={k:m[k] for k in ('mode','indices','bits','counts','totals','eta','arm')}
            size=write('DEPLOY_'+name+'.json',model)
            costs[name]=dict(additional_model_bytes=size,codebook_bytes=z[m['arm']].nbytes,
                             total_with_shared_bytes=shared_bytes+size+z[m['arm']].nbytes,model_python_graph_bytes=deep(model))
    ev,_,_=b.events(b.rows(HERE/'TRAIN.jsonl'));base=b.Base(ev)
    costrecord=dict(common_state_bytes=shared_bytes,common_count_python_graph_bytes=deep(base.__dict__),
                    full_training_event_array_bytes=ev.nbytes,models=costs,
                    note='code/runtime, OOF fold states and search temporaries are separate; not an equal-quality efficiency result')
    write('STATE_COSTS.json',costrecord)
    traces=[read(f'WATCH_{i:02d}_{name}.json') for i,name in ((1,'prepare'),(2,'run'),(3,'audit'))]
    seconds=sum(t['seconds'] for t in traces)
    assert seconds<360 and all(t['exit_code']==0 and t['stopped_for'] is None for t in traces)
    assert all(max(t['peak_working_set_bytes'],t['peak_pagefile_bytes'])<=(512 if i==0 else 192)*1024**2 for i,t in enumerate(traces))
    learning=[];objective=[];settings=[]
    for row in result['scales']:
        sc=row['scores'];st=lock['scales'][str(row['target'])];cfg=st['final_baseline']['config']
        learning.append(f"| {row['actual_train_chars']:,} | {sc['TOKEN2']['bpc']:.6f} | {sc['STRONG']['bpc']:.6f} | {sc['TRUE58_RESIDUAL_PAIR']['bpc']:.6f} | {row['comparisons']['STRONG']['gain_bpc']:.6f} |")
        objective.append(f"| {row['actual_train_chars']:,} | {sc['TRUE58_RESIDUAL_SINGLE']['bpc']:.6f} | {sc['TRUE58_RESIDUAL_PAIR']['bpc']:.6f} | {sc['TRUE58_EXPERT_PAIR']['bpc']:.6f} |")
        settings.append(f"| {row['actual_train_chars']:,} | {cfg['beta']} | {cfg['kind']} | {cfg['rho']} | {st['models']['TRUE58_RESIDUAL_PAIR']['eta']} |")
    last=result['scales'][-1];cmp=[];finalscores=[]
    for name,rec in last['comparisons'].items():
        lo,hi=rec['ci95'];cmp.append(f"| {name} | {rec['gain_bpc']:+.6f} | [{lo:+.6f}, {hi:+.6f}] | {'PASS' if rec['pass_gate'] else '사전 문턱 미달'} |")
    for name in result['names']:
        finalscores.append(f"| {name} | {last['scores'][name]['bpc']:.6f} |")
    data=[]
    for split,rec in manifest['splits'].items():data.append(f"| {split} | {len(rec['documents'])} | {rec['paragraphs']} | {rec['raw_scalars']:,} |")
    resources=[]
    for label,t in zip(('원문 준비','교차검증·학습·보정·시험','독립 감사'),traces):
        resources.append(f"| {label} | {t['seconds']:.3f} | {t['peak_working_set_bytes']/1024**2:.3f} | {t['peak_pagefile_bytes']/1024**2:.3f} |")
    report=f'''# 보정 기준선 위의 실제 오류 조건 선택: 작은 양성, 선택 목적의 추가 효과는 제한적

2026-09-09. CPU 실행과 독립 감사 완료. **일반 확률 보정을 기준선에 포함해도 작은 추가 개선은 남았다. 그러나 실제 최종 오류로 조건을 고르는 방식이 전문가 자체의 오류로 고르는 방식보다 안정적으로 낫지는 않았다. 두 조건의 추가 효과도 작았다.**

## 바꾼 학습 절차

이전 실험에서 상당한 이득이 단순 보정에서 나왔다. 이번에는 전체 문자 빈도P0 또는 HH과거의 출력 빈도PHH를 보태는33개 설정 중 별도 자료에서 고른 STRONG을 처음부터 비교군으로 포함했다. TOKEN2는 보정 전의 참고 모델이다.

TRAIN 문서를 순서대로 두 fold에 나누고, 한쪽 문서는 다른 쪽에서 만든 빈도로만 예측했다. 이 교차검증의 실제 최종 확률 손실로 조건을 선택한다. 과거 두 한글의 조건 하나씩으로 만든4분기와, 하나의 조건만 쓰는2분기를 비교한다. 조건 언어와 완성 문자 빈도는 이전 부품과 같으며 출력 비트를 독립으로 곱하지 않는다.

TRUE58 EXPERT_PAIR는 같은 fold·후보·카운트를 사용하고 전문가 자체의 검증 손실로 선택한다. 두 선택 목적의 비교에 학습 데이터 차이가 섞이지 않도록 한 대조다. 이전의 in-sample 전문가 선택을 그대로 재실행한 것은 아니다.

발견 단계의 조건 사용량eta는1/4로 고정했다. 조건을 정한 뒤 전체TRAIN으로 빈도를 다시 배우고 CAL에서 최종 기준선 설정과eta를 선택했다. 학습 안에서 고른 임시 기준선과 최종CAL 기준선은 모두 기록했다. 기준선과 후보의 보정·선택 비용도 실행 시간에 포함한다.

## 새 문서와 평가

| 분할 | 문서 | 문단 | 원문 글자 |
|---|---:|---:|---:|
{chr(10).join(data)}

기존 selector, soft-rules, 직전 natural-pair에서 사용한 문서ID와 정확 비공백 문단을 제외했다. 새 분할 사이와 지정한 이전 자료 사이의 정확 중복은0이다. 유사 주제·문장이나 모든 과거 실행의 중복까지 제거한 것은 아니다.

전체 원문을 정규화 없이 평가했다. 원문BPC 분모는16,456자이며 EOS129개 비용은 별도다. '<'/'>'522자도 원문에 포함돼 있다. 과거 두 글자가 모두 한글인 적용 위치는{result['test_hh_raw_chars']:,}자다. 모든 모델·보정값을 잠근 뒤 TEST를 열었다.

네 규모가 같은13개 시험 문서를 사용한다. TRAIN 내부 두 fold는 후보 선택용이며, 네 규모의 독립 재현이나 두 번의 독립 최종 시험이 아니다. 이전 보고서와는 시험 문서가 달라 절대BPC를 직접 비교하면 안 된다.

## 실제 학습량과 추가 이득

| 학습 글자 | 참고TOKEN2 | 보정STRONG | TRUE58 실제오류 PAIR | STRONG 대비 개선 |
|---|---:|---:|---:|---:|
{chr(10).join(learning)}

네 규모에서 평균 개선은 모두 양수였다. 중간34,776자에서0.015969BPC,95%문서구간[0.011541,0.019943]로 사전0.01 문턱을 통과했다. 최대65,580자에서는0.007237BPC,구간[0.003999,0.010716]으로 양의 신호가 남지만 사전 효과 크기 문턱에 미달했다. 중간 양성을 마지막 문턱 실패로 지우지 않는다.

확대할수록 이득이 계속 커지지는 않았다. 다음 표처럼 기준선의 보정량과 후보 사용량도 규모에 따라 달라졌다. 이 경로를 모델 고유의 스케일 법칙이나 같은 계산비용의 기울기로 분리해서 주장하지 않는다.

| 학습 글자 | 최종beta | 보정분포 | 보정량rho | TRUE58 PAIR eta |
|---|---:|---|---:|---:|
{chr(10).join(settings)}

## 선택 목적과 조건 결합의 차이

| 학습 글자 | 실제오류 SINGLE | 실제오류 PAIR | 전문가오류 PAIR |
|---|---:|---:|---:|
{chr(10).join(objective)}

최소 규모에서 두 목적이 서로 다른 조건을 골랐지만 실제오류 선택은 조금 더 나빴다. 34,776자에서는 실제오류 선택이0.001568BPC 더 좋았다. 16,497자와65,580자에서는 두 목적이 같은 조건을 골라 최종 확률도 같았다. 따라서 선택 목적만 바꾸면 큰 개선이 생긴다는 설명을 이번 결과가 지지하지 않는다.

최대 규모의 실제오류 PAIR와SINGLE 차이는0.000029BPC다. 두 글자의 조건 결합이 단일 조건에 비해 자연 예측력을 크게 늘렸다고 해석할 수 없다. 이들 조건 전문가가 구분하는 가지 수는 각각4개와2개지만, 공통TOKEN2 장부까지4개 상태라는 뜻은 아니다.

## 최대 규모의 표현 대조

| 방식 | 전체 원문BPC |
|---|---:|
{chr(10).join(finalscores)}

TRUE58의 최대 규모 PAIR는 더 앞 글자의비트10과 직전 글자의비트15를 사용했다. SINGLE은 직전 글자의비트15다. 두 비트는 canonical58의 종성 필드 내부에 있다. 임의의 의미 역할을 발견한 것으로 해석하지 않는다.

자모와번호PAIR는 더 앞 글자의하위비트1과 직전 글자의하위비트0을 골랐다. 음절번호의초중성 기여는4의 배수여서 이 두 하위비트가 자모표현의종성 하위비트와 같다. 이번 선택에서는 같은 분할·카운트·확률을 만들어 두 점수가 일치했다. 모든ID학습과자모학습이일반적으로같다는뜻은아니다.

다음은 TRUE58 실제오류 PAIR의 개선량이다. 양수는TRUE58이 더 좋다는 뜻이다. 문서 단위bootstrap2,000회이며 다중비교 보정은 없다. 13개 뉴스 문서의 탐색적 구간이다.

| 비교 대상 | 개선BPC | 95%구간 | 등록 문턱 |
|---|---:|---|---|
{chr(10).join(cmp)}

이번 표본에서는 자모·번호의 점수가 조금 더 좋았다. 58비트만의 추가 우위를 이 결과로 채택하지 않는다. 전체 구조의 모든 가능성에 대한 결론으로 확대하지 않는다.

## 검증과 비용

독립 감사는 학습 모듈을 import하지 않고 원문Counter·다른 후보 집계·다른 확률 계산식으로 진행했다. TRAIN fold의 문서 누출0, 임시/최종 기준선33개 선택, 모든 표현의조건 승자, 전체TRAIN 재학습 카운트, CALeta, TEST확률·문서별손실·bootstrap을 재계산했다. 고정 조건 카운트의shard합성과 Unicode전체 정규화도 확인했다.

- 독립 후보 histogram 셀: {audit['candidate_histogram_cells_recomputed']:,}개.
- CAL/TEST 확률값: {audit['probability_values_checked']:,}개.
- 최대 확률차이: {audit['max_probability_error']:.3g}.
- 최대 총bits차이: {audit['max_total_bits_error']:.3g}.
- 전체 Unicode확률합 오차: {audit['max_full_unicode_mass_error']:.3g}.

공통 배포 상태는{shared_bytes:,}B다. TRUE58 PAIR의 공통상태+추가모델+실제uint64코드북은{costs['TRUE58_RESIDUAL_PAIR']['total_with_shared_bytes']:,}B다. 각 표현의 실행용 코드북은89,376B이며 가능한 최소형식으로 가정해 줄이지 않았다. 공통 빈도 객체 그래프는{costrecord['common_count_python_graph_bytes']:,}B이고, 입력·fold 복제·후보 배열·실행기는 별도다. 모델별 상태비용은STATE_COSTS.json에 있다. 같은 품질에서의 시간·저장 우위를 주장하는 실험은 아니다.

최대 규모의교차검증조건 탐색은TRUE58 {state['fit_seconds']['TRUE58']:.3f}초, JAMO15 {state['fit_seconds']['JAMO15']:.3f}초였다. TRUE58/SHUFFLE은2,025쌍, JAMO225쌍, ID196쌍을검사하므로탐색량도다르다. 이시간을전체LM생성속도로사용하지않는다.

| 과정 | 외부경과초 | peak WS MiB | peak commit MiB |
|---|---:|---:|---:|
{chr(10).join(resources)}

실험child합 **{seconds:.3f}초**, 준비512MiB/나머지192MiB 한도 안에서 완료했다. 보고서·상태 직렬화·완료기록의 metadata 과정은 별도WATCH다. 기존 목표·encoder·직전 결과·소스 해시는 불변이다. 전력 및Transformer비교는 이번 범위 밖이다.

## 이번에 남길 판단

| 분야 | 판정 |
|---|---|
| 더 강한 보정 기준선 | 처음부터 포함·별도 자료로 선택 완료 |
| 다른 문서의 실제 오류로 조건 선택 | 구현·독립 감사 완료 |
| 보정 위에 남는 조건 효과 | 작은 자연 양성, 중간 규모 문턱 통과 |
| 목적 변경 자체의 추가 효과 | 작거나 같은 조건 선택으로 귀결 |
| 두 조건이 단일 조건보다 주는 효과 | 이번 범위에서는 작음 |
| 확대 시 개선 지속성 | 이득이 계속 커지지는 않음 |

새로 구분한 것은 보정 효과를 걷어낸 후 남는 양성의 크기와 선택 목적의 영향이다. 이번 결과를 조건 수·학습량만 바꾸어 다시 큰 양성으로 포장하지 않는다. 후속 연구에서 표현 가능한 관계를 바꿀 경우, 현재의 단일/결합 조건과 강한 보정 기준선을 함께 남겨 추가 기여를 검사할 수 있다. 이 문서는 새로운 실행이나 계열 전체의 영구 금지를 선언하지 않는다.

근거: [사전 계약](D:/글림파일들/_glim_residual_condition_20260909/CONTRACT.md), [출처·분할](D:/글림파일들/_glim_residual_condition_20260909/MANIFEST.json), [모델 잠금](D:/글림파일들/_glim_residual_condition_20260909/MODEL_LOCK.json), [실측 결과](D:/글림파일들/_glim_residual_condition_20260909/RESULT.json), [독립 감사](D:/글림파일들/_glim_residual_condition_20260909/INDEPENDENT_AUDIT.json), [상태 비용](D:/글림파일들/_glim_residual_condition_20260909/STATE_COSTS.json).
'''
    path=ROOT/'GLIM_실제오류_조건선택_자연CPU결과_2026-09-09.md'
    with path.open('x',encoding='utf8') as f:f.write(report)
    permanent=ROOT/'GLIM_새알고리즘_발명전_성공실패_영구감사_2026-08-27.md'
    section='## 20. 2026-09-09 추가 — 강한 보정 위의 교차검증 실제 오류 조건 선택'
    assert section not in permanent.read_text(encoding='utf8')
    with permanent.open('a',encoding='utf8') as f:f.write(f'''\n\n{section}

직전 제안에 대한 ㄱㄱ로 새 뉴스 TRAIN57/CAL9/TEST13문서,65,580/16,524/16,456자를 사용했다. 지정한 기존 자연입력과 정확 문서·문단 중복을 제거했다. TRAIN을 문서 순서짝/홀2fold로 나누고 다른fold빈도로 평가해 실제 최종 확률오류가 작은 조건을 선택했다. 전체빈도P0/HH빈도PHH 보정33설정을 STRONG 기준선에 처음부터 포함했다. 조건 언어는 이전2분기SINGLE/4분기PAIR이며, 같은fold에서전문가자체오류로선택하는TRUE58 EXPERT_PAIR를대조했다. 전체TRAIN으로조건카운트를다시배우고CAL에서최종설정/eta를고른뒤TEST를열었다.

STRONG대비TRUE58 RESIDUAL_PAIR의개선은학습8,249/16,497/34,776/65,580자에서0.001579/0.005201/0.015969/0.007237BPC였다. 중간규모등록문턱통과는보존한다. 최대규모STRONG5.177382→TRUE58 5.170146,구간[0.003999,0.010716]로작은양성이나0.01효과문턱미달. 확대할수록이득이계속커지는증거는아니다.

최대규모PAIR와SINGLE차이는0.000029BPC,실제오류/전문가오류PAIR는같은조건·같은확률이었다. 34,776자에서는목적변경효과0.001568BPC,최소규모에서는조금나빴다. 자모/번호PAIR는5.166822로이표본에서조금좋았으며,선택한하위두종성비트분할이같아확률도일치했다. 목적변경이나2조건결합을큰성능돌파로귀속하지않는다.

학습모듈을import하지않는독립감사에서58,237,920후보histogram셀·1,462,428확률값을재계산했다. 최대확률차이1.11e-16/총bits차이3.35e-10/Unicode확률합오차4.44e-16. fold문서누출0,선택·재학습·CAL·TEST·bootstrap·shard합성·보호해시확인. 준비/주실행/독립감사child합{seconds:.3f}초,준비512MiB/나머지192MiB내완료. 판정LIMITED_SIGNAL이며한데이터분할의제한을유지한다.

권위기록: [실제 오류 조건 선택 결과](D:/글림파일들/GLIM_실제오류_조건선택_자연CPU결과_2026-09-09.md), `_glim_residual_condition_20260909/RESULT.json`, `MODEL_LOCK.json`, `INDEPENDENT_AUDIT.json`, `COMPLETION.json`.
''')
    artifacts={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in HERE.iterdir()
               if p.is_file() and not p.name.startswith('WATCH_04_') and p.name!='COMPLETION.json'}
    total=sum(v['bytes'] for v in artifacts.values());assert total<32*1024**2
    out=dict(status='COMPLETE_RESIDUAL_CONDITION_DIAGNOSTIC',scientific='LIMITED_SIGNAL',
             final_strong_gain_bpc=last['comparisons']['STRONG']['gain_bpc'],final_primary_gate=last['comparisons']['STRONG']['pass_gate'],
             final_objective_change_gain_bpc=last['comparisons']['TRUE58_EXPERT_PAIR']['gain_bpc'],
             experiment_child_seconds=seconds,metadata_watch_separate=True,protected_hashes_unchanged=True,
             report=str(path),report_sha256=sha(path),artifacts=artifacts,
             artifact_bytes_before_completion_excluding_active_metadata_watch=total,
             result_sha256=sha(HERE/'RESULT.json'),audit_sha256=sha(HERE/'INDEPENDENT_AUDIT.json'))
    write('COMPLETION.json',out)
    print(json.dumps({k:v for k,v in out.items() if k!='artifacts'},ensure_ascii=False))
    print(json.dumps(costrecord,ensure_ascii=False))


if __name__=='__main__':main()
