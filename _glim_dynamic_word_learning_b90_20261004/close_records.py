import core as c
import json,datetime
from pathlib import Path

c.verify();assert not (c.H/'CLOSURE.json').exists()
freeze=c.load(c.H/'TRAIN_FREEZE.json')
for name,digest in freeze['files'].items():assert c.sha(c.H/name)==digest
audit=c.load(c.H/'AUDIT.json');result=c.load(c.H/'RESULT.json');credit=c.load(c.H/'CREDIT_DIAGNOSTIC.json')
assert audit['status']=='PASS' and result['status']=='INCONCLUSIVE_TRANSFER_SAMPLE'
assert result['EVAL']['generated_noncopy_hits']==0 and credit['new_fits']==0
watch=[c.load(p) for p in c.H.glob('WATCH_*.json') if '_START' not in p.name]
assert len(watch)==3 and all(w['exit_code']==0 and not w['stopped_for'] for w in watch)
seconds=sum(w['seconds'] for w in watch);peak=max(max(w['peak_working_set_bytes'],w['max_sampled_private_bytes'],w['peak_pagefile_bytes']) for w in watch)
assert seconds<120 and peak<512*1024**2
report=c.ROOT/'GLIM_동적어절_자연프로그램학습_B90_CPU결과_2026-10-04.md'
review=c.ROOT/'GLIM_B90_동적어절_레드팀_2026-10-04.md'
artifacts=sorted(p for p in c.H.iterdir() if p.is_file())+[report,review]
closure={'status':'CLOSED_INCONCLUSIVE_TRANSFER_SAMPLE_WITH_NEGATIVE_FIXED_MODEL_INCREMENT','goal_active':True,'stage2_checklist_percent':83,'later_stages_zero_waiting':True,'goal_percent':0,'same_single_redteam_final_review_complete':True,'all_attempts_seconds':seconds,'budget_seconds':120,'peak_memory_bytes':peak,'attempts':3,'failures':0,'existing_parent_inputs_unchanged':True,'exposed_development_only':True,'natural_program_and_theta_fit_executed':True,'TRUE_programs':2,'noncopy_generated_EVAL_hits':0,'GLIM_owned_quality_total_cost_or_Transformer_claim':False,'artifacts':[{'path':str(p),'sha256':c.sha(p)} for p in artifacts]}
c.save('CLOSURE.json',closure)
prefix='''**2026-10-04 B90 현재 기록:** [동적 어절 자연 프로그램 학습](GLIM_동적어절_자연프로그램학습_B90_CPU결과_2026-10-04.md)은 고정 B71/B77 strong R에 TRAIN 발견 상수 field-program2개와 COPY 특징을 연결해 실제 word NLL을 학습했다. TRUE/TOKEN 각 raw75/지원2, 각 규칙2관측/2source/2doc/원 glyph1개. EVAL TRUE feature964활성/새 glyph378활성·18glyph·25doc에도 비복사 생성hit0으로 INCONCLUSIVE_TRANSFER_SAMPLE. TRUE REF대비+14.566065bit지만 COPY_TILT보다−.185961bit, 최강 대조 문서CI[−.464547,−.017262]. gap≤1.92e−12nat/전체19462record 독립 특징·문자열 발견·scalar gradient·원문 점수/CI·30boundary 집계표본 검산 AUDIT PASS/REF replay1.14e−13. θ양수 둘의 고정 COPY계수 대비 추가효과−.186376bit/음수성분0. WATCH3회28.246655초120/peak267034624B512MiB, 같은 레드팀 최종 검토 완료. 프로그램 shortlist는 빈도/지원, θ는 실제 우도; 문맥 정책/의미 역할/GLIM 고유품질/총비용 성공 아님. 상수치환 가지 종료, [B91 출력값 변수결속 후보](GLIM_출력값_변수결속_B91_후보설계_2026-10-04.md)는 두 번째 source가 가변 출력값을 공급하는 다른 질문이며 미실행. 이전 봉인/원본 불변. ①100%, ②83%(5/6)체크리스트, ③~⑥0대기, 목표0·원래goal활성.

'''
for name in ('GLIM_관계발견에서_Transformer비교까지_순차로드맵_2026-09-28.md','GLIM_단계2_레드팀_운영갱신_2026-10-04.md'):
    p=c.ROOT/name;old=p.read_text(encoding='utf8');assert not old.startswith('**2026-10-04 B90 현재 기록:**');p.write_text(prefix+old,encoding='utf8')
draft=c.ROOT/'GLIM_동적어절_자연프로그램학습_B90_후보설계_2026-10-04.md'
draft.write_text('**최신 상태: B90 자연 학습·평가·감사·동일 레드팀 검토 완료. [실제 결과](GLIM_동적어절_자연프로그램학습_B90_CPU결과_2026-10-04.md)를 우선한다. 아래는 실행 전 후보 원안이다.**\n\n'+draft.read_text(encoding='utf8'),encoding='utf8')
notes=Path(r'C:\Users\kenlu\.codex\memories\extensions\ad_hoc\notes');notes.mkdir(parents=True,exist_ok=True)
stamp=datetime.datetime.now().strftime('%Y-%m-%dT%H-%M-%S')
(notes/(stamp+'-glim-b90-natural-program-limit.md')).write_text('''# GLIM B90 natural word-program learning

User authorized important automatic notes. Workspace D:\\글림파일들. Original goal active, sequential stage1=100, stage2=83%(5/6) checklist, stages3-6=0 waiting, ultimate=0. 83% is not performance/success probability or only17% remaining difficulty.

B90 _glim_dynamic_word_learning_b90_20261004 actual natural TRAIN26/EVAL25 completed with fixed B71/B77 strong COUNT_ROUTE parent. TRAIN-only FIRST/LAST one complete field from->constant-to programs, support2observations/2sourcewords/2docs, max24, TRUE/TOKEN each raw75/eligible2. Actual selected distance indices3/4 (recent fourth/fifth) last-JUNG 에->의 and 의->에, each observed2times/mutableglyph1. Training program4noncopyhits, evaluation TRUE964featureactivations/newmutableglyph378activations18glyph25docs yet noncopygeneratedhit0/newsourcegeneratedhit0. Contract INCONCLUSIVE_TRANSFER_SAMPLE, simultaneously fixed predictor TRUE-COPY_TILT=-.185961bit, strongest doc CI[-.464547,-.017262]. REF gain+14.566065 vs COPY_TILT+14.752026, not program transfer success. Fixed TRUE COPY coefficients + two positive programtheta yields -.186376bit, negativeprogramtheta absent, no suppression gain. gap<=1.92e-12nat, audit all19462record features/independent string discovery/full scores/CI/scalar gradients/normalization, direct30boundary compiler probes PASS, REF replay1.14e-13. Natural sample insufficiency and negative fixed-model result are distinct; not solver failure or whole GLIM impossibility.

WATCH3 total28.246655sec120/peak267034624B512MiB, closed immutable artifacts/report/same single redteam review; no protected data/newcorpus/GPU/teacher. Strong parent terminal boundary compiler54857addresses generic; no GLIM-owned quality/total-cost/Transformer claim, SHUFFLE unmeasured. Source novelty differs mutableglyph novelty. Shortlist uses frequency/support; only fixed-feature theta learned by NLL, no discovered semantic roles/context-specific policy.

User asked why redteam still83. Operational interpretation: coarse6-item checklist masks component work; redteam mostly corrected bugs/claims, did not sufficiently broaden narrow hypothesis grammar. Existing redteam remains one, now explicitly also asked to challenge search space and give one different mechanism. Close current constant substitution branch without seed/ridge/support retuning. B91 candidate GLIM_출력값_변수결속_B91_후보설계_2026-10-04.md proposes second source provides variable output field(s), not new claim of field copy invention; inspect ancestry/B51 and actual natural output access before implementation. Not yet executed; full contract needed. Existing closures/forbidden scopes unchanged.
''',encoding='utf8')
for e in closure['artifacts']:assert c.sha(e['path'])==e['sha256']
print('B90 CLOSED',len(artifacts),'artifacts',seconds,'seconds',peak,'bytes; ROADMAP/MEMORY UPDATED')
