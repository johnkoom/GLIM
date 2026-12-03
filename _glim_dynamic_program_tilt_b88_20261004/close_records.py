import hashlib,json,datetime
from pathlib import Path
R=Path(__file__).resolve().parent.parent
def load(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')

for directory,report,review in [
    ('_glim_bit_relation_credit_b87_20261004','GLIM_비트조건_관계호출_B87_CPU결과_2026-10-04.md','GLIM_B87_비트조건호출_레드팀_2026-10-04.md'),
    ('_glim_dynamic_program_tilt_b88_20261004','GLIM_동적어절_부모보존_B88_부품결과_2026-10-04.md',None)]:
    h=R/directory
    assert not (h/'CLOSURE.json').exists(), 'Do not rewrite a closed manifest'
    for item in load(h/'LOCK.json')['files']:assert sha(item['path'])==item['sha256'],item['path']
    if (h/'AUDIT_PATCH_LOCK.json').exists():
        for item in load(h/'AUDIT_PATCH_LOCK.json')['files']:assert sha(item['path'])==item['sha256']
    assert load(h/'AUDIT.json')['status']=='PASS'
    result=load(h/'RESULT.json');w=[load(p) for p in sorted(h.glob('WATCH_*.json')) if '_START' not in p.name]
    assert all(x['exit_code']==0 and not x['stopped_for'] for x in w)
    total=sum(x['seconds'] for x in w);budget=120 if 'b87' in directory else 15
    peak=max(max(x['peak_working_set_bytes'],x['max_sampled_private_bytes'],x['peak_pagefile_bytes']) for x in w)
    assert total<budget and peak<(512 if 'b87' in directory else 128)*1024**2
    if 'b87' in directory:
        for item in load(R/'_glim_relative_rules_b86r_20261004'/'CLOSURE.json')['artifacts']:
            assert sha(item['path'])==item['sha256'],item['path']
        assert sha(h/'MODEL.json')==load(h/'TRAIN_FREEZE.json')['MODEL_sha256']
    artifacts=sorted(p for p in h.iterdir() if p.is_file())+[R/report]+([R/review] if review else [])
    assert all(p.is_file() for p in artifacts)
    save(h/'CLOSURE.json',dict(status='CLOSED_'+result['status'],goal_still_active=True,
        stage2_percent=83,later_stages_zero_waiting=True,goal_percent=0,
        same_single_redteam_final_review_complete=True,all_attempts_seconds=total,
        budget_seconds=budget,peak_memory_bytes=peak,attempts=len(w),failures=0,
        no_new_natural_fit_after_evaluation=True,
        natural_parent_API_connected=False if 'b88' in directory else None,
        scoped_component_only='b88' in directory,
        artifacts=[dict(path=str(p),sha256=sha(p)) for p in artifacts]))
    print('CLOSED',directory,total,peak)

latest='''**2026-10-04 B88 현재 기록:** [동적 전체 어절 프로그램 tilt 부품](GLIM_동적어절_부모보존_B88_부품결과_2026-10-04.md)은 강한 부모 R의 관측 word 사건을 history별 native field 프로그램 출력 X에 정확 finite-support tilt하는 연결을 구현했다. 중복 word는 θ합/R질량1회, rest+word logsumexp, 실제 gradient·θ0복귀·Unicode21jointatom 검산 PASS; 잘못된 boundary 점확률의 주변질량 대체는 normalization오차.077788반례. 부모/프로그램고정 NLL은 covariance Hessian으로convex(positive ridge strict), 자연 선택까지 보증하지 않음. 프로그램/위치제공·finite3fixture이며 자동역할/규칙학습/실제자연부모/GLIM소유권/총비용 아님. 동일레드팀최종검토 완료. WATCH2/.311577초15이내/peak17305600B128MiB. 다음은 가상word를 실제강한부모에서 읽고 모든boundary를 합하는 API설계·구현검사;정답archive나어절별부모혼합으로대체금지. prefix공유는동일h/동일virtualprefix에한정. B85~B87약한geometric배경과B77강한부모의분할차이를인과효과로단정하지않음. 순차①100%,②83%(5/6)체크리스트·③~⑥0대기·목표0·원래goal활성.

**2026-10-04 B87 현재 기록:** [비트조건 관계 호출](GLIM_비트조건_관계호출_B87_CPU결과_2026-10-04.md)은 B85단어role맵 대신 FITwholeword잔여로source/context첫끝bit조건을선택하고129action odds를학습했다. FIT활성8270/8345,모든arm같은fallback/분모. TRUEPAIR HIDDEN+8.789413/EVAL+102.164326bit vsSOURCE_EXACT이나 HIDDEN동일조건additive+13.721427/JAMO_SOURCE+13.856810,최강대조문서CI둘다0포함으로 NO_GAIN_IN_NATIVE_RULE_ROUTING_SCOPE. 새입력either층도공동추가우위없음. actualgradient·정규화·별도matrix후보점수·frozenreplay0·전체word/경계loss/CI AUDIT PASS. 같은레드팀최종검토 완료;역할위치는제공됐고조건만학습,routermembership0≠옛dictionary실행비용전부삭제 정정. WATCH3/93.370060초120이내/peak305471488B512MiB. 고정shortlist/대용선택점수/두어절/geometricNONE+literal128 연결범위종료;bit/seed/ridge반복없음. 이후 강한부모를보존하면서동적programword생성과실제관측Credit를연결하는B88부품으로이행,자연전이성공아님. 원본LOCK·B86Rclosure불변. ①100%,②83%(5/6)체크리스트·③~⑥0대기·목표0·goal활성.

'''
for n in ['GLIM_관계발견에서_Transformer비교까지_순차로드맵_2026-09-28.md','GLIM_단계2_레드팀_운영갱신_2026-10-04.md']:
    p=R/n;old=p.read_text('utf-8');assert '**2026-10-04 B88 현재 기록:**' not in old
    p.write_text(latest+old,encoding='utf-8')
notes=Path(r'C:\Users\kenlu\.codex\memories\extensions\ad_hoc\notes');notes.mkdir(parents=True,exist_ok=True)
stamp=datetime.datetime.now().strftime('%Y-%m-%dT%H-%M-%S')
(notes/(stamp+'-glim-b87-close-b88-word-tilt-component.md')).write_text('''# GLIM B87 closure / B88 dynamic wholeword tilt

User authorized important automatic memory notes. Workspace D:\\글림파일들. Goal unchanged/active; stage1 100%, stage2 83%(5/6) checklist only, stages3-6 zero waiting, ultimate0.

B87 _glim_bit_relation_credit_b87_20261004 RESULT NO_GAIN_IN_NATIVE_RULE_ROUTING_SCOPE, final AUDIT PASS, same one redteam final review complete. TRUEPAIR HIDDEN+8.789413/EVAL+102.164326bit vs sourceexact; same-pair additive HIDDEN+13.721427, both strongest-doc CIs include0. Native predicate learning is not semantic role discovery. Router membership0 is not removal of all old dictionary execution: input_state still calls basis.sources. Watch3 total93.370060sec120/peak305471488B512MiB. Frozen branch closed; no seed/bit/ridge tuning. Reports and CLOSURE preserve all hashes.

B88 _glim_dynamic_program_tilt_b88_20261004 PASS_DYNAMIC_WORD_TILT_COMPONENT and AUDIT PASS. Generic finite-support OBSERVED wholeword exponential tilt over dynamic native program outputs; duplicate output theta sums, R(word marginal) counted once, rest+word logsumexp. For fixed normalized parent/program features NLL Hessian covariance+ridgeI is convex, unlike latent B86 mixture. 3 finite fixtures/provided5programs/21joint atoms, NOT natural learning or ownership. GradientFD1.50e-11/normalization2.22e-16/theta0return1.39e-17 (not bitexact). No real natural parent API or program learner yet. Watch2 .311577sec15/peak17305600B128MiB; same redteam final review complete. Reports and CLOSURE saved.

Next needed connection: query virtual word x from the strong B71/B77 autoregressive parent at original h, sum ALL whitespace/EOS terminal mass. Actual target path archive does not supply that marginal; preserve per-character parent mixture, not mixture of complete word probabilities. Prefix sharing only same h/same virtual prefix. B85-B87 geometric unigram NONE+literal128 differs from stronger B77 base+COPY, but splits/training information differ so old BPC difference is not causal model-quality evidence. No new natural execution contract yet. Keep COPY-output identical tilt as strong future control, separate actual new-word hit benefit from merely suppressing false generated outputs. Passive automata/register families remain sealed.
''',encoding='utf-8')
print('ROADMAP_UPDATED_AND_MEMORY_NOTE_SAVED')
