from pathlib import Path
import json,hashlib,datetime
H=Path(__file__).resolve().parent;R=H.parent
def load(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert not (H/'CLOSURE.json').exists()
for e in load(H/'LOCK.json')['files']:assert sha(e['path'])==e['sha256'],e['path']
for e in load(R/'_glim_dynamic_program_tilt_b88_20261004'/'CLOSURE.json')['artifacts']:assert sha(e['path'])==e['sha256'],e['path']
for n,digest in load(R/'_glim_binding_partition_b77_20261004'/'TRAIN_FREEZE.json')['files'].items():assert sha(R/'_glim_binding_partition_b77_20261004'/n)==digest,n
result=load(H/'RESULT.json');audit=load(H/'AUDIT.json');freeze=load(H/'QUERY_FREEZE.json')
assert result['status']=='PASS_VIRTUAL_WORD_PARENT_INTERFACE' and audit['status']=='PASS'
assert sha(H/'PARENTS.pkl')==freeze['PARENTS_sha256'] and sha(H/'PROBES.json')==freeze['PROBES_sha256']
w=[load(p) for p in sorted(H.glob('WATCH_*.json')) if '_START' not in p.name]
assert len(w)==2 and all(x['exit_code']==0 and not x['stopped_for'] for x in w)
seconds=sum(x['seconds'] for x in w);peak=max(max(x['peak_working_set_bytes'],x['max_sampled_private_bytes'],x['peak_pagefile_bytes']) for x in w)
assert seconds<120 and peak<512*1024**2
report=R/'GLIM_가상어절_강한부모조회_B89_구현결과_2026-10-04.md';review=R/'GLIM_B89_가상부모조회_레드팀_2026-10-04.md'
artifacts=sorted(p for p in H.iterdir() if p.is_file())+[report,review]
closure=dict(status='CLOSED_PASS_VIRTUAL_WORD_PARENT_INTERFACE',goal_still_active=True,stage2_percent=83,
    later_stages_zero_waiting=True,goal_percent=0,same_single_redteam_final_review_complete=True,
    all_attempts_seconds=seconds,budget_seconds=120,peak_memory_bytes=peak,attempts=2,failures=0,
    original_B71_B77_B88_inputs_unchanged=True,parent_count_reconstruction_only=True,
    new_natural_program_or_theta_fits=0,EVAL_or_protected_content_parsed=False,
    actual_parent_query_component=True,natural_quality_or_total_cost_win=False,
    artifacts=[dict(path=str(p),sha256=sha(p)) for p in artifacts])
(H/'CLOSURE.json').write_text(json.dumps(closure,ensure_ascii=False,indent=2),encoding='utf-8')
prefix='''**2026-10-04 B89 현재 기록:** [가상 전체어절 강한부모조회](GLIM_가상어절_강한부모조회_B89_구현결과_2026-10-04.md)는 동결B71/B77의 동일TRAIN13×2 count를 string/tuple주소로복원(U/c1/c2직접,u/RECENTprofile+원문경로)하고actualwholeword+30boundaryAPI를구현했다. TRAIN44734scalar오차0/10382chunklogprob최대1.14e−13. rawtrimhistory≠strictCOPYhistory·fifthglyphactive·문자별부모혼합vs어절혼합반례검사. 고정32start(2doc26source)×OOF/CHAR_MIX,314virtualword/9420boundaryatom을독립regex/Counter/sortednumeric조회로대조AUDIT PASS,bulk/perword차0,actualRtilt/FD PASS. 같은레드팀최종검토완료. WATCH2/4.934083초120이내/peak203776000B512MiB. EVAL/보호자료/newcorpus/GPU/외부teacher없음,새program/θfit0. Prefix공유scalar10110→9986(약1.23%)은총비용우위아님. 옛숫자codec사전복구·긴wordunderflow/X≈1rest일반해결·자연전이성공으로확대금지. [다음B90후보](GLIM_동적어절_자연프로그램학습_B90_후보설계_2026-10-04.md)는FIT관측으로nativewordprogram을발견/학습하고같은strongR/COPYtilt보다실제비복사·새값출력추가전이를판별하는설계,아직자연미실행. 순차①100%,②83%(5/6)체크리스트·③~⑥0대기·목표0·원래goal활성.

'''
for name in ['GLIM_관계발견에서_Transformer비교까지_순차로드맵_2026-09-28.md','GLIM_단계2_레드팀_운영갱신_2026-10-04.md']:
    p=R/name;old=p.read_text('utf-8');assert not old.startswith('**2026-10-04 B89 현재 기록:**');p.write_text(prefix+old,encoding='utf-8')
notes=Path(r'C:\Users\kenlu\.codex\memories\extensions\ad_hoc\notes');notes.mkdir(parents=True,exist_ok=True)
stamp=datetime.datetime.now().strftime('%Y-%m-%dT%H-%M-%S')
(notes/(stamp+'-glim-b89-real-parent-query.md')).write_text('''# GLIM B89 real strong parent word query

User authorized important automatic notes. D:\\글림파일들, original goal active, stage1 100/stage2 83%(5/6) checklist/stages3-6 zero waiting/ultimate0.

_glim_virtual_word_parent_b89_20261004 RESULT PASS_VIRTUAL_WORD_PARENT_INTERFACE, AUDIT PASS, same existing redteam final review complete. Only B71/B77 TRAIN26 archives and fixed13doc two-parent counts used; no rawFIT106/EVAL/protected content/newcorpus/GPU/teacher. Original integer word/prefix dictionaries were not saved: rebuilt SAME frozen counts with string/tuple addresses. U/c1/c2 archive direct equality; u/RECENT count profiles+all-real-path replay, NOT old numeric codec recovered. Scalar44734 replay maxerror0,10382word+boundary lp max1.14e-13. Raw trim-Han history and strict wholeword COPY history differ (가나!); fifthglyph active before observation/inactive at followingboundary. OOF opposite13 or EACH-character mean of two13 parents, not wholeword path mean.

Virtual32past-only start positions (only2docs,26sources),5suppliedB88programs,OOF/CHAR_MIX modes,314wordqueries/9420boundaryatoms; independent regex/Counter/sortedvector lookup AUDIT PASS. Real marginal sums ALL29whitespace+EOS, then frozen COUNT_ROUTE COPY mixture handles missing/duplicate sources. Scalarcascade normalized and positive uniformEOS lowerbounds prove almost-sure finiteword termination. ActualR tilt/gradientFD9.23e-10, zero-logZ ~5.86e-16 (not bitexact). Parent/program naturallearning0. Prefixsharing acrosssameh only, scalar10110→9986 ~1.23%; not totalcost/speed/ownershipwin. Longwordunderflow or Xmass≈1 outside subtraction not generally solved. Watch2=4.934083sec120/peak203776000B512MiB. CLOSURE includes code/artifacts/report/redteam and allhashes preserved.

B90 draft GLIM_동적어절_자연프로그램학습_B90_후보설계_2026-10-04.md proposes discover distance/FIRST-LAST/full-field from→to word programs from FIT actualfollowups, share theta across source values, fit OBSERVED word convex centeredNLL on same strong parent, compare sameCOPY-output tilt. Need full contract before natural execution. Separate actual noncopy generated-word hits/newsource input layer from mere suppression of wrong generatedwords. Do not repeat B87 bit/seed/ridge knobs or revert to only B76 morphology opportunity audit. Bulk terminal-count aggregation is possible compiler helper, to validate against30direct boundaryqueries with allcosts; not new GLIM principle. No B90 natural fits/evaluation yet.
''',encoding='utf-8')
for e in closure['artifacts']:assert sha(e['path'])==e['sha256'],e['path']
print('B89 CLOSED',seconds,peak,'artifacts',len(artifacts))
print('ROADMAP_AND_MEMORY_UPDATED')
