from pathlib import Path
import ast,json
H=Path(__file__).resolve().parent
previous=H.parent/'_glim_register_support_certificate_20261011'
assert not (H/'START.json').exists()
old=json.loads((previous/'WATCH.json').read_text(encoding='utf-8'))
assert old['reason']=='IMPLEMENTATION_MISMATCH' and old['seconds_total']<5
for name in ('bank.py','core.py','features.py','learner.py'):
    (H/name).write_bytes((previous/name).read_bytes())
source=(previous/'diagnostic.py').read_text(encoding='utf-8')
setup=source.split("audit={'count_exact'")[0]
certificate=source[source.index('\nimport itertools\n'):]
certificate=certificate.replace("'EOS':EOS,'HM':.9", "'EOS':EOS,'HM':.9,'TAIL':1/588,'PRIOR':1/19")
certificate=certificate.replace("'component_credit_calls':4,'component_count_refits':4", "'component_credit_calls':4,'component_count_refits':4,'this_attempt_credit_calls':0,'this_attempt_refits':0")
inherited="\naudit=read(ROOT/'_glim_register_support_certificate_20261011'/'COMPONENT_AUDIT.json')\n"
inherited+="audit.pop('matched_JAMO_probability_error',None)\naudit['matched_JAMO_tested_this_bundle']=False\n"
(H/'diagnostic.py').write_text(setup+inherited+certificate,encoding='utf-8')
watch=(previous/'watch.py').read_text(encoding='utf-8')
watch=watch.replace("inputs=[H.parent/'GLIM_DEFAULT_GOAL.md'", "inputs=[H.parent/'_glim_register_support_certificate_20261011'/'WATCH.json',H.parent/'_glim_register_support_certificate_20261011'/'COMPONENT_AUDIT.json',H.parent/'_glim_register_support_certificate_20261011'/'diagnostic.py',H.parent/'_glim_register_support_certificate_20261011'/'CONTRACT.md',H.parent/'_glim_register_support_certificate_20261011'/'PROOF.md',H.parent/'GLIM_DEFAULT_GOAL.md'")
watch=watch.replace("'child_seconds':15,'total_seconds':20", "'child_seconds':10,'total_seconds':15")
watch=watch.replace('time.perf_counter()-start>=20','time.perf_counter()-start>=15')
watch=watch.replace('time.perf_counter()-child_start>=15','time.perf_counter()-child_start>=10')
watch=watch.replace('child_seconds>15','child_seconds>10')
watch=watch.replace('time.perf_counter()-start>20','time.perf_counter()-start>15')
watch=watch.replace("value={'status'", "previous=json.loads((H.parent/'_glim_register_support_certificate_20261011'/'WATCH.json').read_text(encoding='utf-8'))\ncumulative=previous['seconds_total']+time.perf_counter()-start\ncombined_bytes=sum(p.stat().st_size for folder in (H,H.parent/'_glim_register_support_certificate_20261011') for p in folder.rglob('*') if p.is_file())\nif not reason and cumulative>20:reason='CUMULATIVE_TIME_LIMIT'\nif not reason and combined_bytes>8*1024**2:reason='CUMULATIVE_ARTIFACT_LIMIT'\nvalue={'seconds_cumulative':cumulative,'combined_artifact_bytes_before_watch':combined_bytes,'status'")
(H/'watch.py').write_text(watch,encoding='utf-8')
print('Prepared constant-only repair; no worker execution.')
