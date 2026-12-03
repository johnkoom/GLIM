from pathlib import Path
import ast,json,time
H=Path(__file__).resolve().parent;t0=time.perf_counter()
assert not (H/'START.json').exists()
source=H.parent/'_glim_register_support_certificate_20261011'
for name in ('core.py','features.py','learner.py'):(H/name).write_bytes((source/name).read_bytes())
watch=(source/'watch.py').read_text(encoding='utf-8')
watch=watch.replace("'child_seconds':15,'total_seconds':20,'memory_bytes':128*1024**2", "'child_seconds':55,'total_seconds':60,'memory_bytes':256*1024**2")
watch=watch.replace("'log_bytes':1024**2,'artifact_bytes':8*1024**2", "'log_bytes':2*1024**2,'artifact_bytes':32*1024**2")
watch=watch.replace('time.perf_counter()-start>=20','time.perf_counter()-start>=60')
watch=watch.replace('time.perf_counter()-child_start>=15','time.perf_counter()-child_start>=55')
watch=watch.replace('child_seconds>15','child_seconds>55')
watch=watch.replace('time.perf_counter()-start>20','time.perf_counter()-start>60')
watch=watch.replace('128*1024**2','256*1024**2').replace('>1024**2','>2*1024**2').replace('>8*1024**2','>32*1024**2')
watch=watch.replace("'input_scope':'exposed synthetic component and fixed-parent support certificate'", "'input_scope':'exposed synthetic shared persistent response learning only'")
watch=watch.replace("inputs=[H.parent/'GLIM_DEFAULT_GOAL.md'", "inputs=[H.parent/'_glim_register_support_certificate_repair_20261011'/'NEXT_CONTRACT.md',H.parent/'_glim_register_support_certificate_repair_20261011'/'CLOSURE.json',H.parent/'GLIM_DEFAULT_GOAL.md'")
watch=watch.replace('for directory in (old,candidate):', "for directory in (old,candidate,H.parent/'_glim_register_support_certificate_repair_20261011'):")
watch=watch.replace("files=[p for p in H.iterdir()", "inputs.append(H.parent/'_glim_register_support_certificate_20261011'/'diagnostic.py')\nfiles=[p for p in H.iterdir()")
watch=watch.replace("value={'status'", "prep=json.loads((H/'PREPARATION.json').read_text(encoding='utf-8'))\ncumulative=prep['seconds_executable_preparation']+time.perf_counter()-start\nif not reason and cumulative>60:reason='CUMULATIVE_TIME_LIMIT'\nvalue={'seconds_cumulative':cumulative,'status'")
(H/'watch.py').write_text(watch,encoding='utf-8')
for name in ('response.py','diagnostic.py','watch.py'):ast.parse((H/name).read_text(encoding='utf-8'))
with (H/'PREPARATION.json').open('x',encoding='utf-8') as file:
    json.dump({'source_copies':3,'static_ast_parses':3,'seconds_executable_preparation':time.perf_counter()-t0,
               'source_writing_seconds':None,'fits':0},file,indent=2)
print('Prepared source and bounded governor; worker not executed.')
