from pathlib import Path
import ast
H=Path(__file__).resolve().parent
assert not (H/'POST_START.json').exists()
watch=(H/'watch.py').read_text(encoding='utf-8')
watch=watch.replace("H/'START.json'", "H/'POST_START.json'")
watch=watch.replace("H/'WATCH.json'", "H/'POST_WATCH.json'")
watch=watch.replace("H/'DIAGNOSTIC.log'", "H/'POST_DIAGNOSTIC.log'")
watch=watch.replace("H/'diagnostic.py'", "H/'post.py'")
watch=watch.replace("'child_seconds':55,'total_seconds':60", "'child_seconds':10,'total_seconds':15")
watch=watch.replace('time.perf_counter()-start>=60','time.perf_counter()-start>=15')
watch=watch.replace('time.perf_counter()-child_start>=55','time.perf_counter()-child_start>=10')
watch=watch.replace('child_seconds>55','child_seconds>10')
watch=watch.replace('time.perf_counter()-start>60','time.perf_counter()-start>15')
watch=watch.replace("cumulative=prep['seconds_executable_preparation']+time.perf_counter()-start", "main=json.loads((H/'WATCH.json').read_text(encoding='utf-8'))\ncumulative=main['seconds_total']+prep['seconds_executable_preparation']+time.perf_counter()-start")
(H/'post_watch.py').write_text(watch,encoding='utf-8')
ast.parse(watch);ast.parse((H/'post.py').read_text(encoding='utf-8'))
print('Prepared frozen follow-up only; no fit and no worker execution.')
