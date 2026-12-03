from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
s=(ROOT/'_glim_stream_replication_20260917/prepare.py').read_text(encoding='utf8')
s=s.replace('stream-replication-98401:','learned-routes-98501:')
needle='    ids=set();paragraphs=set();prior={}'
assert needle in s
s=s.replace(needle,"    inputs.append(ROOT/'_glim_stream_replication_20260917/TEST.jsonl')\n"+needle)
assert not (HERE/'prepare.py').exists()
(HERE/'prepare.py').write_text(s,encoding='utf8')
(HERE/'watch.py').write_bytes((ROOT/'_glim_stream_replication_20260917/watch.py').read_bytes())
print('PREPARED_SCRIPTS')
