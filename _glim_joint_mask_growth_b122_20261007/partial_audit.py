"""Verify immutable inputs and partial binaries only, without corpus interpretation."""
import hashlib,json,struct,time
from pathlib import Path
H=Path(__file__).resolve().parent
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
start=time.perf_counter()
assert not (H/'PARTIAL_AUDIT.json').exists()
for lock in ('LOCK.json','PARTIAL_LOCK.json'):
    for row in load(H/lock)['files']:assert sha(row['path'])==row['sha256'],row['path']
w=load(H/'WATCH_01_run.json');s=load(H/'WATCH_01_run_START.json')
assert w['stopped_for']=='TIME_LIMIT' and w['seconds']>=30 and s['seconds_limit']==30
missing=['MODEL.json','MODEL_FREEZE.json','BIRTHS.json','CONFIRMATION.json','ALGORITHM_COST.json','PREDICTIONS.npz','DENSE_CHECKS.npz','RESULT.json','AUDIT.json']
assert all(not (H/p).exists() for p in missing)
width={'TRUE':116,'SHUFFLE':116,'JAMO':30,'TOKEN':28};files=[]
for p in sorted(H.glob('*_PREDICATE.bin')):
    data=p.read_bytes();magic,bits,n=struct.unpack('<4sHH',data[:8]);kind=p.stem.split('_')[1]
    assert magic==b'B122' and bits==width[kind] and n in (0,1) and len(data)==8+32*n
    clauses=[]
    for i in range(n):
        mask=int.from_bytes(data[8+32*i:24+32*i],'little');value=int.from_bytes(data[24+32*i:40+32*i],'little')
        assert 0<mask<2**bits and value&~mask==0 and mask.bit_count()<=2
        clauses.append({'mask':mask,'value':value,'literals':mask.bit_count()})
    files.append({'file':p.name,'bytes':len(data),'source_bits':bits,'clauses':clauses,'sha256':sha(p),
        'file_mtime_minus_watch_start_seconds':(p.stat().st_mtime_ns-(H/'WATCH_01_run_START.json').stat().st_mtime_ns)/1e9})
out={'status':'PASS_PARTIAL_ARTIFACT_INTEGRITY_ONLY','scientific_status':'INCONCLUSIVE','reason':'SEARCH_CAP',
    'complete_model_or_predictions_exist':False,'quality_failure_measured':False,'partial_binaries':files,
    'missing_expected_outputs':missing,'original_locked_files':len(load(H/'LOCK.json')['files']),
    'natural_records_or_probabilities_recomputed':False,'learner_core_imported':False,'seconds_internal':time.perf_counter()-start}
(H/'PARTIAL_AUDIT.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps(out))
