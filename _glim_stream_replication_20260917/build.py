from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OLD=ROOT/'_glim_stream_learning_20260917'
def replace(s,a,b):
    assert a in s,a
    return s.replace(a,b)
PRECHECK='''    manifest=load('MANIFEST.json')
    assert sha(HERE/'MANIFEST.json')==start['manifest_sha256']
    assert sha(HERE/'CONTRACT.md')==manifest['contract_sha256']
    assert sha(HERE/'TEST.jsonl')==manifest['test_sha256']
    assert sha(HERE/'FIT.jsonl')==manifest['fit_sha256']
    oldids=set();oldtext=set()
    for p,h in manifest['prior_input_hashes'].items():
        assert sha(Path(p))==h
        for line in Path(p).read_text(encoding='utf8').splitlines():
            row=json.loads(line);oldids.add(row['document_id'])
            if row['text'].strip():oldtext.add(row['text'])
    for p,h in manifest['protected'].items():assert sha(Path(p))==h
    test=[json.loads(line) for line in (HERE/'TEST.jsonl').read_text(encoding='utf8').splitlines()]
    assert not {x['document_id'] for x in test}&oldids
    assert not {x['text'] for x in test if x['text'].strip()}&oldtext
    grouped=defaultdict(list)
    for row in test:grouped[row['document_id']].append(row['text'])
    assert list(grouped)==[d['id'] for d in manifest['test_documents']]
    for d in manifest['test_documents']:
        digest=hashlib.sha256()
        for txt in grouped[d['id']]:
            data=txt.encode('utf8');digest.update(struct.pack('<Q',len(data)));digest.update(data)
        assert digest.hexdigest()==d['content_sha256']
        assert int(hashlib.sha256(('stream-replication-98401:'+digest.hexdigest()).encode()).hexdigest(),16)%5==0
'''
for name in ['run.py','audit.py','watch.py','prepare.py']:
    assert not (HERE/name).exists()
    p=ROOT/'_glim_query_compatibility_20260915/prepare.py' if name=='prepare.py' else OLD/name
    s=p.read_text(encoding='utf8')
    if name=='prepare.py':
        s=s.replace('query-compatibility-98101:','stream-replication-98401:')
        s=replace(s,"    ids=set();paragraphs=set();prior={}","    inputs.append(ROOT/'_glim_query_compatibility_20260915/TEST.jsonl')\n    ids=set();paragraphs=set();prior={}")
        s=replace(s,"    manifest={'status':", "    protected.extend([ROOT/'_glim_stream_learning_20260917'/n for n in ['run.py','audit.py','CONTRACT.md','WARM_STATE.json']])\n    manifest={'status':")
    if name=='run.py':
        s=replace(s,"'contract':sha(HERE/'CONTRACT.md')", "'contract':sha(HERE/'CONTRACT.md'),'manifest_sha256':sha(HERE/'MANIFEST.json')")
        s=replace(s,"test=[r for r in rs if rank[r['document_id']]>=26]","test=[]")
        s=replace(s,"    dump('MODEL_LOCK.json',", "    assert sha(HERE/'WARM_STATE.json')==sha(ROOT/'_glim_stream_learning_20260917/WARM_STATE.json')\n    manifest=json.loads((HERE/'MANIFEST.json').read_text(encoding='utf8'))\n    assert sha(HERE/'TEST.jsonl')==manifest['test_sha256']\n    dump('MODEL_LOCK.json',")
        s=replace(s,"'evaluation_documents':ids[26:]","'evaluation_documents':[d['id'] for d in manifest['test_documents']]")
        s=replace(s,"    names=['BASE_LIVE'", "    test=[json.loads(line) for line in (HERE/'TEST.jsonl').read_text(encoding='utf8').splitlines()]\n    names=['BASE_LIVE'")
    if name=='audit.py':
        s=replace(s,'import hashlib,json,math,sys,copy,importlib.util','import hashlib,json,math,sys,copy,importlib.util,struct')
        s=replace(s,"    true=canonical();", PRECHECK+"    true=canonical();")
        s=replace(s,"and ids[26:]==lock['evaluation_documents']", "and [d['id'] for d in manifest['test_documents']]==lock['evaluation_documents']")
        s=replace(s,"stream([r for r in rows if rank[r['document_id']]>=26])",'stream(test)')
        s=replace(s,"    assert num==len(output)==result['evaluation_events']", "    assert num==len(output)==result['evaluation_events']==sum(len(r['text'])+1 for r in test)")
        s=replace(s,"    audit={'status':", "    assert sha(HERE/'WARM_STATE.json')==sha(ROOT/'_glim_stream_learning_20260917/WARM_STATE.json')\n    for p,h in manifest['protected'].items():assert sha(Path(p))==h\n    audit={'new_document_overlap':0,'new_paragraph_overlap':0,'warm_state_equal_original':True,'status':")
    (HERE/name).write_text(s,encoding='utf8')
print('CREATED')
