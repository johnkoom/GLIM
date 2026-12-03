import hashlib,json,struct,zipfile
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
def digest(s):return hashlib.sha256(s.encode('utf8')).hexdigest()
def main():
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    assert not (HERE/'MANIFEST.json').exists()
    fit=ROOT/'_glim_relation_replication_20260912/TRAIN.jsonl'
    assert sha(fit)=='76104c285640e6a8c7f8abf9bc3674cb78b1688f4f61acffe6a7cd2ae50cdcd5'
    inputs=[ROOT/'_glim_selection_check_20260908'/(n+'.jsonl') for n in ['A','B','C','A_V2','B_V2','C_V2']]
    for folder in ['_glim_natural_soft_rules_20260909','_glim_natural_pair_condition_20260909',
      '_glim_residual_condition_20260909','_glim_progress_gate_20260910','_glim_progress_relation_20260910','_glim_relation_replication_20260912']:
        inputs.extend(ROOT/folder/(n+'.jsonl') for n in ['TRAIN','CAL','TEST'])
    inputs.append(ROOT/'_glim_donor_agreement_20260914/TEST.jsonl')
    inputs.append(ROOT/'_glim_query_compatibility_20260915/TEST.jsonl')
    inputs.append(ROOT/'_glim_stream_replication_20260917/TEST.jsonl')
    inputs.append(ROOT/'_glim_learned_bit_routes_20260918/TEST.jsonl')
    ids=set();paragraphs=set();prior={}
    for p in inputs:
        prior[str(p)]=sha(p)
        for line in p.read_text(encoding='utf8').splitlines():
            r=json.loads(line);ids.add(r['document_id'])
            if r['text'].strip():paragraphs.add(digest(r['text']))
    source=Path('D:/COPURS_말뭉치/NIKL_NEWSPAPER_2025_v1.0.zip');member='NIKL_NEWSPAPER_2025_v1.0/NIRW2500000001.json'
    with zipfile.ZipFile(source) as z:raw=z.read(member)
    expected='9a1fb14a8c7d4e765c47b639ccc1610596eed3d805ef32f62090f437456506af'
    assert hashlib.sha256(raw).hexdigest()==expected
    obj=json.loads(raw);del raw
    selected=[];rows=[];taken=set();total=0
    for doc in obj['document']:
        if doc['id'] in ids:continue
        ps=doc['paragraph'];n=sum(len(p['form']) for p in ps)
        if not 0<n<=8192:continue
        ph={digest(p['form']) for p in ps if p['form'].strip()}
        if ph&paragraphs or ph&taken:continue
        h=hashlib.sha256()
        for p in ps:
            b=p['form'].encode('utf8');h.update(struct.pack('<Q',len(b)));h.update(b)
        dh=h.hexdigest()
        if int(digest('context-routes-98601:'+dh),16)%5:continue
        for p in ps:
            assert all(not 0xD800<=ord(c)<=0xDFFF for c in p['form'])
            rows.append({'document_id':doc['id'],'paragraph_id':p['id'],'text':p['form']})
        selected.append({'id':doc['id'],'content_sha256':dh});total+=n;taken|=ph
        if total>=16384:break
    assert 16384<=total<=24576
    (HERE/'FIT.jsonl').write_bytes(fit.read_bytes())
    (HERE/'TEST.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n' for r in rows),encoding='utf8')
    protected=[ROOT/'glim_encoder.py',ROOT/'GLIM_DEFAULT_GOAL.md',ROOT/'_glim_sharing_exception_20260913/run.py',ROOT/'_glim_sharing_exception_20260913/audit.py']
    protected.extend([ROOT/'_glim_stream_learning_20260917'/n for n in ['run.py','audit.py','CONTRACT.md','WARM_STATE.json']])
    protected.extend([ROOT/'_glim_learned_bit_routes_20260918'/n for n in ['run.py','audit.py','WARM_STATE.json']])
    manifest={'status':'PASS_NEW_TEST_DOCUMENTS','source':str(source),'member':member,'member_sha256':expected,
      'prior_input_hashes':prior,'protected':{str(p):sha(p) for p in protected},
      'contract_sha256':sha(HERE/'CONTRACT.md'),'prepare_sha256':sha(Path(__file__)),
      'excluded_documents':len(ids),'excluded_paragraphs':len(paragraphs),'test_documents':selected,
      'test_characters':total,'test_paragraphs':len(rows),'test_events':total+len(rows),
      'fit_sha256':sha(HERE/'FIT.jsonl'),'test_sha256':sha(HERE/'TEST.jsonl'),'old_document_overlap':0,'old_paragraph_overlap':0}
    (HERE/'MANIFEST.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in manifest.items() if k in ['status','excluded_documents','excluded_paragraphs','test_characters','test_paragraphs','test_events']},ensure_ascii=False))
if __name__=='__main__':main()
