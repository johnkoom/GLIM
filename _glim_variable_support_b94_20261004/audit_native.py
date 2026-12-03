"""Zero variable groups still require canonical validity of all raw observations."""
import core as c
c.verify();start=c.time.perf_counter()
for e in c.load(c.H/'NATIVE_AUDIT_LOCK.json')['files']:assert c.sha(e['path'])==e['sha256'],e['path']
rows=c.load(c.H/'RAW_BOOK.json');records=c.load(c.B77/'TRAIN_RECORDS.json');lookup={(r['doc'],r['pos']):r for r in records};count=0;unique=set()
for e in rows:
    prog=e['descriptor']
    for event in e['events']:
        record=lookup[(event['doc'],event['pos'])]
        assert c.old.execute(record['sources'],prog)==c.old.reference_execute(record['sources'],prog)==event['target']
        unique.add((event['doc'],event['pos']));count+=1
c.verify();c.save('NATIVE_ALL_RAW_AUDIT.json',{'status':'PASS_CANONICAL_ALL_RAW_OBSERVATIONS','programs':len(rows),'program_events':count,'unique_raw_events':len(unique),'EVAL_or_fit_executed':False,'internal_seconds':c.time.perf_counter()-start})
print('CANONICAL AUDIT PASS',count,len(unique),flush=True)
