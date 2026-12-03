import core as c
c.verify();start=c.time.perf_counter();records=c.load(c.B77/'TRAIN_RECORDS.json')
programs,discovery,book=c.capture_discovery(records);rows=c.serial_book(book)
c.save('RAW_BOOK.json',rows);c.save('DISCOVERY_REPLAY.json',discovery);c.save('PROGRAM_REPLAY.json',programs)
assert programs==c.load(c.B91/'PROGRAMS.json') and discovery==c.load(c.B91/'DISCOVERY.json')
result=c.describe(rows,programs);lookup={(r['doc'],r['pos']):r for r in records};checked=0
for group in result['variable_groups']:
    prog=group['descriptor']
    for event in group['events']:
        record=lookup[(event['doc'],event['pos'])]
        assert c.old.execute(record['sources'],prog)==c.old.reference_execute(record['sources'],prog)==event['target']
        checked+=1
result['native_Unicode_variable_event_checks']=checked
result['AST_discovery_capture_only_verified']=True;result['records']=len(records);result['documents']=len({r['doc'] for r in records});result['thread_info']=c.threadpool_info();result['internal_seconds']=c.time.perf_counter()-start
c.save('RESULT.json',result);c.verify()
print(result['status'],'RAW',result['raw_programs'],'ELIGIBLE',result['eligible_programs'],'SELECTED',result['selected_programs'],'GROUPS',result['variable_group_categories'],'SECONDS',result['internal_seconds'],flush=True)
