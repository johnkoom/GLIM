import core as c
c.verify();start=c.time.perf_counter()
for e in c.load(c.H/'AUDIT_LOCK.json')['files']:assert c.sha(e['path'])==e['sha256'],e['path']
records=c.load(c.B77/'TRAIN_RECORDS.json');saved=c.load(c.H/'RAW_BOOK.json');programs=c.load(c.H/'PROGRAM_REPLAY.json');result=c.load(c.H/'RESULT.json')
book={}
def vals(char):
    n=ord(char)-0xac00;return (n//588,(n//28)%21,n%28)
def pure(word):return 1<=len(word)<=16 and all(0xac00<=ord(ch)<=0xd7a3 for ch in word)
def changes(left,target,prog):
    if prog[0]=='FIELD':
        i=0 if prog[3]=='FIRST' else len(left)-1;v,u=vals(left[i]),vals(target[i]);return {str(k):u[k] for k in range(3) if v[k]!=u[k]}
    prefix=next((i for i,(a,b) in enumerate(zip(left,target)) if a!=b),min(len(left),len(target)))
    suffix=0
    for k in range(1,min(len(left),len(target))-prefix+1):
        if left[-k]!=target[-k]:break
        suffix=k
    old=left[prefix:len(left)-suffix if suffix else len(left)];new=target[prefix:len(target)-suffix if suffix else len(target)]
    answer={}
    for i,ch in enumerate(new):
        oldvals=vals(old[i]) if i<len(old) else (None,None,None);newvals=vals(ch)
        for k in range(3):
            if newvals[k]!=oldvals[k]:answer[f'{i}:{k}']=newvals[k]
    return answer
def observe(prog,r):
    key=tuple(prog);e=book.setdefault(key,{'count':0,'templates':set(),'donors':set(),'docs':set(),'copied':set(),'changes':c.defaultdict(set),'events':[]})
    left,right=r['sources'][prog[1]],r['sources'][prog[2]]
    if prog[0]=='FIELD':
        i=0 if prog[4]=='FIRST' else len(right)-1;values=vals(right[i]);copied=c.json.dumps([values[k] for k in range(3) if prog[-1]&(1<<k)],separators=(',',':'))
    else:copied=right[-prog[4]:]
    diff=changes(left,r['w'],prog)
    e['count']+=1;e['templates'].add(left);e['donors'].add(right);e['docs'].add(r['doc']);e['copied'].add(copied)
    for k,v in diff.items():e['changes'][k].add(v)
    e['events'].append({'doc':r['doc'],'pos':r['pos'],'template':left,'donor':right,'target':r['w'],'copied':copied,'changes':diff})
for r in records:
    source=r['sources'];target=r['w']
    if len(source)<3 or not target or not all(0xac00<=ord(ch)<=0xd7a3 for ch in target) or target in source:continue
    for a,left in enumerate(source):
        if not pure(left):continue
        if len(left)==len(target):
            for ap in ('FIRST','LAST'):
                i=0 if ap=='FIRST' else len(left)-1
                if left[i]==target[i] or left[:i]!=target[:i] or left[i+1:]!=target[i+1:]:continue
                lv=vals(left[i])
                for donor,right in enumerate(source):
                    if donor==a or not pure(right):continue
                    for bp in ('FIRST','LAST'):
                        u=vals(right[0 if bp=='FIRST' else -1])
                        for mask in range(1,8):
                            components=[u[k] if mask&(1<<k) else lv[k] for k in range(3)]
                            output=left[:i]+chr(0xac00+588*components[0]+28*components[1]+components[2])+left[i+1:]
                            if output==target:observe(['FIELD',a,donor,ap,bp,mask],r)
        for remove in (0,1,2):
            if len(left)<=remove:continue
            prefix=left[:len(left)-remove]
            for take in (1,2,3):
                if len(prefix)+take!=len(target):continue
                for donor,right in enumerate(source):
                    if donor!=a and pure(right) and len(right)>=take and prefix+right[-take:]==target:observe(['SPLICE',a,donor,remove,take],r)
rows=c.serial_book(book);c.save('INDEPENDENT_RAW_BOOK.json',rows)
assert rows==saved
recreated=c.describe(rows,programs)
for key in ('status','raw_programs','eligible_programs','selected_programs','all_positive_events_by_scope','variable_group_categories','variable_groups'):assert recreated[key]==result[key]

# Positive/negative controls ensure a zero real result is not a dead grouper.
def fixture_entry(prog,fixtures):
    e={'count':len(fixtures),'templates':set(),'donors':set(),'docs':set(),'copied':set(),'changes':c.defaultdict(set),'events':[]}
    for doc,source in enumerate(fixtures):
        target=c.old.reference_execute(source,prog);assert target==c.old.execute(source,prog)
        left,right=source[prog[1]],source[prog[2]];cp=c.old.copied_value(source,prog);diff=c.old.actual_changes(left,target,prog)
        e['templates'].add(left);e['donors'].add(right);e['docs'].add(doc);e['copied'].add(cp)
        for k,v in diff.items():e['changes'][k].add(v)
        e['events'].append({'doc':doc,'pos':0,'template':left,'donor':right,'target':target,'copied':cp,'changes':diff})
    return c.serial_book({tuple(prog):e})
prog=['FIELD',0,1,'FIRST','LAST',7]
rawfixtures=[['가나','다마','바'],['가나','다라','바']]
one=fixture_entry(prog,rawfixtures);observed=c.describe(one,{'TRUE':[]})
assert observed['variable_group_categories']['RAW_ONLY_SUPPORT_REJECTED']['groups']==1
assert one[0]['rejection_reasons']==['templates2']
eligible=fixture_entry(prog,rawfixtures+[['바나','다마','돌']])
assert eligible[0]['eligible']
assert c.describe(eligible,{'TRUE':[]})['variable_group_categories']['ELIGIBLE_SHORTLIST_OMITTED']['groups']==1
assert c.describe(eligible,{'TRUE':[prog]})['variable_group_categories']['SELECTED']['groups']==1

# A copied coordinate can vary between baseline and a new value while another
# coordinate changes; filtering only non-baseline changes would miss this.
p2=['FIELD',0,1,'FIRST','FIRST',3]
baseline=fixture_entry(p2,[['가나','다마','바'],['가나','기라','바']])
v=c.describe(baseline,{'TRUE':[]})['variable_groups'][0]['absolute_output_variable_coordinates']
assert v['0:0']==[0,3] and v['0:1']==[0,20]
sp=['SPLICE',0,1,0,1]
splice=fixture_entry(sp,[['가나','다마','바'],['가나','다라','바']])
assert '2:0' in c.describe(splice,{'TRUE':[]})['variable_groups'][0]['absolute_output_variable_coordinates']
constant=fixture_entry(prog,[['가나','다마','바'],['가나','라마','바']])
assert not c.describe(constant,{'TRUE':[]})['variable_groups']
erased=fixture_entry(['FIELD',0,1,'FIRST','FIRST',7],[['가','마나','바'],['가','라나','바']])
assert c.describe(erased,{'TRUE':[]})['variable_groups'][0]['template_erased']
c.save('CONTROL_CHECKS.json',{'raw_only_eligible_omitted_selected_categories':True,'baseline_vs_changed_coordinate':True,'splice_absolute_position':True,'constant_donor_copied_value_rejected':True,'template_erased_case':True})
c.verify()
c.save('AUDIT.json',{'status':'PASS_OBSERVED_TRAIN_SUPPORT_SCOPE','all_raw_programs_independently_reconstructed':len(rows),'all_positive_program_events_independently_reconstructed':sum(r['count'] for r in rows),'unique_positive_events':len({(e['doc'],e['pos']) for r in rows for e in r['events']}),'same_template_groups_and_support_categories_replayed':True,'positive_negative_and_baseline_controls':True,'native_Unicode_fixture_checks':True,'EVAL_or_fit_executed':False,'thread_info':c.threadpool_info(),'internal_seconds':c.time.perf_counter()-start})
print('AUDIT PASS',len(rows),'PROGRAM EVENTS',sum(r['count'] for r in rows),'SECONDS',c.time.perf_counter()-start,flush=True)
