import core as c
c.verify()
rows=c.load(c.B94/'RAW_BOOK.json')
assert len(rows)==397 and sum(len(r['events']) for r in rows)==472
programs=c.load(c.B94/'PROGRAM_REPLAY.json')
fixed=c.ancestor.describe(rows,programs)
assert not fixed['variable_groups']
groups=c.pool(rows);result=c.summarize(groups)
result['fixed_distance_variable_groups']=len(fixed['variable_groups'])
c.save('POOLED_BOOK.json',groups);c.save('RESULT.json',result)
c.save('VARIABLE_GROUPS.json',[g for g in groups if g['variable_support']])
print(c.json.dumps(result,ensure_ascii=False))
