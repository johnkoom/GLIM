import core as c
c.verify();start=c.time.perf_counter();bank=c.a.bank();dist=c.distributions()
c.save('DISTRIBUTIONS.json',{k:v.tolist() for k,v in dist.items()})
docs,total,nchars=c.doc_counts();lodo=c.parents(bank,docs,total);result=c.run_analysis(bank,lodo,dist)
result['FIT_characters']=nchars;result['internal_seconds']=c.time.perf_counter()-start;c.save('RESULT.json',result)
print(c.json.dumps({k:result[k] for k in ('status','quality_gate','contrasts','parent_credit_change','parent_R_LODO_minus_full_bits','internal_seconds')},ensure_ascii=False))
