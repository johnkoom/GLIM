import hashlib,json,math,random
from collections import defaultdict
REFS=('R','FIXED','LAST','HAN','SHUFFLE')
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
def verify_freeze(bundle,codec,fit,check,freeze):
    actual={'bundle':digest(bundle),'codec':digest(codec),'fit':digest(fit),'check':digest(check)}
    if actual!=freeze:raise ValueError('frozen input or model changed')
    ids=lambda docs:[doc for doc,_ in docs]
    if len(set(ids(fit)))!=len(fit) or len(set(ids(check)))!=len(check) or set(ids(fit))&set(ids(check)):
        raise ValueError('document IDs overlap or duplicate')

def quality(score,documents):
    expected=[(doc,pos,y) for doc,ys in documents for pos,y in enumerate(ys)]
    actual=[(r['doc'],r['position'],r['y']) for r in score['rows']]
    if actual!=expected or score['events']!=len(expected):raise ValueError('raw stream alignment mismatch')
    if not expected:raise ValueError('empty evaluation')
    bydoc=defaultdict(lambda:defaultdict(list))
    for row in score['rows']:
        for kind in ('NATIVE',*REFS):
            value=row['bits'][kind]
            if not math.isfinite(value) or value<0:raise ValueError('invalid code length')
            bydoc[row['doc']][kind].append(value)
    totals={doc:{kind:math.fsum(values) for kind,values in groups.items()} for doc,groups in bydoc.items()}
    total={kind:math.fsum(d[kind] for d in totals.values()) for kind in ('NATIVE',*REFS)}
    gain={kind:(total[kind]-total['NATIVE'])/len(expected) for kind in REFS}
    ids=sorted(totals);rng=random.Random(20261012);boot=[]
    for _ in range(2000):
        sampled=[rng.choice(ids) for _ in ids]
        bits={kind:math.fsum(totals[doc][kind] for doc in sampled) for kind in ('NATIVE',*REFS)}
        boot.append(min(bits[kind] for kind in REFS)-bits['NATIVE'])
    boot.sort()
    def quantile(q):
        position=(len(boot)-1)*q;i=int(position);fraction=position-i
        return boot[i]*(1-fraction)+boot[min(i+1,len(boot)-1)]*fraction
    interval=[quantile(.025),quantile(.975)]
    passed=all(v>=.002 for v in gain.values()) and interval[0]>0
    return {'quality_gate':passed,'verdict':'LIMITED_SIGNAL' if passed else 'NO_GAIN_IN_EVALUATED_SCOPE',
            'events':len(expected),'documents':len(ids),'doc_bits':totals,'total_bits':total,
            'gain_bpc':gain,'strongest_bootstrap_gain_bits_ci':interval,'bootstrap_seed':20261012,'bootstrap_count':2000}
