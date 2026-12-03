"""FIT-only natural source availability and author-excluded address support."""
import hashlib
import itertools
import json
import re
import zipfile
from collections import Counter,defaultdict,deque
from pathlib import Path
import ijson

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
ZIP=Path(r"D:\COPURS_말뭉치\NIKL_Online_Posting_Materials_Corpus_2025_v1.0.zip")
PURE=re.compile(r"[가-힣]+\Z")
TRAIL=re.compile(r"[^가-힣]+$")


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):
            h.update(chunk)
    return h.hexdigest()


def author_role(publisher,author):
    if not publisher or not author:
        return None,None
    value=publisher+"\0"+author
    ah=hashlib.sha256(value.encode()).hexdigest()
    n=hashlib.sha256(("GLIM-B25:"+value).encode()).digest()[0]%5
    return ah,("TEST","CAL","FIT","FIT","FIT")[n]


def select():
    selected=[]
    quota=Counter()
    seen_bodies=set()
    profile=Counter()
    authors=defaultdict(set)
    with zipfile.ZipFile(ZIP) as z:
        members=sorted(n for n in z.namelist() if n.endswith(".json"))[:12]
        for member in members:
            with z.open(member) as f:
                for p,e,v in ijson.parse(f):
                    if p=="document.item" and e=="start_map":
                        did=author=publisher=ah=part=None
                        forms=[]
                        ready=False
                    elif p=="document.item.id" and e=="string":
                        did=v
                    elif p=="document.item.metadata.author" and e=="string":
                        author=v
                    elif p=="document.item.metadata.publisher" and e=="string":
                        publisher=v
                    elif p=="document.item.metadata" and e=="end_map":
                        ah,part=author_role(publisher,author)
                        ready=True
                        profile["documents_"+(part or "MISSING_AUTHOR")]+=1
                        if part:
                            authors[part].add(ah)
                    elif p=="document.item.paragraph.item.form" and e=="string":
                        assert ready,"paragraph before author metadata"
                        if part=="FIT":
                            forms.append(v)
                    elif p=="document.item" and e=="end_map" and part=="FIT":
                        body="\n".join(forms)
                        if not 200<=len(body)<=4000:
                            profile["FIT_length_excluded"]+=1
                            continue
                        if quota[ah]>=32000:
                            profile["FIT_author_quota_excluded"]+=1
                            continue
                        bh=hashlib.sha256(body.encode()).hexdigest()
                        if bh in seen_bodies:
                            profile["FIT_duplicate_body_excluded"]+=1
                            continue
                        seen_bodies.add(bh)
                        quota[ah]+=len(body)
                        selected.append({"id":did,"author_key_sha256":ah,"member":member,
                                         "body_sha256":bh,"forms":forms})
    profile.update({"members":len(members),"selected_documents":len(selected),
                    "selected_author_keys":len(quota),"selected_body_symbols":sum(quota.values())})
    return selected,{"counts":dict(profile),"partition_author_keys":{k:len(v) for k,v in authors.items()},
                     "selected_author_body_symbols":dict(sorted(quota.items())),"members":members}


def analyze(data):
    authors=sorted({d["author_key_sha256"] for d in data})
    aid={a:i for i,a in enumerate(authors)}
    word_ids={}
    prefix_ids={}
    def intern(values,item):
        if item not in values:
            values[item]=len(values)
            assert len(values)<1<<20
        return values[item]
    totals={rep:Counter() for rep in ("EXACT","SOURCE")}
    per_author={rep:defaultdict(Counter) for rep in totals}
    masks={rep:{} for rep in totals}
    counts=Counter()
    cases=[]
    diverse_docs=set()
    by_prefix=defaultdict(Counter)
    for di,d in enumerate(data):
        actor=aid[d["author_key_sha256"]]
        history=deque(maxlen=8)
        token=""
        body="\n".join(d["forms"])
        counts["documents"]+=1
        counts["raw_characters"]+=sum(map(len,d["forms"]))
        counts["inserted_newlines"]+=max(len(d["forms"])-1,0)
        for offset,char in enumerate(itertools.chain(body,(None,))):
            counts["output_symbols"]+=1
            if len(history)>=2 and len(token)<=4 and (not token or PURE.fullmatch(token)):
                counts["active_positions"]+=1
                old=list(history)[:-1]
                unique=list(dict.fromkeys(old))
                counts["candidate_occurrences"]+=len(old)
                counts["candidate_distinct_values"]+=len(unique)
                if len(unique)>=2:
                    counts["active_two_distinct_sources"]+=1
                choose=hashlib.sha256((d["id"]+":"+str(offset)).encode()).digest()[0]%4==0
                if choose:
                    counts["sample_positions"]+=1
                    by_prefix[len(token)]["sample_positions"]+=1
                    if len(unique)>=2:
                        counts["sample_two_distinct_sources"]+=1
                        diverse_docs.add(di)
                        by_prefix[len(token)]["two_distinct_sources"]+=1
                    bi=intern(word_ids,history[-1])
                    ui=intern(prefix_ids,token)
                    src=[intern(word_ids,a) for a in unique]
                    cases.append((actor,di,len(token),bi,ui,src))
                    counts["source_incidences"]+=len(src)
                    assert counts["source_incidences"]<=1000000,"RESOURCE_LIMIT source incidences"
                    for a in src:
                        keys={"EXACT":(a<<40)|(bi<<20)|ui,"SOURCE":(a<<20)|ui}
                        for rep,key in keys.items():
                            totals[rep][key]+=1
                            per_author[rep][actor][key]+=1
                            masks[rep][key]=masks[rep].get(key,0)|(1<<actor)
            # All candidate construction above precedes observing this character.
            if char is None:
                continue
            if char.isspace():
                if token:
                    clean=TRAIL.sub("",token)
                    if PURE.fullmatch(clean):
                        history.append(clean)
                token=""
            else:
                token+=char
    counts["sample_two_source_documents"]=len(diverse_docs)
    counts["author_keys"]=len(authors)
    counts["word_ids"]=len(word_ids)
    counts["prefix_ids"]=len(prefix_ids)
    supports={}
    for rep in totals:
        n=nonempty=0
        docs=set()
        ndocs=set()
        actors=set()
        for actor,di,plen,bi,ui,src in cases:
            eligible=0
            for a in src:
                key=(a<<40)|(bi<<20)|ui if rep=="EXACT" else (a<<20)|ui
                outside=totals[rep][key]-per_author[rep][actor][key]
                other_authors=(masks[rep][key]&~(1<<actor)).bit_count()
                if outside>=4 and other_authors>=2:
                    eligible+=1
            if eligible>=2:
                n+=1
                docs.add(di)
                actors.add(actor)
                by_prefix[plen][rep+"_supported"]+=1
                if plen:
                    nonempty+=1
                    ndocs.add(di)
        supports[rep]={"supported_positions":n,"supported_documents":len(docs),
                       "supported_author_keys":len(actors),"nonempty_prefix_positions":nonempty,
                       "nonempty_prefix_documents":len(ndocs),"unique_addresses":len(totals[rep])}
    first=(counts["documents"]>=50 and len(authors)>=3 and counts["output_symbols"]-counts["documents"]>=100000
           and counts["active_positions"]>=10000 and counts["active_positions"]/counts["output_symbols"]>=.2
           and counts["sample_two_distinct_sources"]>=1000 and len(diverse_docs)>=30)
    def support_pass(rep):
        s=supports[rep]
        return (s["supported_positions"]>=1000 and s["supported_documents"]>=30
                and s["supported_positions"]/counts["sample_positions"]>=.1
                and s["nonempty_prefix_positions"]>=500 and s["nonempty_prefix_documents"]>=20)
    status=("INCONCLUSIVE_INPUT_SAMPLE" if not first else "EXACT_ADDRESS_SUPPORT" if support_pass("EXACT") else
            "MARGINAL_SOURCE_SUPPORT_ONLY" if support_pass("SOURCE") else "INCONCLUSIVE_REUSE_IN_SAMPLE")
    return {"status":status,"counts":dict(counts),"support":supports,
            "by_prefix_length":{str(k):dict(v) for k,v in sorted(by_prefix.items())},
            "claim_boundary":"FIT address support only, not output diversity, predictive quality, GLIM ownership or LM gate"}


def main():
    lock=json.loads((HERE/"SOURCE_LOCK.json").read_text(encoding="utf8"))
    paths={"source_sha256":ZIP,"encoder_sha256":ROOT/"glim_encoder.py",
           "b24_result_sha256":ROOT/"_glim_evidence_gate_b24_20261001/RESULT.json",
           "contract_sha256":HERE/"CONTRACT.md","run_sha256":HERE/"run.py",
           "audit_sha256":HERE/"audit.py","watch_sha256":HERE/"watch.py"}
    assert all(sha(path)==lock[key] for key,path in paths.items())
    data,profile=select()
    with (HERE/"FIT.jsonl").open("w",encoding="utf8") as f:
        for row in data:
            f.write(json.dumps(row,ensure_ascii=False)+"\n")
    result=analyze(data)
    result.update({"selection_profile":profile,"fit_jsonl_sha256":sha(HERE/"FIT.jsonl")})
    (HERE/"RESULT.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf8")
    print(json.dumps({k:result[k] for k in ("status","counts","support","by_prefix_length")}))


if __name__=="__main__":
    main()
