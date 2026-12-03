"""Independent 0..3 address recount; does not import learner or GLIM encoder."""
import hashlib
import json
import math
import random
from pathlib import Path

HERE=Path(__file__).resolve().parent


def stream(seed,case):
    random_source=random.Random(seed)
    data=[]
    for _ in range(10240):
        context=random_source.randrange(2)
        left=random_source.randrange(4)
        right=random_source.randrange(4)
        if case=="DUPLICATE":
            right=left
        if case=="SWITCH":
            target=left if context==0 else right
        elif case=="DUPLICATE":
            target=left
        else:
            target=random_source.randrange(4)
        data.append((context,left,right,target))
    return data


def reference(data,use_context,case):
    gates=[[1.,1.,1.] for _ in range(2 if use_context else 1)]
    counts=[[0.]*4 for _ in range(4)]
    mass_err=responsibility_err=0.
    def distribution(context,left,right):
        nonlocal mass_err
        row=gates[context if use_context else 0]
        z=row[0]+row[1]+row[2]
        w=[value/z for value in row]
        a=counts[left]
        b=counts[right]
        ea=[(value+1)/(sum(a)+4) for value in a]
        eb=[(value+1)/(sum(b)+4) for value in b]
        p=[w[0]*.25+w[1]*ea[j]+w[2]*eb[j] for j in range(4)]
        mass_err=max(mass_err,abs(sum(p)-1))
        return w,ea,eb,p
    for context,left,right,target in data[:8192]:
        w,a,b,p=distribution(context,left,right)
        r=[w[0]*.25/p[target],w[1]*a[target]/p[target],w[2]*b[target]/p[target]]
        responsibility_err=max(responsibility_err,abs(sum(r)-1))
        row=gates[context if use_context else 0]
        row[0]+=r[0]
        row[1]+=r[1]
        row[2]+=r[2]
        counts[left][target]+=r[1]
        counts[right][target]+=r[2]
    def score(swap):
        bits=correct=relation=0.
        for context,left,right,target in data[8192:]:
            if swap:
                left,right=right,left
                target=left if context==0 else right
            w,_,_,p=distribution(context,left,right)
            bits+=-math.log2(p[target])
            correct+=w[context+1]
            relation+=w[1]+w[2]
        return {"bits_per_event":bits/2048,"correct_source_weight":correct/2048,
                "relation_weight":relation/2048}
    out={"test":score(False),
         "gate_weights":{str(i):[v/sum(row) for v in row] for i,row in enumerate(gates)},
         "emission_counts":counts,"max_mass_error":mass_err,
         "max_responsibility_error":responsibility_err}
    if case=="SWITCH":
        out["swapped_test"]=score(True)
    return out


def compare(a,b):
    if isinstance(a,dict):
        return isinstance(b,dict) and set(a)==set(b) and all(compare(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return isinstance(b,list) and len(a)==len(b) and all(compare(x,y) for x,y in zip(a,b))
    if isinstance(a,bool):
        return a is b
    if isinstance(a,(int,float)):
        return isinstance(b,(int,float)) and math.isclose(a,b,rel_tol=0,abs_tol=1e-10)
    return a==b


def main():
    out=json.loads((HERE/"RESULT.json").read_text(encoding="utf8"))
    lock=json.loads((HERE/"SOURCE_LOCK.json").read_text(encoding="utf8"))
    files={"encoder_sha256":HERE.parent/"glim_encoder.py","contract_sha256":HERE/"CONTRACT.md",
           "run_sha256":HERE/"run.py","audit_sha256":HERE/"audit.py","watch_sha256":HERE/"watch.py"}
    checks={key:hashlib.sha256(path.read_bytes()).hexdigest()==lock[key] for key,path in files.items()}
    flags={"SWITCH":[],"NULL":[]}
    for case in ("SWITCH","NULL","DUPLICATE"):
        for seed in (2301,2302,2303):
            data=stream(seed,case)
            calculated={name:reference(data,contextual,case) for name,contextual in (("CONTEXT",True),("GLOBAL",False))}
            c,g=calculated["CONTEXT"]["test"],calculated["GLOBAL"]["test"]
            if case=="SWITCH":
                s=calculated["CONTEXT"]["swapped_test"]
                passed=(c["correct_source_weight"]>=.9 and c["bits_per_event"]<=.25
                        and g["bits_per_event"]-c["bits_per_event"]>=.25
                        and s["correct_source_weight"]>=.9 and s["bits_per_event"]<=.25)
                calculated["necessary_gate"]=passed
                flags[case].append(passed)
            elif case=="NULL":
                passed=c["relation_weight"]<=.1 and c["bits_per_event"]<=2.02
                calculated["necessary_gate"]=passed
                flags[case].append(passed)
            else:
                calculated["source_identification_claim_allowed"]=False
                calculated["duplicate_source_equal_weights"]=all(abs(row[1]-row[2])<1e-12
                                  for row in calculated["CONTEXT"]["gate_weights"].values())
            checks[case+"_"+str(seed)]=compare(calculated,out["results"][case][str(seed)])
    counts=[1.,1.,1.]
    for _ in range(1024):
        total=sum(counts)
        counts=[x+x/total for x in counts]
    weights=[x/sum(counts) for x in counts]
    checks["flat_counterexample"]=compare({"gate_weights":weights,"relation_weight":weights[1]+weights[2],
                     "likelihood_identifies_unneeded_relation":False},out["flat_counterexample"])
    checks["selection_verdict"]=out["source_selection_status"]==("PASS" if all(flags["SWITCH"]) else "FAIL")
    checks["null_verdict"]=out["null_fallback_status"]==("PASS" if all(flags["NULL"]) else "FAIL")
    checks["adoption_verdict"]=out["adopt_likelihood_only_candidate"]==(all(flags["SWITCH"]) and all(flags["NULL"]))
    checks["oracle_bounds"]=compare(out["oracle_copy_bound_bits"],{"SWITCH":0.,"DUPLICATE":0.,"NULL":2.})
    record={"status":"PASS" if all(checks.values()) else "FAIL","checks":checks}
    (HERE/"AUDIT.json").write_text(json.dumps(record,indent=2),encoding="utf8")
    print(json.dumps(record))
    assert record["status"]=="PASS"


if __name__=="__main__":
    main()
