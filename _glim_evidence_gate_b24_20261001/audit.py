"""Independent array reference for mixed source/NULL evidence learning."""
import hashlib
import json
import math
import random
from pathlib import Path

HERE=Path(__file__).resolve().parent


def posterior(evidence):
    log_odds=(evidence-10)*math.log(2)
    if log_odds>=0:
        return 1/(1+math.exp(-log_odds))
    odds=math.exp(log_odds)
    return odds/(1+odds)


def input_data(seed):
    generator=random.Random(seed)
    rows=[]
    for _ in range(10240):
        q=generator.randrange(3)
        a=generator.randrange(4)
        b=generator.randrange(4)
        y=a if q==0 else b if q==1 else generator.randrange(4)
        rows.append((q,a,b,y))
    return rows


def reference(data,contextual):
    gates=[[1.,1.,1.] for _ in range(3 if contextual else 1)]
    evidence=[0.]*len(gates)
    counts=[[0.]*4 for _ in range(4)]
    mass_error=responsibility_error=0.
    def read(q,a,b):
        nonlocal mass_error
        key=q if contextual else 0
        gate=gates[key]
        total=sum(gate)
        w=[x/total for x in gate]
        ca,cb=counts[a],counts[b]
        pa=[(c+1)/(sum(ca)+4) for c in ca]
        pb=[(c+1)/(sum(cb)+4) for c in cb]
        mixture=[w[0]/4+w[1]*pa[j]+w[2]*pb[j] for j in range(4)]
        mass_error=max(mass_error,abs(sum(mixture)-1))
        return key,w,pa,pb,mixture
    for q,a,b,y in data[:8192]:
        k,w,pa,pb,m=read(q,a,b)
        # Score the old state before any of this event's credits are written.
        evidence[k]+=math.log2(m[y])+2
        r=[w[0]/4/m[y],w[1]*pa[y]/m[y],w[2]*pb[y]/m[y]]
        responsibility_error=max(responsibility_error,abs(sum(r)-1))
        gates[k]=[x+z for x,z in zip(gates[k],r)]
        counts[a][y]+=r[1]
        counts[b][y]+=r[2]
    def score(mode):
        aggregates={name:[0,0.,0.,0.] for name in ("ALL","SIGNAL","NULL")}
        for q,a,b,y in data[8192:]:
            k,w,_,_,m=read(q,a,b)
            factor=posterior(evidence[k]) if mode=="EVIDENCE" else 1/1025 if mode=="FIXED_PRIOR" else 1 if mode=="EM" else 0
            p=(1-factor)/4+factor*m[y]
            loss=-math.log2(p)
            for name in ("ALL","SIGNAL" if q<2 else "NULL"):
                row=aggregates[name]
                row[0]+=1
                row[1]+=loss
                row[2]+=factor*(w[1]+w[2])
                if q<2:
                    row[3]+=factor*w[q+1]
        return {name:{"count":row[0],"bits_per_event":row[1]/row[0],
                      "relation_weight":row[2]/row[0],
                      "correct_source_weight":row[3]/row[0] if name=="SIGNAL" else None}
                for name,row in aggregates.items()}
    scores={mode:score(mode) for mode in ("EM","EVIDENCE","FIXED_PRIOR","BASE")}
    snapshot={"gate_weights":{str(q):[c/sum(row) for c in row] for q,row in enumerate(gates)},
              "prequential_evidence_bits":{str(q):value for q,value in enumerate(evidence)},
              "relation_posterior":{str(q):posterior(value) for q,value in enumerate(evidence)},
              "emission_counts":counts,"max_mass_error":mass_error,
              "max_responsibility_error":responsibility_error}
    return scores,snapshot


def same(a,b):
    if isinstance(a,dict):
        return isinstance(b,dict) and set(a)==set(b) and all(same(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return isinstance(b,list) and len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    if isinstance(a,bool):
        return a is b
    if isinstance(a,(int,float)):
        return isinstance(b,(int,float)) and math.isclose(a,b,rel_tol=0,abs_tol=1e-9)
    return a==b


def main():
    expected=json.loads((HERE/"RESULT.json").read_text(encoding="utf8"))
    lock=json.loads((HERE/"SOURCE_LOCK.json").read_text(encoding="utf8"))
    paths={"encoder_sha256":HERE.parent/"glim_encoder.py","b23_result_sha256":HERE.parent/"_glim_responsibility_b23_20260930/RESULT.json",
           "contract_sha256":HERE/"CONTRACT.md","run_sha256":HERE/"run.py",
           "audit_sha256":HERE/"audit.py","watch_sha256":HERE/"watch.py"}
    checks={key:hashlib.sha256(path.read_bytes()).hexdigest()==lock[key] for key,path in paths.items()}
    passed=[]
    for seed in (2401,2402,2403):
        data=input_data(seed)
        c,cs=reference(data,True)
        g,gs=reference(data,False)
        scores={"CONTEXT_EM":c["EM"],"CONTEXT_EVIDENCE":c["EVIDENCE"],
                "GLOBAL_EVIDENCE":g["EVIDENCE"],"FIXED_PRIOR":c["FIXED_PRIOR"],"BASE":c["BASE"]}
        signal,null=scores["CONTEXT_EVIDENCE"]["SIGNAL"],scores["CONTEXT_EVIDENCE"]["NULL"]
        flag=(signal["correct_source_weight"]>=.9 and signal["bits_per_event"]<=.25
              and scores["GLOBAL_EVIDENCE"]["SIGNAL"]["bits_per_event"]-signal["bits_per_event"]>=.25
              and null["relation_weight"]<=.1 and null["bits_per_event"]<=2.02)
        passed.append(flag)
        calculated={"scores":scores,"models":{"CONTEXT":cs,"GLOBAL":gs},"necessary_module_gate":flag}
        checks[str(seed)]=same(calculated,expected["results"][str(seed)])
    checks["status"]=expected["status"]==("MIXED_SOURCE_AND_NULL_MODULE_PASS" if all(passed) else "NECESSARY_MODULE_GATE_FAIL")
    checks["flat"]=same(expected["flat_counterexample"],{"evidence_bits":0.,"relation_posterior":1/1025,
                                                         "effective_relation_weight":(1/1025)*2/3})
    record={"status":"PASS" if all(checks.values()) else "FAIL","checks":checks}
    (HERE/"AUDIT.json").write_text(json.dumps(record,indent=2),encoding="utf8")
    print(json.dumps(record))
    assert record["status"]=="PASS"


if __name__=="__main__":
    main()
