"""Likelihood-only responsibility learns predictions, but can it identify sources?"""
import hashlib
import importlib.util
import json
import math
import random
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
SEEDS=(2301,2302,2303)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def events(seed,condition,n):
    rng=random.Random(seed)
    for _ in range(n):
        q,a,b=rng.randrange(2),rng.randrange(4),rng.randrange(4)
        if condition=="DUPLICATE":
            b=a
        y=(a,b)[q] if condition=="SWITCH" else a if condition=="DUPLICATE" else rng.randrange(4)
        yield q,a,b,y


class Learner:
    def __init__(self,codes,contextual):
        self.codes=codes
        self.contextual=contextual
        self.gate={0:[1.,1.,1.],1:[1.,1.,1.]} if contextual else {0:[1.,1.,1.]}
        self.emissions={c:[0.,0.,0.,0.] for c in codes}
        self.max_mass_error=0.
        self.max_responsibility_error=0.

    def predict(self,q,a,b):
        gate=self.gate[q if self.contextual else 0]
        weights=[c/sum(gate) for c in gate]
        rows=[self.emissions[self.codes[a]],self.emissions[self.codes[b]]]
        distributions=[[.25]*4]+[[(n+1)/(sum(row)+4) for n in row] for row in rows]
        probabilities=[sum(weights[i]*distributions[i][y] for i in range(3)) for y in range(4)]
        self.max_mass_error=max(self.max_mass_error,abs(sum(probabilities)-1))
        assert abs(sum(probabilities)-1)<=1e-12
        return weights,distributions,probabilities

    def observe(self,q,a,b,y,weights,distributions,probability):
        responsibilities=[weights[i]*distributions[i][y]/probability for i in range(3)]
        err=abs(sum(responsibilities)-1)
        self.max_responsibility_error=max(self.max_responsibility_error,err)
        assert err<=1e-12
        gate=self.gate[q if self.contextual else 0]
        for i in range(3):
            gate[i]+=responsibilities[i]
        for i,source in ((1,a),(2,b)):
            self.emissions[self.codes[source]][y]+=responsibilities[i]

    def frozen_score(self,data,swap=False):
        loss=correct=relation=0.
        for q,a,b,y in data:
            if swap:
                a,b=b,a
                y=(a,b)[q]
            weights,_,p=self.predict(q,a,b)
            loss-=math.log2(p[y])
            correct+=weights[q+1]
            relation+=weights[1]+weights[2]
        n=len(data)
        return {"bits_per_event":loss/n,"correct_source_weight":correct/n,
                "relation_weight":relation/n}


def experiment(seed,condition,codes):
    all_events=list(events(seed,condition,10240))
    train,test=all_events[:8192],all_events[8192:]
    models={name:Learner(codes,contextual) for name,contextual in (("CONTEXT",True),("GLOBAL",False))}
    for model in models.values():
        for q,a,b,y in train:
            w,d,p=model.predict(q,a,b)
            model.observe(q,a,b,y,w,d,p[y])
    records={}
    for name,model in models.items():
        records[name]={"test":model.frozen_score(test),
                       "gate_weights":{str(q):[v/sum(row) for v in row] for q,row in model.gate.items()},
                       "emission_counts":[model.emissions[c] for c in codes],
                       "max_mass_error":model.max_mass_error,
                       "max_responsibility_error":model.max_responsibility_error}
        if condition=="SWITCH":
            records[name]["swapped_test"]=model.frozen_score(test,swap=True)
    c=records["CONTEXT"]["test"]
    g=records["GLOBAL"]["test"]
    if condition=="SWITCH":
        s=records["CONTEXT"]["swapped_test"]
        gate=(c["correct_source_weight"]>=.9 and c["bits_per_event"]<=.25
              and g["bits_per_event"]-c["bits_per_event"]>=.25
              and s["correct_source_weight"]>=.9 and s["bits_per_event"]<=.25)
        records["necessary_gate"]=gate
    elif condition=="NULL":
        records["necessary_gate"]=(c["relation_weight"]<=.1 and c["bits_per_event"]<=2.02)
    else:
        records["source_identification_claim_allowed"]=False
        records["duplicate_source_equal_weights"]=all(abs(row[1]-row[2])<1e-12
                                                        for row in records["CONTEXT"]["gate_weights"].values())
    return records


def flat_counterexample():
    counts=[1.,1.,1.]
    for _ in range(1024):
        weights=[v/sum(counts) for v in counts]
        for i in range(3):
            counts[i]+=weights[i]
    weights=[v/sum(counts) for v in counts]
    assert max(abs(w-1/3) for w in weights)<1e-12
    return {"gate_weights":weights,"relation_weight":weights[1]+weights[2],
            "likelihood_identifies_unneeded_relation":False}


def main():
    lock=json.loads((HERE/"SOURCE_LOCK.json").read_text(encoding="utf8"))
    paths={"encoder_sha256":ROOT/"glim_encoder.py","contract_sha256":HERE/"CONTRACT.md",
           "run_sha256":HERE/"run.py","audit_sha256":HERE/"audit.py","watch_sha256":HERE/"watch.py"}
    assert all(sha(path)==lock[key] for key,path in paths.items())
    spec=importlib.util.spec_from_file_location("b23_encoder",ROOT/"glim_encoder.py")
    encoder=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(encoder)
    codes=[int(encoder.encode_syllable(c),2) for c in "가나다라"]
    results={case:{str(seed):experiment(seed,case,codes) for seed in SEEDS}
             for case in ("SWITCH","NULL","DUPLICATE")}
    source_pass=all(r["necessary_gate"] for r in results["SWITCH"].values())
    null_pass=all(r["necessary_gate"] for r in results["NULL"].values())
    out={"scope":"synthetic_necessary_condition_of_likelihood_only_B23_credit",
         "oracle_copy_bound_bits":{"SWITCH":0.,"DUPLICATE":0.,"NULL":2.},
         "source_selection_status":"PASS" if source_pass else "FAIL",
         "null_fallback_status":"PASS" if null_pass else "FAIL",
         "adopt_likelihood_only_candidate":source_pass and null_pass,
         "flat_counterexample":flat_counterexample(),"results":results,
         "claim_boundary":"no natural LM or GLIM ownership claim; oracle source labels never provided to learner"}
    (HERE/"RESULT.json").write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf8")
    print(json.dumps({k:v for k,v in out.items() if k!="results"}))
    for case in results:
        print(case,json.dumps({seed:{name:r[name]["test"] for name in ("CONTEXT","GLOBAL")}
                              for seed,r in results[case].items()}))


if __name__=="__main__":
    main()
