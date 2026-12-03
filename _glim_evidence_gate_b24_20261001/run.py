"""Context source responsibility plus prequential base-vs-relation evidence."""
import hashlib
import importlib.util
import json
import math
import random
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PRIOR_GAMMA=1/1025


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def gamma(bits):
    x=bits-10
    if x>=0:
        return 1/(1+2.**(-x))
    z=2.**x
    return z/(1+z)


def events(seed):
    rng=random.Random(seed)
    result=[]
    for _ in range(10240):
        q,a,b=rng.randrange(3),rng.randrange(4),rng.randrange(4)
        y=(a,b)[q] if q<2 else rng.randrange(4)
        result.append((q,a,b,y))
    return result


class Model:
    def __init__(self,codes,contextual):
        self.codes=codes
        self.contextual=contextual
        self.gate={q:[1.,1.,1.] for q in range(3 if contextual else 1)}
        self.evidence={q:0. for q in self.gate}
        self.emission={code:[0.]*4 for code in codes}
        self.max_mass_error=self.max_responsibility_error=0.

    def predict(self,q,a,b):
        key=q if self.contextual else 0
        row=self.gate[key]
        weights=[c/sum(row) for c in row]
        rows=[self.emission[self.codes[a]],self.emission[self.codes[b]]]
        experts=[[.25]*4]+[[(c+1)/(sum(r)+4) for c in r] for r in rows]
        p=[sum(weights[i]*experts[i][y] for i in range(3)) for y in range(4)]
        error=abs(sum(p)-1)
        self.max_mass_error=max(self.max_mass_error,error)
        assert error<=1e-12
        return key,weights,experts,p

    def train(self,data):
        for q,a,b,y in data:
            key,w,e,p=self.predict(q,a,b)
            # Evidence uses the prediction ticket from before this observation.
            self.evidence[key]+=math.log2(p[y]/.25)
            responsibility=[w[i]*e[i][y]/p[y] for i in range(3)]
            error=abs(sum(responsibility)-1)
            self.max_responsibility_error=max(self.max_responsibility_error,error)
            assert error<=1e-12
            for i in range(3):
                self.gate[key][i]+=responsibility[i]
            self.emission[self.codes[a]][y]+=responsibility[1]
            self.emission[self.codes[b]][y]+=responsibility[2]

    def score(self,data,mode):
        stats={name:{"count":0,"bits":0.,"relation":0.,"correct":0.} for name in ("ALL","SIGNAL","NULL")}
        for q,a,b,y in data:
            key,w,_,p=self.predict(q,a,b)
            mixing=(gamma(self.evidence[key]) if mode=="EVIDENCE" else
                    PRIOR_GAMMA if mode=="FIXED_PRIOR" else 1. if mode=="EM" else 0.)
            distribution=[(1-mixing)*.25+mixing*value for value in p]
            assert abs(sum(distribution)-1)<=1e-12
            for name in ("ALL","SIGNAL" if q<2 else "NULL"):
                s=stats[name]
                s["count"]+=1
                s["bits"]-=math.log2(distribution[y])
                s["relation"]+=mixing*(w[1]+w[2])
                if q<2:
                    s["correct"]+=mixing*w[q+1]
        return {name:{"count":s["count"],"bits_per_event":s["bits"]/s["count"],
                      "relation_weight":s["relation"]/s["count"],
                      "correct_source_weight":s["correct"]/s["count"] if name=="SIGNAL" else None}
                for name,s in stats.items()}

    def snapshot(self):
        return {"gate_weights":{str(q):[c/sum(row) for c in row] for q,row in self.gate.items()},
                "prequential_evidence_bits":{str(q):value for q,value in self.evidence.items()},
                "relation_posterior":{str(q):gamma(value) for q,value in self.evidence.items()},
                "emission_counts":[self.emission[c] for c in self.codes],
                "max_mass_error":self.max_mass_error,"max_responsibility_error":self.max_responsibility_error}


def one(seed,codes):
    data=events(seed)
    train,test=data[:8192],data[8192:]
    context,global_model=Model(codes,True),Model(codes,False)
    context.train(train)
    global_model.train(train)
    scores={"CONTEXT_EM":context.score(test,"EM"),"CONTEXT_EVIDENCE":context.score(test,"EVIDENCE"),
            "GLOBAL_EVIDENCE":global_model.score(test,"EVIDENCE"),
            "FIXED_PRIOR":context.score(test,"FIXED_PRIOR"),"BASE":context.score(test,"BASE")}
    chosen=scores["CONTEXT_EVIDENCE"]
    signal,null=chosen["SIGNAL"],chosen["NULL"]
    passed=(signal["correct_source_weight"]>=.9 and signal["bits_per_event"]<=.25
            and scores["GLOBAL_EVIDENCE"]["SIGNAL"]["bits_per_event"]-signal["bits_per_event"]>=.25
            and null["relation_weight"]<=.1 and null["bits_per_event"]<=2.02)
    return {"scores":scores,"models":{"CONTEXT":context.snapshot(),"GLOBAL":global_model.snapshot()},
            "necessary_module_gate":passed}


def main():
    lock=json.loads((HERE/"SOURCE_LOCK.json").read_text(encoding="utf8"))
    paths={"encoder_sha256":ROOT/"glim_encoder.py","b23_result_sha256":ROOT/"_glim_responsibility_b23_20260930/RESULT.json",
           "contract_sha256":HERE/"CONTRACT.md","run_sha256":HERE/"run.py",
           "audit_sha256":HERE/"audit.py","watch_sha256":HERE/"watch.py"}
    assert all(sha(path)==lock[key] for key,path in paths.items())
    spec=importlib.util.spec_from_file_location("b24_encoder",ROOT/"glim_encoder.py")
    enc=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(enc)
    codes=[int(enc.encode_syllable(c),2) for c in "가나다라"]
    result={str(seed):one(seed,codes) for seed in (2401,2402,2403)}
    flat_evidence=0.
    for _ in range(1024):
        flat_evidence+=math.log2(.25/.25)
    flat={"evidence_bits":flat_evidence,"relation_posterior":gamma(flat_evidence),
          "effective_relation_weight":gamma(flat_evidence)*2/3}
    assert flat["relation_posterior"]==PRIOR_GAMMA
    out={"status":"MIXED_SOURCE_AND_NULL_MODULE_PASS" if all(x["necessary_module_gate"] for x in result.values()) else "NECESSARY_MODULE_GATE_FAIL",
         "results":result,"flat_counterexample":flat,"prior_odds_penalty_bits":10,
         "claim_boundary":"provided synthetic context; no natural LM, GLIM ownership or compute-saving evidence"}
    (HERE/"RESULT.json").write_text(json.dumps(out,indent=2),encoding="utf8")
    print(json.dumps({k:v for k,v in out.items() if k!="results"}))
    for seed,r in result.items():
        print(seed,json.dumps(r["scores"]))


if __name__=="__main__":
    main()
