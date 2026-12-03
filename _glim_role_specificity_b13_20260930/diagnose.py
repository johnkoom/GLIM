"""Find first independent-audit state disagreement, without touching heldout."""
import importlib.util
import json
from pathlib import Path

BASE=Path(__file__).resolve().parent
def load(name,file):
    spec=importlib.util.spec_from_file_location(name,BASE/file)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
r=load("b13_main","run.py")
a=load("b13_audit","audit.py")
keys=("y","token","tail","prev","subject","first_subject","previous_subject")
for did,genre,forms in r.b12.docs():
    if r.b12.partition(did)!="FIT":
        continue
    mine=list(r.augmented(r.b12.events(did,genre,forms)))
    other=list(a.training_events(did,genre,forms))
    if len(mine)!=len(other):
        print({"doc":did,"count_main":len(mine),"count_audit":len(other)})
        break
    found=False
    for i,(x,y) in enumerate(zip(mine,other)):
        if any(x[k]!=y[k] for k in keys):
            context=[]
            for j in range(max(0,i-8),min(len(mine),i+2)):
                context.append({"index":j,"token":mine[j]["token"],
                                "subject":mine[j]["subject"],
                                "subject_age":mine[j]["subject_age"],
                                "main_previous":mine[j]["previous_subject"],
                                "audit_previous":other[j]["previous_subject"]})
            (BASE/"DEV_STATE_DIAG.json").write_text(json.dumps({"doc":did,"index":i,"context":context},
                                                          ensure_ascii=False,indent=2),encoding="utf8")
            print({"doc":did,"index":i,"diagnostic_file":"DEV_STATE_DIAG.json"})
            found=True
            break
    if found:
        break
else:
    print("NO_DIFFERENCE")
