"""Preserve originals; generate the sole numerical-check repair version."""
from pathlib import Path
import ast
H=Path(__file__).resolve().parent
def once(text,before,after):
    assert text.count(before)==1,before
    return text.replace(before,after)
def write(name,text):
    p=H/name;assert not p.exists(),p;ast.parse(text,filename=name);p.write_text(text,encoding='utf-8')
s=(H/'run.py').read_text(encoding='utf-8')
s=once(s,"load(H/'LOCK.json')","load(H/'LOCK_REPAIR.json')")
s=once(s,"np.array_equal(prob[:,3],prob[:,35])","np.max(np.abs(np.log2(prob[:,35]/prob[:,3])))<1e-12")
s=once(s,"np.max(np.abs(prob[outside,33]-prob[outside,3]))==0","np.max(np.abs(np.log2(prob[outside,33]/prob[outside,3])))<1e-12")
s=once(s,"'loss_events':(v>0).sum(axis=0).tolist(),'gain_events':(v<0).sum(axis=0).tolist()",
    "'loss_events':(v>1e-12).sum(axis=0).tolist(),'gain_events':(v < -1e-12).sum(axis=0).tolist(),'numerically_neutral_events':(np.abs(v)<=1e-12).sum(axis=0).tolist()")
s=s.replace('COMPLETE_FROZEN_SHARING_LOSS_DIAGNOSIS','ANALYSIS_PENDING_AUDIT')
write('run_repaired.py',s)
s=(H/'audit.py').read_text(encoding='utf-8').replace("load(H/'LOCK.json')","load(H/'LOCK_REPAIR.json')")
s=once(s,"if group==3:assert prob[i,33]==prob[i,3]","if group==3:assert abs(math.log2(float(prob[i,33])/float(prob[i,3])))<1e-12")
s=once(s,"row['loss_events'][j]==sum(v[j]>0 for v in values) and row['gain_events'][j]==sum(v[j]<0 for v in values)",
    "row['loss_events'][j]==sum(v[j]>1e-12 for v in values) and row['gain_events'][j]==sum(v[j] < -1e-12 for v in values)\n            assert row['numerically_neutral_events'][j]==sum(abs(v[j])<=1e-12 for v in values)")
write('audit_repaired.py',s)
s=(H/'watch.py').read_text(encoding='utf-8')
s=s.replace("Path(json.loads(p.read_text(encoding='utf8')).get('script', '')).stem == 'run'","Path(json.loads(p.read_text(encoding='utf8')).get('script', '')).stem.startswith('run')")
s=s.replace("Path(args.script).stem == 'run'","Path(args.script).stem.startswith('run')")
write('watch_repaired.py',s)
print('Prepared one repair; original sources unchanged')
