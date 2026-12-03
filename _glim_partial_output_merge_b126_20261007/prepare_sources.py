"""Assemble audited generic merge scheduling, without executing old learners."""
import ast
from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=H.parent
def get(path,names):
    s=path.read_text(encoding='utf-8');tree=ast.parse(s)
    return '\n\n'.join(ast.get_source_segment(s,n) for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names)
schedule=get(ROOT/'_glim_relation_group_merge_b125_20261007'/'core.py',{'members','mapping','fit'})
audit_schedule=get(ROOT/'_glim_relation_group_merge_b125_20261007'/'audit.py',{'rows','source','replay','partitions','memberships'})
for name,extra in [('core.py',schedule),('audit.py',audit_schedule)]:
    template=(H/(name+'.in')).read_text(encoding='utf-8');assert template.count('# SCHEDULE_INSERT')==1
    out=template.replace('# SCHEDULE_INSERT',extra);ast.parse(out)
    assert not (H/name).exists();(H/name).write_text(out,encoding='utf-8')
print('SOURCES_ASSEMBLED_NO_LEARNER_EXECUTION')
