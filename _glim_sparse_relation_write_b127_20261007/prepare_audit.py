"""Borrow only independent reference functions as source text, never execute old audits."""
import ast
from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=H.parent
s=(ROOT/'_glim_partial_output_merge_b126_20261007'/'audit.py').read_text(encoding='utf-8');tree=ast.parse(s)
names={'rows','source','dataset','pooled_loo','doc_table','other_document_q','counter_tables','pooled_counter','counter_q','memberships','partitions'}
functions='\n\n'.join(ast.get_source_segment(s,n) for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names)
header=s[:s.index('def rows(')].replace('b126_','b127_')
template=(H/'audit.py.in').read_text(encoding='utf-8');assert template.count('# REFERENCE_INSERT')==1
out=template.replace('# REFERENCE_INSERT',header+'\n'+functions);ast.parse(out);assert not (H/'audit.py').exists()
(H/'audit.py').write_text(out,encoding='utf-8');print('AUDIT_ASSEMBLED_NO_OLD_AUDIT_EXECUTION')
