import core as k
import ast,contextlib,io,numpy as np
k.verify()
for item in k.read(k.H/'PATCH_LOCK.json')['files']:assert k.sha(item['path'])==item['sha256']
names=['RESULT.json','MODEL.json','TRAIN_FREEZE.json','TRAIN_MASS.npz','EVAL_MASS.npz','PREDICTIONS.npz'];before={n:k.sha(k.H/n) for n in names}
tree=ast.parse((k.H/'run_v2.py').read_text(encoding='utf8'));last=tree.body[-1];assert isinstance(last,ast.Expr) and isinstance(last.value,ast.Call) and isinstance(last.value.func,ast.Name) and last.value.func.id=='print'
buf=io.StringIO()
with contextlib.redirect_stdout(buf):exec(compile(ast.Module(body=[last],type_ignores=[]),'actual_corrected_print_tail','exec'),{'k':k,'result':k.read(k.H/'RESULT.json')})
assert k.json.loads(buf.getvalue())==k.read(k.H/'RESULT.json')
after={n:k.sha(k.H/n) for n in names};assert before==after
result=k.read(k.H/'RESULT.json');g=np.asarray([result['scores'][f]['per_doc_gain_bits'] for f in k.FAMILIES]);rng=np.random.default_rng(8303);ix=rng.integers(0,25,(2000,25));boot=g[:,ix].sum(axis=2)
diff={f:dict(gain_bits=result['scores']['TRUE']['gain_bits']-result['scores'][f]['gain_bits'],doc_CI_bits=np.quantile(boot[0]-boot[k.FAMILIES.index(f)],[.025,.975]).tolist()) for f in ('SHUFFLE','STATIC','SINGLE','TOKEN','HAN')}
k.write('TAIL_REPAIR.json',dict(status='PASS',actual_corrected_AST_print_executed=True,original_run_failed_only_after_RESULT_save=True,original_code_and_results_unchanged=True,natural_training_or_EVAL_not_repeated=True,hashes=after,secondary_descriptive_TRUE_control_differences=diff));print('TAIL_REPAIR PASS')
