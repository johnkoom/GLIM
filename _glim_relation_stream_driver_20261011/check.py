import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
from pathlib import Path
import hashlib,json,math
from driver import *
H=Path(__file__).resolve().parent
start=json.loads((H/'START.json').read_text(encoding='utf-8-sig'))
for name,digest in start['files'].items():assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest
book=json.loads((ROOT/'_glim_conditional_fields_b114_20261006'/'CODEC.json').read_text())
ns=definitions(ROOT/'_glim_bounded_partition_b111_20261006'/'core.py',book)
make=lambda texts:[(i,[*(ord(c) for c in s),EOS]) for i,s in enumerate(texts)]
training=make(['가 나 가 나.','기 니 기 니니.','구 누 구 누니.'])
checking=make(['가 나 구 누니.','A\t가 😀.'])
with (H/'ITERATIONS.jsonl').open('x') as log:
    def record(x):log.write(json.dumps(x)+'\n');log.flush()
    model,trace=fit(training,book,ns,record)
payload=dump(model)
with (H/'MODEL.json').open('x') as f:json.dump(payload,f,indent=2)
assert model['solution']['optimizer_success'] and model['solution']['convex_box_gap_nat']<1e-5
maximum=0.;loss=0.
def cvt(y):
    n=y-0xAC00;return n//588,n//28%21,n%28
for doc,pos,state,source,y,parent in trace:
    view=View(parent,ns,state);g,read=group(book,parent,ns,state,source,y)
    sources=[cvt(x) for x in reversed(source)]
    def signature(target):
        if not 0xAC00<=target<=0xD7A3:return 0
        fields=cvt(target);return sum(1<<(3*d+f) for d,s in enumerate(sources) for f in range(3) if s[f]==fields[f])
    def factor(target):return math.exp(math.fsum(v for k,v in enumerate(model['theta']) if signature(target)>>k&1))
    z=math.fsum(view.prob(target)*factor(target) for target in range(0xAC00,0xD7A4))
    z+=float((M-11172)*view.background+sum((v for target,v in view.extra.items() if not 0xAC00<=target<=0xD7A3),Fraction(0)))
    lp=math.log(view.prob(y))+math.log(factor(y))-math.log(z)
    actual=read.log_probability(y,read.evaluate(model['theta']))
    maximum=max(maximum,abs(lp-actual));loss-=lp
objective=loss+.5*math.fsum(v*v for v in model['theta'])
objective_error=abs(objective-model['solution']['full_objective'])
scored=score(checking,book,ns,model)
restored=restore(json.loads((H/'MODEL.json').read_text()))
reloaded=score(checking,book,ns,restored)
result={'verdict':'PASS_SYNTHETIC_RAW_STREAM_LEARNING_FREEZE_SCORE_COMPONENT',
        'fit_events':len(trace),'check_events':scored['events'],'fit_gap':model['solution']['convex_box_gap_nat'],
        'max_independent_log_probability_difference':maximum,'full_fit_objective_difference':objective_error,
        'reload_scores_identical':scored==reloaded,'check_scores':scored,'natural_quality':False,
        'independent_learning_controls_complete':False,'natural_driver_ready':False}
with (H/'RESULT.json').open('x') as f:json.dump(result,f,indent=2)
assert maximum<1e-10 and objective_error<1e-9 and scored==reloaded
assert scored['events']==sum(len(ys) for _,ys in checking)
print(json.dumps({k:v for k,v in result.items() if k!='check_scores'}))
