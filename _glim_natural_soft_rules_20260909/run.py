"""One locked natural run. Calibration never opens TEST."""
import hashlib
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from core import (Base, BitRules, Token, NAMES, SCALES, MIXES, EOS,
                  hangul, events, predict)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(name,obj):
    with (HERE/name).open('x',encoding='utf8',newline='\n') as f:
        json.dump(obj,f,ensure_ascii=False,separators=(',',':'))
        f.write('\n')


def read(name):
    p = HERE/(name+'.jsonl')
    manifest = json.loads((HERE/'MANIFEST.json').read_text(encoding='utf8'))
    assert sha(p)==manifest['splits'][name]['sha256']
    return [json.loads(line) for line in p.read_text(encoding='utf8').splitlines()]


def object_bytes(*objects):
    """Measured Python object sizes, de-duplicated; excludes allocator fragmentation."""
    seen=set()
    def walk(o):
        if id(o) in seen: return 0
        seen.add(id(o))
        n=sys.getsizeof(o)
        if isinstance(o,dict): return n+sum(walk(k)+walk(v) for k,v in o.items())
        if isinstance(o,(list,tuple,set)): return n+sum(walk(v) for v in o)
        if hasattr(o,'__dict__'): return n+walk(o.__dict__)
        return n
    return sum(walk(o) for o in objects)


def calibrate(base,model,name,cal):
    best = None
    for scale in ((1.,) if name=='TOKEN' else SCALES):
        loss = [[0. for _ in MIXES] for _ in range(4)]
        n = [0]*4
        for group,prev,y,doc in cal:
            if not hangul(prev) or not hangul(y): continue
            b,h = base.prob(group,y),base.hmass(group)
            x_id,y_id = prev-0xAC00,y-0xAC00
            q = (model.prob(group%4,x_id,y_id,b/h) if name=='TOKEN'
                 else model.prob(group%4,x_id,y_id,scale))
            for j,mix in enumerate(MIXES):
                loss[group%4][j] -= math.log2((1-mix)*b+mix*h*q)
            n[group%4] += 1
        choices = [min(range(len(MIXES)),key=lambda i:row[i]) for row in loss]
        total = sum(row[i] for row,i in zip(loss,choices))
        row = dict(scale=scale,mixes=[MIXES[i] for i in choices],cal_hh_bits=total,
                   applicable_events_by_group=n,grid_hh_bits=loss)
        if best is None or total < best['cal_hh_bits']: best = row
    return best


def evaluate(base,model,name,setting,ev,force):
    start = time.perf_counter()
    probs,docs = [],{}
    raw_bits=eos_bits=0.
    raw_n=eos_n=active=0
    for event in ev:
        group,prev,y,doc = event
        p = predict(base,model,name,setting,event,force=force)
        assert 0 < p <= 1
        bits = -math.log2(p)
        probs.append(p)
        d = docs.setdefault(doc,dict(raw_bits=0.,eos_bits=0.,raw_scalars=0,eos_events=0))
        if y==EOS:
            eos_bits += bits; eos_n += 1
            d['eos_bits'] += bits; d['eos_events'] += 1
        else:
            raw_bits += bits; raw_n += 1
            d['raw_bits'] += bits; d['raw_scalars'] += 1
        if name!='BASE' and hangul(prev) and hangul(y) and (force or setting['mixes'][group%4]>0):
            active += 1
    elapsed = time.perf_counter()-start
    return probs,dict(raw_bpc=raw_bits/raw_n,raw_bits=raw_bits,raw_scalars=raw_n,
        eos_bits=eos_bits,eos_events=eos_n,total_bits=raw_bits+eos_bits,
        bits_per_event=(raw_bits+eos_bits)/(raw_n+eos_n),active_hh_events=active,
        evaluation_seconds=elapsed,documents=docs)


def paired_ci(left,right):
    # Positive = right costs more bits than left. Whole-document resampling.
    a,b = left['documents'],right['documents']
    ids = sorted(a)
    rng = random.Random(96095)
    samples = []
    for _ in range(2000):
        draw = rng.choices(ids,k=len(ids))
        samples.append(sum(b[i]['raw_bits']-a[i]['raw_bits'] for i in draw)/sum(a[i]['raw_scalars'] for i in draw))
    samples.sort()
    gain = right['raw_bpc']-left['raw_bpc']
    ci = [samples[49],samples[1949]]
    return dict(gain_bpc=gain,bootstrap_95_percent_interval=ci,document_count=len(ids),
                pass_signal=gain>=.01 and ci[0]>0)


def main():
    started = time.perf_counter()
    assert not (HERE/'RUN_STARTED.json').exists()
    assert json.loads((HERE/'SMOKE.json').read_text(encoding='utf8'))['status']=='PASS_EXACT_SMALL_MODEL_CHECKS'
    protected_paths = [ROOT/'GLIM_DEFAULT_GOAL.md',ROOT/'glim_encoder.py',
        ROOT/'_glim_selection_check_20260908'/'RESULT.json',
        ROOT/'_glim_bit_rule_induction_20260909'/'RESULT.json',
        ROOT/'_glim_mode_competition_check_20260909'/'RESULT.json']
    protected = {str(p):sha(p) for p in protected_paths}
    source_hashes = {p.name:sha(p) for p in HERE.glob('*.py')}
    save('RUN_STARTED.json',dict(protected=protected,source_sha256=source_hashes,
         contract_sha256=sha(HERE/'CONTRACT.md'),manifest_sha256=sha(HERE/'MANIFEST.json')))
    io_start = time.perf_counter()
    train,cal = list(events(read('TRAIN'))),list(events(read('CAL')))
    load_seconds = time.perf_counter()-io_start
    base = Base()
    start = time.perf_counter()
    for group,prev,y,_ in train: base.observe(group,y)
    base_seconds = time.perf_counter()-start
    save('BASE_COUNTS.json',base.state())
    models,settings,costs = {},{},{}
    costs['BASE'] = dict(shared_base_training_seconds=base_seconds,own_init_seconds=0.,
                         own_training_seconds=0.,calibration_seconds=0.,own_codec_bytes=0,
                         own_state_file_bytes=0)
    for name in NAMES[1:]:
        start = time.perf_counter()
        model = Token() if name=='TOKEN' else BitRules(name)
        init = time.perf_counter()-start
        start = time.perf_counter()
        updates=0
        for group,prev,y,_ in train:
            if hangul(prev) and hangul(y):
                model.observe(group%4,prev-0xAC00,y-0xAC00)
                updates += 1
        train_s = time.perf_counter()-start
        save(name+'_COUNTS.json',model.state())
        payload = b'' if name=='TOKEN' else model.codec.payload()
        with (HERE/(name+'_CODEC.bin')).open('xb') as f: f.write(payload)
        start = time.perf_counter()
        setting = calibrate(base,model,name,cal)
        cal_s = time.perf_counter()-start
        models[name],settings[name] = model,setting
        costs[name] = dict(shared_base_training_seconds=base_seconds,own_init_seconds=init,
            own_training_seconds=train_s,calibration_seconds=cal_s,training_hh_pairs=updates,
            own_codec_bytes=len(payload),own_state_file_bytes=(HERE/(name+'_COUNTS.json')).stat().st_size,
            independent_binary_counter_slots=(None if name=='TOKEN' else 4*model.codec.width*4))
    lock = dict(settings=settings,source_sha256=source_hashes,protected=protected,
        input_manifest_sha256=sha(HERE/'MANIFEST.json'),contract_sha256=sha(HERE/'CONTRACT.md'),
        frozen_files={p.name:sha(p) for p in list(HERE.glob('*_COUNTS.json'))+list(HERE.glob('*_CODEC.bin'))},
        test_opened_for_scoring=False,group_names=['BOS','WHITESPACE','HANGUL','OTHER'])
    save('MODEL_LOCK.json',lock)
    lock_sha = sha(HERE/'MODEL_LOCK.json')
    # Only here is final test opened. No fit or model selection follows.
    start = time.perf_counter()
    test = list(events(read('TEST')))
    test_load_seconds = time.perf_counter()-start
    results,probabilities = {},{}
    for name in NAMES:
        model,setting = models.get(name),settings.get(name)
        probs,mixed = evaluate(base,model,name,setting,test,False)
        probabilities[name] = {'mixed':probs}
        result = dict(mixed=mixed,costs=costs[name])
        if name!='BASE':
            forced_probs,forced = evaluate(base,model,name,setting,test,True)
            probabilities[name]['forced'] = forced_probs
            result['forced'] = forced
        result['costs']['deploy_bytes_base_counts_plus_own_counts_codec_setting'] = (
            (HERE/'BASE_COUNTS.json').stat().st_size+costs[name]['own_state_file_bytes']+
            costs[name]['own_codec_bytes']+(len(json.dumps(setting,separators=(',',':')).encode('utf8')) if setting else 0))
        result['costs']['python_object_graph_bytes_base_model_setting'] = object_bytes(base,model,setting)
        results[name] = result
    save('PREDICTIONS.json',probabilities)
    comparisons = {name:paired_ci(results['TRUE58']['mixed'],results[name]['mixed'])
                   for name in NAMES if name!='TRUE58'}
    for name in NAMES[1:]:
        results[name]['versus_BASE'] = paired_ci(results[name]['mixed'],results['BASE']['mixed'])
    own = results['TRUE58']
    cost_candidates = {}
    for ref in ('BASE','TOKEN'):
        r = results[ref]
        byte_ratio = own['costs']['deploy_bytes_base_counts_plus_own_counts_codec_setting']/r['costs']['deploy_bytes_base_counts_plus_own_counts_codec_setting']
        time_ratio = own['mixed']['evaluation_seconds']/r['mixed']['evaluation_seconds']
        cost_candidates[ref] = dict(bytes_ratio=byte_ratio,evaluation_time_ratio=time_ratio,
            pass_candidate=own['mixed']['active_hh_events']>0 and own['mixed']['raw_bpc']<=r['mixed']['raw_bpc']+.01 and min(byte_ratio,time_ratio)<=.8)
    assert sha(HERE/'MODEL_LOCK.json')==lock_sha
    assert all(sha(HERE/p)==h for p,h in lock['frozen_files'].items())
    assert all(sha(p)==h for p,h in protected.items())
    save('RESULT.json',dict(status='COMPLETE_LOCKED_NATURAL_DIAGNOSTIC_PENDING_AUDIT',arms=results,
        true58_comparisons=comparisons,natural_signal_pass=comparisons['BASE']['pass_signal'],
        true58_specific_signal_pass=all(comparisons[n]['pass_signal'] for n in ('BASE','JAMO15','ID14','SHUFFLE58','TRUE58_NO_RELATION')),
        cost_candidates=cost_candidates,train_cal_load_seconds=load_seconds,test_load_seconds=test_load_seconds,
        main_seconds=time.perf_counter()-started,model_lock_sha256=lock_sha,
        raw_prediction_events=len(test),hangul_after_hangul_events=sum(hangul(p) and hangul(y) for _,p,y,_ in test),
        research_goal_achieved=False,transformer_compared=False))
    print(json.dumps({name:dict(raw_bpc=r['mixed']['raw_bpc'],forced_bpc=r.get('forced',{}).get('raw_bpc'),
        seconds=r['mixed']['evaluation_seconds'],bytes=r['costs']['deploy_bytes_base_counts_plus_own_counts_codec_setting'],
        setting=settings.get(name)) for name,r in results.items()}))


if __name__=='__main__': main()
