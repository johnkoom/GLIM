"""Deterministic finite fixture only, no natural corpus or fitting."""
from pathlib import Path
import hashlib, importlib.util, json, math, time
H = Path(__file__).resolve().parent
ROOT = H.parent
start = time.perf_counter()
spec = importlib.util.spec_from_file_location('b139_encoding', ROOT/'glim_encoder.py')
enc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(enc)
def key(word):
    return 'G:' + str(int(enc.encode_syllable(word), 2))
def save(name, value):
    p = H/name
    assert not p.exists(), p
    p.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
source_words = ['가','나','다','라']
context_words = ['마','바','사','아']
output_words = ['자','차']
parents = [.25,.25,.75,.75]
roles = [0,1,0,1]
train, hidden = [], []
for s in range(4):
    for c in range(4):
        odds = parents[s]/(1-parents[s]) * (3 if roles[s]==roles[c] else 1/3)
        probability = odds/(1+odds)
        count = round(100*probability)
        assert abs(count/100-probability)<1e-12
        row = {'source':key(source_words[s]), 'context':key(context_words[c]), 'n':100, 'output0':count}
        (hidden if s==c else train).append(row)
save('ADDRESS_BOOK.json', {'sources':[{ 'word':w,'key':key(w),'parent':p } for w,p in zip(source_words,parents)],
                          'contexts':[{ 'word':w,'key':key(w) } for w in context_words],
                          'outputs':[{ 'word':w,'key':key(w) } for w in output_words],
                          'roles_passed_to_fitter':False,'structure_predicates_used':False})
save('TRAIN.json',train)
save('HIDDEN.json',hidden)
save('PREP_COST.json',{'fixture_preparation_seconds':time.perf_counter()-start,
                      'natural_corpus_reads':0,'model_fits':0})
print(json.dumps({'FIT_cells':len(train),'HIDDEN_cells':len(hidden),'natural_reads':0}))
