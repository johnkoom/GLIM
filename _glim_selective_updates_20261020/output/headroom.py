"""Post-hoc target-leaking ceilings of ONE frozen expert family, never a predictor."""
import time
START=time.perf_counter()
import sys,json,hashlib,gzip,pickle,math,re
from pathlib import Path
from collections import Counter
OUT=Path(__file__).resolve().parent;HERE=OUT.parent
sys.path.insert(0,str(HERE))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    lock=json.loads((OUT/'HEADROOM_LOCK.json').read_text(encoding='utf-8'))
    assert all(sha(Path(p))==h for p,h in lock['inputs'].items())
    c=json.loads((HERE/'CONTRACT.json').read_text(encoding='utf-8'))
    audit=json.loads((OUT/'AUDIT_RESULT.json').read_text(encoding='utf-8'))
    with gzip.open(OUT/'128_GLIM_FULL_1103_0/MODEL.pkl.gz','rb') as f:model=pickle.load(f)
    with gzip.open(OUT/'128_GLIM_BASE_1103_0/PROBABILITIES.pkl.gz','rb') as f:base=pickle.load(f)
    docs=[json.loads(s) for s in Path(c['documents']).read_text(encoding='utf-8').splitlines()]
    docs=[d for d in docs if d['partition']!='TRAIN']
    gains=[[0.]*64 for _ in range(4)];oracle=0.;perdoc=[];wordgain=Counter();index=0;hh=0
    for d in docs:
        values=model.codec.encode(d['text']);state=model.codec.initial();docgain=0.
        words=[]
        for match in re.finditer(r'\S+|\s+',d['text']):words.extend([match.group() if not match.group().isspace() else '<SPACE>']*len(match.group()))
        words.append('<EOS>');assert len(words)==len(values)
        for y,word in zip(values,words):
            p=base[index];context=model.context(state);best=0.
            if context is not None:
                hh+=1;g,signatures=context
                for j in range(64):
                    b=(((signatures[0]>>(j//8))&1)<<1)|((signatures[1]>>(j%8))&1)
                    q=(model.counts[j][b].get(y,0)+32*p)/(model.totals[j][b]+32)
                    gain=math.log2((p+q)/(2*p));gains[g][j]+=gain;best=max(best,gain)
            oracle+=best;docgain+=best;wordgain[word]+=best
            state=model.codec.advance(state,y);index+=1
        perdoc.append({'id':d['pageid'],'events':len(values),'oracle_bits_gain':docgain})
    assert index==len(base)==106147 and len(docs)==88
    choices=[max(range(-1,64),key=lambda j:0 if j<0 else gains[g][j]) for g in range(4)]
    fixed_gain=sum(0 if j<0 else gains[g][j] for g,j in enumerate(choices))
    basebits=math.fsum(-math.log2(p) for p in base)
    strong=min(audit['bpc'],key=audit['bpc'].get)
    known_best=min(audit['bpc'][k] for k in ('NATIVE_FIELD','JAMO_SPARSE'))
    result={'status':'POSTHOC_FROZEN_FAMILY_CEILINGS','intentional_target_leakage':True,
            'not_generalization_performance':True,'not_candidate_selection_or_gate':True,
            'frozen_mixing':.5,'frozen_model_seed':1103,'documents':88,'events':index,'hh_events':hh,
            'base_bpc':basebits/index,'actual_full_bpc':audit['bpc']['FULL'],
            'best_fixed_expert_per_gate_including_base':choices,'best_fixed_bits_gain':fixed_gain,
            'best_fixed_bpc_ceiling':(basebits-fixed_gain)/index,
            'event_oracle_bits_gain':oracle,'event_oracle_bpc_ceiling':(basebits-oracle)/index,
            'strong_frozen_bpc':known_best,'oracle_minus_strong_bpc':(basebits-oracle)/index-known_best,
            'per_document_oracle_gain':perdoc,'highest_word_oracle_gain':wordgain.most_common(20),
            'oracle_top10_word_fraction':sum(v for w,v in wordgain.most_common(10))/oracle if oracle else 0,
            'wall_seconds':time.perf_counter()-START,'cpu_self_seconds':time.process_time()}
    with (OUT/'HEADROOM.json').open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
    print(json.dumps({k:result[k] for k in ('base_bpc','best_fixed_bpc_ceiling','event_oracle_bpc_ceiling','strong_frozen_bpc','oracle_minus_strong_bpc')}))
if __name__=='__main__':main()
