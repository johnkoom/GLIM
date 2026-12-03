import hashlib,importlib.util,json,math
from collections import defaultdict
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OLD=ROOT/'_glim_sharing_exception_20260913'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def best(row):
    k=0
    for j,v in enumerate(row):
        if v<row[k]-1e-9:k=j
    return k
def main():
    start=read(HERE/'START.json');sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    for p,h in start['protected'].items():assert sha(Path(p))==h
    for p,h in start['code_hashes'].items():assert sha(HERE/p)==h
    assert sha(HERE/'CONTRACT.md')==start['contract_sha256']
    spec=importlib.util.spec_from_file_location('independent_old',OLD/'audit.py');old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    ref=old.Reference(old.records('FIT.jsonl'),'STATE_FULL.json')
    test=old.records('DEVTEST.jsonl');expected=list(old.sequence(test));actual=read(HERE/'COMPONENTS.json')
    assert len(expected)==len(actual)
    losses=[];maxprob=0.0;byh=defaultdict(dict);nraw=0
    for (doc,h,y),rec in zip(expected,actual):
        assert [doc,list(h),y]==[rec['doc'],rec['h'],rec['y']]
        q=ref.probabilities(h,y)[2]
        maxprob=max(maxprob,max(abs(a-b) for a,b in zip(q,rec['prob'])))
        loss=[-math.log2(v) for v in q];losses.append((doc,h,y,loss))
        if y!=0x110000:
            nraw+=1
            if doc not in byh[h]:byh[h][doc]=[0.0]*7
            for j,v in enumerate(loss):byh[h][doc][j]+=v
    totals={h:[math.fsum(row[j] for row in ds.values()) for j in range(7)] for h,ds in byh.items()}
    globalindex=best([math.fsum(row[j] for row in totals.values()) for j in range(7)])
    fixed={h:2 if row[2]<row[0]-1e-9 else 0 for h,row in totals.items()}
    full={h:best(row) for h,row in totals.items()}
    selected={};maxother=0.0;reported={(x['doc'],tuple(x['h'])):x for x in read(HERE/'LODO_SELECTION.json')}
    for h,ds in byh.items():
        for doc in ds:
            other=[math.fsum(v[j] for d,v in ds.items() if d!=doc) for j in range(7)]
            candidate=best(other);win=candidate if len(ds)-1>=2 and other[0]-other[candidate]>2 else 0
            selected[doc,h]=win
            rr=reported[doc,h];assert rr['other_documents']==len(ds)-1 and rr['selected']==win
            maxother=max(maxother,max(abs(a-b) for a,b in zip(other,rr['other_losses'])))
    names=['BASE','GLOBAL_ORACLE','FIXED_CONTEXT_ORACLE','SIX_CONTEXT_ORACLE','EVENT_ORACLE','LODO_DIAGNOSTIC']
    pieces={n:{'raw':[],'eos':[]} for n in names};groups=defaultdict(lambda:{'events':0,'oracle_saved_bits':0.0,'lodo_saved_bits':0.0})
    for doc,h,y,row in losses:
        choices=[0,globalindex,fixed.get(h,0),full.get(h,0),best(row),selected.get((doc,h),0)]
        for name,i in zip(names,choices):pieces[name]['eos' if y==0x110000 else 'raw'].append(row[i])
        if y==0x110000:continue
        for tag in ['seen_fit' if h in ref.two else 'unseen_fit','multi_document' if len(byh[h])>=2 else 'single_document']:
            groups[tag]['events']+=1;groups[tag]['oracle_saved_bits']+=row[0]-row[choices[3]];groups[tag]['lodo_saved_bits']+=row[0]-row[choices[-1]]
    result=read(HERE/'RESULT.json');maxscore=0.0
    for name,v in pieces.items():
        maxscore=max(maxscore,abs(math.fsum(v['raw'])/nraw-result['raw_bpc'][name]),abs(math.fsum(v['eos'])-result['eos_bits'][name]))
    assert maxscore<1e-8 and maxprob<1e-12 and maxother<1e-8
    for tag,g in groups.items():
        assert g['events']==result['groups'][tag]['events']
        for k in ['oracle_saved_bits','lodo_saved_bits']:assert abs(g[k]-result['groups'][tag][k])<1e-7
    for p,h in start['protected'].items():assert sha(Path(p))==h
    out={'status':'PASS_FROZEN_PROBABILITIES_ORACLES_LODO','component_probabilities':len(actual)*7,
      'max_probability_error':maxprob,'max_score_error':maxscore,'lodo_decisions':len(selected),
      'max_lodo_training_bits_error':maxother,'protected_hashes_unchanged':True}
    (HERE/'INDEPENDENT_AUDIT.json').write_text(json.dumps(out,indent=2),encoding='utf8');print(json.dumps(out))
if __name__=='__main__':main()
