import hashlib,importlib.util,json,math
from collections import Counter,defaultdict
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OLD=ROOT/'_glim_sharing_exception_20260913'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def dump(n,v):(HERE/n).write_text(json.dumps(v,ensure_ascii=False,separators=(',',':')),encoding='utf8')
def choice(row):
    winner=0
    for i in range(1,len(row)):
        if row[i]<row[winner]-1e-9:winner=i
    return winner
def main():
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    paths=[OLD/n for n in ['STATE_FULL.json','FIT.jsonl','DEVTEST.jsonl','RESULT.json','MODEL_LOCK.json',
         'TEST_PROBABILITIES.json','run.py','audit.py']]+[ROOT/'glim_encoder.py',ROOT/'GLIM_DEFAULT_GOAL.md']
    dump('START.json',{'protected':{str(p):sha(p) for p in paths},
          'code_hashes':{p.name:sha(p) for p in HERE.glob('*.py')},'contract_sha256':sha(HERE/'CONTRACT.md')})
    spec=importlib.util.spec_from_file_location('locked_sharing',OLD/'run.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    state=read(OLD/'STATE_FULL.json');lock=read(OLD/'MODEL_LOCK.json');bi=mod.BETAS.index(lock['beta'])
    assert lock['beta']==64 and lock['field']==1
    m=mod.Model.__new__(mod.Model)
    parse=lambda row:Counter({int(y):n for y,n in row.items()})
    m.c0=parse(state['global']);m.c1={int(k):parse(v) for k,v in state['one'].items()}
    m.c2={tuple(map(int,k.split(','))):parse(v) for k,v in state['two'].items()}
    m.g=[{tuple(map(int,k.split(','))):parse(v) for k,v in g.items()} for g in state['groups']]
    m.n0=sum(m.c0.values());m.n1={k:sum(v.values()) for k,v in m.c1.items()};m.n2={k:sum(v.values()) for k,v in m.c2.items()}
    m.ng=[{k:sum(v.values()) for k,v in g.items()} for g in m.g]
    records=[json.loads(s) for s in (OLD/'DEVTEST.jsonl').read_text(encoding='utf8').splitlines()]
    events=[];docs=defaultdict(lambda:defaultdict(lambda:[0.0]*7));totals=defaultdict(lambda:[0.0]*7);support=defaultdict(set)
    nraw=0
    for doc,h,y in mod.events(records):
        ps=m.probs(h,y)[bi];loss=[-math.log2(p) for p in ps]
        events.append({'doc':doc,'h':h,'y':y,'prob':ps})
        if y!=0x110000:
            nraw+=1;support[h].add(doc)
            for j,v in enumerate(loss):docs[doc][h][j]+=v;totals[h][j]+=v
    oldps=read(OLD/'TEST_PROBABILITIES.json');assert len(oldps)==len(events)
    maxmatch=0.0
    for new,old in zip(events,oldps):
        assert [new['doc'],list(new['h']),new['y']]==[old['doc'],old['h'],old['y']]
        maxmatch=max(maxmatch,abs(new['prob'][0]-old['prob']['BASE']),abs(new['prob'][2]-old['prob']['ALWAYS']))
    assert maxmatch<1e-12
    global_losses=[math.fsum(row[j] for row in totals.values()) for j in range(7)];glob=choice(global_losses)
    fixed={h:2 if row[2]<row[0]-1e-9 else 0 for h,row in totals.items()}
    full={h:choice(row) for h,row in totals.items()}
    lodo={};selrecords=[]
    for doc in sorted(docs):
        picks={}
        for h,row in docs[doc].items():
            other=[totals[h][j]-row[j] for j in range(7)];otherdocs=len(support[h]-{doc})
            win=choice(other)
            selected=win if otherdocs>=2 and other[0]-other[win]>2 else 0
            picks[h]=selected
            selrecords.append({'doc':doc,'h':h,'other_documents':otherdocs,'selected':selected,'other_losses':other})
        lodo[doc]=picks
    names=['BASE','GLOBAL_ORACLE','FIXED_CONTEXT_ORACLE','SIX_CONTEXT_ORACLE','EVENT_ORACLE','LODO_DIAGNOSTIC']
    sums={n:{'raw':0.0,'eos':0.0} for n in names};groups=defaultdict(lambda:{'events':0,'oracle_saved_bits':0.0,'lodo_saved_bits':0.0})
    document_scores=defaultdict(lambda:{n:0.0 for n in names});hits=Counter()
    for e in events:
        h=tuple(e['h']);doc=e['doc'];ls=[-math.log2(p) for p in e['prob']]
        picks=[0,glob,fixed.get(h,0),full.get(h,0),choice(ls),lodo.get(doc,{}).get(h,0)]
        for name,j in zip(names,picks):sums[name]['eos' if e['y']==0x110000 else 'raw']+=ls[j]
        if e['y']==0x110000:continue
        for name,j in zip(names,picks):document_scores[doc][name]+=ls[j]
        if picks[-1]:hits['lodo_selected_events']+=1
        if len(support[h])>=3:hits['at_least_three_doc_events']+=1
        if mod.hh(h):hits['hh_events']+=1
        labels=['seen_fit' if h in m.c2 else 'unseen_fit','multi_document' if len(support[h])>=2 else 'single_document']
        for label in labels:
            groups[label]['events']+=1;groups[label]['oracle_saved_bits']+=ls[0]-ls[picks[3]];groups[label]['lodo_saved_bits']+=ls[0]-ls[picks[-1]]
    bpc={n:v['raw']/nraw for n,v in sums.items()};gain={n:bpc['BASE']-v for n,v in bpc.items()}
    oldr=read(OLD/'RESULT.json');assert abs(bpc['BASE']-oldr['raw_bpc']['BASE'])<1e-10
    status='CROSS_DOCUMENT_DIAGNOSTIC_SIGNAL' if gain['LODO_DIAGNOSTIC']>=.01 else 'ORACLE_ONLY_HEADROOM' if gain['SIX_CONTEXT_ORACLE']>=.01 else 'LIMITED_CANDIDATE_HEADROOM'
    result={'status':status,'raw_bpc':bpc,'gain_vs_base':gain,'eos_bits':{n:v['eos'] for n,v in sums.items()},
      'raw_characters':nraw,'events':len(events),'global_oracle_candidate':glob,'groups':dict(groups),'hits':dict(hits),
      'max_original_probability_error':maxmatch,'stage2_percent':83,'posthoc_only':True}
    dump('COMPONENTS.json',events);dump('LODO_SELECTION.json',selrecords);dump('DOCUMENT_SCORES.json',document_scores);dump('RESULT.json',result)
    assert all(sha(p)==read(HERE/'START.json')['protected'][str(p)] for p in paths)
    print(json.dumps(result))
if __name__=='__main__':main()
