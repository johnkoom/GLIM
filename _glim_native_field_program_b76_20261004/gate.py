import hashlib,json,sys
from collections import defaultdict
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from glim_encoder import encode_syllable
FIELDS=((37,58,19,588),(23,37,21,28),(0,23,28,1))

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,data):(HERE/name).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
def han(w):return bool(w) and all(0xac00<=ord(c)<=0xd7a3 for c in w)
def roles(c):
    i=ord(c)-0xac00
    return (i//588,(i//28)%21,i%28)
def chunks(text):
    start=0
    for pos,c in enumerate(text):
        if c.isspace():
            yield start,text[start:pos],c
            start=pos+1
    yield start,text[start:],'<EOS>'

def discover(docs,indices):
    words=[int(encode_syllable(chr(0xac00+i)),2) for i in range(11172)]
    inverse={w:chr(0xac00+i) for i,w in enumerate(words)}
    fragments=[tuple((int(encode_syllable(chr(0xac00+k*stride)),2)>>lo)&((1<<(hi-lo))-1) for k in range(size)) for lo,hi,size,stride in FIELDS]
    evidence=defaultdict(list)
    total=pairs=matches=0
    for di in indices:
        text='\n'.join(docs[di]['forms']);history=[]
        for offset,target,end in chunks(text):
            total+=1
            if han(target):
                for distance,source in enumerate(reversed(history[-8:]),1):
                    pairs+=1
                    if len(source)!=len(target):continue
                    changed=[i for i,(a,b) in enumerate(zip(source,target)) if a!=b]
                    if len(changed)!=1:continue
                    at=changed[0];back=len(source)-at
                    if back not in (1,2) or at<2:continue
                    a,b=source[at],target[at];ra,rb=roles(a),roles(b)
                    field=tuple(k for k in range(3) if ra[k]!=rb[k])
                    if len(field) not in (1,2):continue
                    key=(back,field,tuple(ra[k] for k in field),tuple(rb[k] for k in field))
                    native=words[ord(a)-0xac00]
                    for k in field:
                        lo,hi,_,_=FIELDS[k];mask=((1<<(hi-lo))-1)<<lo
                        assert ((native&mask)>>lo)==fragments[k][ra[k]]
                        native=(native&~mask)|(fragments[k][rb[k]]<<lo)
                    assert inverse[native]==b
                    evidence[key].append([di,offset,distance,source,target,source[:at],a])
                    matches+=1
                history.append(target)
    assert len(evidence)<=512,'RAW_CANDIDATE_CAP'
    rules=[]
    for key,rows in sorted(evidence.items()):
        roots=sorted({r[5] for r in rows});docids=sorted({r[0] for r in rows});glyphs=sorted({r[6] for r in rows})
        qualified=len(roots)>=3 and len(docids)>=2 and len(glyphs)>=2
        rules.append(dict(key=key,rows=rows,roots=roots,docs=docids,glyphs=glyphs,qualified=qualified))
    return rules,dict(chunks=total,causal_source_target_pairs=pairs,matched_pairs=matches)

def main():
    lock=json.loads((HERE/'LOCK.json').read_text(encoding='utf8'))
    for name,digest in lock['inputs'].items():assert sha(ROOT/name)==digest
    for name,digest in lock['code'].items():assert sha(HERE/name)==digest
    registry=json.loads((ROOT/'_glim_natural_transport_b71_20261003/REGISTRY.json').read_text(encoding='utf8'))
    ids=registry['TRAIN_docs']
    # Other JSON lines are not parsed. Only TRAIN text enters discovery.
    docs={}
    with (ROOT/'_glim_natural_source_b25_20261001/FIT.jsonl').open(encoding='utf8') as f:
        for i,line in enumerate(f):
            if i in ids:docs[i]=json.loads(line)
    rules,counts=discover(docs,ids)
    accepted=[r for r in rules if r['qualified']]
    thresholds=dict(root3=sum(len(r['roots'])>=3 for r in rules),doc2=sum(len(r['docs'])>=2 for r in rules),glyph2=sum(len(r['glyphs'])>=2 for r in rules),root3_doc2=sum(len(r['roots'])>=3 and len(r['docs'])>=2 for r in rules))
    save('TRAIN_PROGRAMS.json',rules)
    save('RESULT.json',dict(verdict='INPUT_INVALID_IN_FIXED_PROGRAM_LANGUAGE' if not accepted else 'TRAIN_GATE_PASS_PREDICTION_REQUIRED',TRAIN_docs=ids,counts=counts,raw_programs=len(rules),qualified_programs=len(accepted),threshold_counts=thresholds,EVAL_accessed=False,prediction_executed=False,lock_sha256=sha(HERE/'LOCK.json')))
    print((HERE/'RESULT.json').read_text(encoding='utf8'))

if __name__=='__main__':main()
