import hashlib,json,re,sys
from collections import defaultdict
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from glim_encoder import encode_syllable
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def role(c):
    n=ord(c)-44032
    q,j=divmod(n,28);a,v=divmod(q,21)
    return a,v,j
def main():
    lock=json.loads((HERE/'LOCK.json').read_text(encoding='utf8'))
    for name,digest in lock['inputs'].items():assert sha(ROOT/name)==digest
    for name,digest in lock['code'].items():assert sha(HERE/name)==digest
    result=json.loads((HERE/'RESULT.json').read_text(encoding='utf8'))
    stored=json.loads((HERE/'TRAIN_PROGRAMS.json').read_text(encoding='utf8'))
    indices=json.loads((ROOT/'_glim_natural_transport_b71_20261003/REGISTRY.json').read_text(encoding='utf8'))['TRAIN_docs']
    expected=defaultdict(list);nc=np=nm=0
    with (ROOT/'_glim_natural_source_b25_20261001/FIT.jsonl').open(encoding='utf8') as f:
        for di,line in enumerate(f):
            if di not in indices:continue
            text='\n'.join(json.loads(line)['forms']);history=[];offset=0
            pieces=re.split(r'(\s)',text)
            for j in range(0,len(pieces),2):
                word=pieces[j];nc+=1
                if word and re.fullmatch('[가-힣]+',word):
                    for d in range(1,min(8,len(history))+1):
                        src=history[-d];np+=1
                        if len(src)!=len(word):continue
                        for back in (1,2):
                            at=len(src)-back
                            if at<2 or src[at]==word[at]:continue
                            if src[:at]!=word[:at] or src[at+1:]!=word[at+1:]:continue
                            a,b=role(src[at]),role(word[at]);changed=tuple(k for k in (0,1,2) if a[k]!=b[k])
                            if len(changed) not in (1,2):continue
                            key=(back,changed,tuple(a[k] for k in changed),tuple(b[k] for k in changed))
                            expected[key].append([di,offset,d,src,word,src[:at],src[at]])
                            nm+=1
                    history.append(word)
                offset+=len(word)+(len(pieces[j+1]) if j+1<len(pieces) else 0)
            assert offset==len(text)
    assert len(expected)==len(stored)
    nqualified=0
    for rec in stored:
        raw=rec['key'];key=(raw[0],tuple(raw[1]),tuple(raw[2]),tuple(raw[3]))
        rows=expected[key]
        assert rows==rec['rows']
        roots=sorted({r[5] for r in rows});docs=sorted({r[0] for r in rows});glyphs=sorted({r[6] for r in rows})
        assert [roots,docs,glyphs]==[rec['roots'],rec['docs'],rec['glyphs']]
        q=len(roots)>=3 and len(docs)>=2 and len(glyphs)>=2
        assert q==rec['qualified'];nqualified+=q
    assert result['counts']==dict(chunks=nc,causal_source_target_pairs=np,matched_pairs=nm)
    assert result['qualified_programs']==nqualified
    assert result['verdict']==('INPUT_INVALID_IN_FIXED_PROGRAM_LANGUAGE' if not nqualified else 'TRAIN_GATE_PASS_PREDICTION_REQUIRED')
    # Independent Unicode arithmetic against all actual canonical field fragments.
    fields=((37,58,19,588),(23,37,21,28),(0,23,28,1))
    frag=[[(int(encode_syllable(chr(44032+i*s)),2)>>lo)&((1<<(hi-lo))-1) for i in range(z)] for lo,hi,z,s in fields]
    for n in range(11172):
        c=chr(44032+n);w=int(encode_syllable(c),2);rs=role(c)
        assembled=0
        for k,(lo,hi,z,s) in enumerate(fields):
            assert ((w>>lo)&((1<<(hi-lo))-1))==frag[k][rs[k]]
            assembled|=frag[k][rs[k]]<<lo
        assert assembled==w
    report=dict(status='PASS',TRAIN_docs=len(indices),raw_programs=len(stored),independent_causal_pairs=np,independent_program_matches=nm,all_codec_glyphs=11172,qualified=nqualified,result_sha256=sha(HERE/'RESULT.json'),scope='TRAIN-only discovery and gate; no EVAL/prediction/structural superiority')
    (HERE/'AUDIT.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8');print(json.dumps(report))
if __name__=='__main__':main()
