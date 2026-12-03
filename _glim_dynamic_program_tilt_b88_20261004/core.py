"""Finite dynamic word-support tilt. No natural parent or rule learner yet."""
import hashlib, importlib.util, json, math
from pathlib import Path

H = Path(__file__).resolve().parent
ROOT = H.parent
spec = importlib.util.spec_from_file_location('b88_encoder', ROOT/'glim_encoder.py')
enc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(enc)
EOS = 0x110000
FIELDS = {'CHO': (37,21,19), 'JUNG': (23,14,21), 'JONG': (0,23,28)}

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(n,v): (H/n).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def load(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def verify():
    for e in load(H/'LOCK.json')['files']:
        assert sha(e['path']) == e['sha256'], e['path']

def compile_word(word):
    if not word or not all('가'<=c<='힣' for c in word): return None
    return tuple(int(enc.encode_syllable(c),2) for c in word)

def literal(native):
    return ''.join(enc.decode_syllable(format(x,'058b')) for x in native)

def field_patch(field,value):
    shift,width,limit = FIELDS[field]
    assert 0<=value<limit
    glyph = chr(0xac00 + (588*value if field=='CHO' else 28*value if field=='JUNG' else value))
    mask = ((1<<width)-1)<<shift
    return mask, int(enc.encode_syllable(glyph),2)&mask

def execute(native_sources,program):
    source,position,field,value=program
    if not 0<=source<len(native_sources): return None
    source_word=native_sources[source]
    if source_word is None: return None
    if field=='IDENTITY': return source_word
    position=len(source_word)-1 if position=='LAST' else position
    if not isinstance(position,int) or not 0<=position<len(source_word): return None
    mask,patch=field_patch(field,value)
    result=list(source_word)
    result[position]=(result[position]&~mask)|patch
    return tuple(result)

def outputs(source_words,programs):
    sources=[compile_word(w) for w in source_words]
    results=[execute(sources,p) for p in programs]
    return [None if n is None else literal(n) for n in results],results

def logsumexp(values):
    values=list(values)
    top=max(values)
    if top==-math.inf: return top
    return top+math.log(math.fsum(math.exp(v-top) for v in values))

def prepare(parent_atoms,output_words):
    """parent_atoms are (word,boundary,probability); production must query R."""
    assert all(p>=0 for _,_,p in parent_atoms)
    assert abs(math.fsum(p for _,_,p in parent_atoms)-1)<1e-12
    assert len({(w,d) for w,d,_ in parent_atoms})==len(parent_atoms)
    distinct=sorted({w for w in output_words if w is not None})
    marginal={w:math.fsum(p for x,_,p in parent_atoms if x==w) for w in distinct}
    # Sum outside atoms directly; 1 - sum(marginal) can lose tiny positive rest.
    rest=math.fsum(p for w,_,p in parent_atoms if w not in marginal)
    return {'outputs':output_words,'marginal':marginal,'rest':rest}

def scores(theta,prepared):
    return {w:math.fsum(t for t,x in zip(theta,prepared['outputs']) if x==w)
            for w in prepared['marginal']}

def lognormalizer(theta,prepared):
    score=scores(theta,prepared)
    terms=[math.log(prepared['rest'])] if prepared['rest']>0 else []
    terms += [math.log(p)+score[w] for w,p in prepared['marginal'].items() if p>0]
    assert terms
    return logsumexp(terms)

def logprob(word,boundary,parent_probability,theta,prepared):
    # boundary-independent features: parent joint boundary law is retained.
    if parent_probability==0: return -math.inf
    return math.log(parent_probability)+scores(theta,prepared).get(word,0)-lognormalizer(theta,prepared)

def nll_gradient(word,parent_probability,theta,prepared,ridge=0):
    z=lognormalizer(theta,prepared);score=scores(theta,prepared)
    loss=-math.log(parent_probability)-score.get(word,0)+z+ridge/2*math.fsum(x*x for x in theta)
    grad=[]
    for t,x in zip(theta,prepared['outputs']):
        if x is None: grad.append(ridge*t);continue
        p=prepared['marginal'][x]
        expectation=math.exp(math.log(p)+score[x]-z) if p else 0
        grad.append(expectation-int(x==word)+ridge*t)
    return loss,grad

def fixtures():
    programs=[[0,0,'IDENTITY',0],[0,0,'IDENTITY',0],[0,0,'CHO',5],
              [0,'LAST','JONG',1],[0,99,'JUNG',4]]
    result=[]
    for source,changed,coda,other in [('가나','라나','가낙','나나'),('다마','라마','다막','다다'),('abc','라나','가낙','나나')]:
        atoms=[(source,32,.13),(source,10,.07),(changed,32,.20),(coda,10,.10),
               ('?!',32,.05),('',EOS,.15),(other,EOS,.30)]
        result.append({'sources':[source],'programs':programs,'atoms':atoms})
    return result
