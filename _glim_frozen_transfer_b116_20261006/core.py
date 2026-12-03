"""Public document snapshot and frozen B115 inference; no training entry point."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import hashlib,importlib.util,json,re
from pathlib import Path
from html.parser import HTMLParser
import numpy as np

H=Path(__file__).resolve().parent;ROOT=H.parent;P=ROOT/'_glim_prefix_use_b115_20261006'
EOS=0x110000;START=0x110001;NAMES=['R','FIXED','GLOBAL','SUPPORT']
VOID={'area','base','br','col','embed','hr','img','input','link','meta','param','source','track','wbr'}
BLOCK={'p','div','li','h1','h2','h3','h4','h5','h6','blockquote','section','article','tr'}
SKIP={'figure','figcaption','img','script','style','iframe','video','audio','noscript','button'}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(n,v):
    p=H/n;assert not p.exists(),str(p);b=(json.dumps(v,ensure_ascii=False,indent=2)+'\n').encode('utf-8')
    assert len(b)<=64*1024**2;p.write_bytes(b)
def verify():
    for row in load(H/'LOCK.json')['files']:assert sha(row['path'])==row['sha256'],row['path']
class Node:
    def __init__(self,tag='',attrs=None):self.tag=tag;self.attrs=dict(attrs or []);self.children=[]
class Tree(HTMLParser):
    def __init__(self):super().__init__(convert_charrefs=True);self.root=Node();self.stack=[self.root]
    def handle_starttag(self,tag,attrs):
        node=Node(tag,attrs);self.stack[-1].children.append(node)
        if tag not in VOID:self.stack.append(node)
    def handle_startendtag(self,tag,attrs):self.handle_starttag(tag,attrs);self.handle_endtag(tag)
    def handle_endtag(self,tag):
        for i in range(len(self.stack)-1,0,-1):
            if self.stack[i].tag==tag:self.stack=self.stack[:i];break
    def handle_data(self,text):self.stack[-1].children.append(text)
def nodes(node):
    yield node
    for ch in node.children:
        if isinstance(ch,Node):yield from nodes(ch)
def classes(node):return set(node.attrs.get('class','').split())
def visible(node):
    if isinstance(node,str):return node
    if node.tag in SKIP or 'imageWrap' in classes(node):return ''
    s=''.join(visible(v) for v in node.children)
    return s+('\n' if node.tag in BLOCK or node.tag=='br' else '\t' if node.tag in {'td','th'} else '')
def clean_visible(text):return '\n'.join(line.strip() for line in text.splitlines() if line.strip())
def parse_article(raw):
    tree=Tree();tree.feed(raw);allnodes=list(nodes(tree.root));bodies=[n for n in allnodes if 'view_cont' in classes(n)]
    assert len(bodies)==1,'Body selector must match exactly once'
    body=clean_visible(visible(bodies[0]))
    title=next((n.attrs['content'] for n in allnodes if n.tag=='meta' and n.attrs.get('property')=='og:title'),'')
    variety=next((n for n in allnodes if 'variety' in classes(n)),None);assert variety is not None
    date=re.search(r'\b(20\d\d\.\d\d\.\d\d)\b',visible(variety));assert date is not None
    license_text='텍스트에 한하여 공공누리 제1유형(출처표시)의 조건'
    plain=visible(tree.root);type1=license_text in plain and any(n.tag=='img' and n.attrs.get('src','').endswith('/open_type_01.png') for n in allnodes)
    return {'title':title,'date':date.group(1),'body':body,'type1_text_marker':type1,'license_marker':license_text if type1 else None}
def list_ids(raw):
    tree=Tree();tree.feed(raw);out=set()
    for n in nodes(tree.root):
        if n.tag!='a':continue
        m=re.fullmatch(r'(?:https://www\.korea\.kr)?/news/policyNewsView\.do\?newsId=(\d+)(?:&[^\s]*)?',n.attrs.get('href',''))
        if m:out.add(int(m.group(1)))
    return out
def norm(text):return ''.join(text.split())
def grams(text):
    t=norm(text);return {t[i:i+5] for i in range(max(0,len(t)-4))}
def paragraphs(text):return {norm(line) for line in text.splitlines() if len(norm(line))>=80}
def overlap(a,b):return len(a&b)/len(a|b) if a or b else 1.
def old_documents():
    with np.load(ROOT/'_glim_natural_transport_b71_20261003'/'TRAIN_ROWS.npz') as z:
        return {int(d):''.join(chr(int(y)) for y in z['y'][z['doc']==d] if y!=EOS) for d in sorted(set(z['doc']))}
def select_documents(candidates,old):
    known=[(norm(t),grams(t),paragraphs(t)) for t in old.values()];chosen=[];decision=[]
    for row in candidates:
        reasons=[];body=row.get('body','');body_norm=norm(body)
        if row.get('error'):reasons.append('FETCH_OR_PARSE_ERROR')
        else:
            if not '2026.09.01'<=row['date']<='2026.10.06':reasons.append('DATE')
            if not row['type1_text_marker']:reasons.append('TEXT_LICENSE_MARKER')
            if not 500<=len(body)<=8000:reasons.append('LENGTH')
            if not body or sum('가'<=ch<='힣' for ch in body)/len(body)<.3:reasons.append('HANGUL_RATIO')
        if not reasons:
            g=grams(body);p=paragraphs(body)
            for tt,gg,pp in known:
                if body_norm==tt or p&pp or overlap(g,gg)>=.35:reasons.append('DUPLICATE');break
            if not reasons:
                if len(chosen)<16:chosen.append(row);known.append((body_norm,g,p))
                else:reasons.append('AFTER_FIRST_16')
        decision.append({'news_id':row['news_id'],'selected':not reasons,'reasons':reasons,'body_chars':len(body)})
    return chosen,decision
def frozen():
    sp=importlib.util.spec_from_file_location('b116_frozen',P/'core.py');m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
    codec=m.initialize();assert json.loads(json.dumps(codec))==load(P/'CODEC.json')
    for n,v in load(P/'MODEL_FREEZE.json').items():assert sha(P/(n+'.json'))==v
    tables=m.parent.parent_unjson(load(P/'BASE_PARENT.json'))
    shared={k:m.chain.compile_hist(dict(hist)) for k,hist in load(P/'BASE_SHARED.json')}
    support={m.parent.immutable(k):n for k,n in load(P/'BASE_SUPPORT.json')}
    projected=m.chain.prepare_parent(tables);gate=load(P/'MODEL.json')['final_gate']
    return m,(tables,shared,support,projected),gate
def score(rows,prob):
    bits=-np.log2(prob);total=bits.sum(axis=0);ds=sorted(set(map(int,rows[:,0])))
    bydoc={str(d):bits[rows[:,0]==d].sum(axis=0).tolist() for d in ds};db=np.asarray(list(bydoc.values()))
    rng=np.random.default_rng(11602);boot=db[rng.integers(0,len(ds),size=(2000,len(ds)))].sum(axis=1)
    ci=np.quantile(boot[:,:3].min(axis=1)-boot[:,3],[.025,.975]).tolist();gain=(total[:3]-total[3])/len(rows)
    bins=np.where(rows[:,4]==0,0,np.where(rows[:,4]<4,1,np.where(rows[:,4]<16,2,3)))
    groups={str(i):{'symbols':int(sum(bins==i)),'bits':bits[bins==i].sum(axis=0).tolist()} for i in range(4)}
    return {'models':NAMES,'symbols':len(rows),'bits':total.tolist(),'bpc':(total/len(rows)).tolist(),'support_vs_reference_bpc':gain.tolist(),
            'doc_bits':bydoc,'strongest_doc_ci':ci,'support_bins':groups,'quality_gate':bool(np.all(gain>=.002) and ci[0]>0)}
