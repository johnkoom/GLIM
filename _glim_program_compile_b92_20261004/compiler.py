"""Same supplied B91 programs: compiled canonical fields versus Hangul indices."""
import base_v2 as b
import sys,time

def reachable_bytes(obj):
    seen=set()
    def visit(x):
        if id(x) in seen:return 0
        seen.add(id(x));size=sys.getsizeof(x)
        if isinstance(x,dict):size+=sum(visit(k)+visit(v) for k,v in x.items())
        elif isinstance(x,(list,tuple,set)):size+=sum(visit(y) for y in x)
        return size
    return visit(obj)

class Engine:
    def __init__(self,kind,jobs):
        start=time.perf_counter();self.kind=kind;self.cache={};self.inverse={};self.forward={}
        if kind=='NATIVE':
            for i in range(11172):
                glyph=chr(0xac00+i);bits=int(b.p.tilt.enc.encode_syllable(glyph),2)
                assert bits not in self.inverse
                self.inverse[bits]=glyph;self.forward[glyph]=bits
        self.jobs=[]
        for prog,swap in jobs:
            family,a,donor,*args=prog
            if family=='FIELD':
                ap,bp,mask=args
                bitmask=sum((((1<<width)-1)<<shift) for k,(shift,width,_) in enumerate(b.p.tilt.FIELDS.values()) if mask&(1<<k))
                self.jobs.append((family,a,donor,ap,bp,mask,bitmask,swap))
            else:
                remove,take=args;self.jobs.append((family,a,donor,remove,take,0,0,swap))
        self.build_seconds=time.perf_counter()-start
    def clear(self):self.cache.clear()
    def prepare(self,sources):
        codes=[];eligible=[]
        for word in sources:
            good=1<=len(word)<=16 and all('가'<=c<='힣' for c in word);eligible.append(good)
            if not good:codes.append(None);continue
            if word not in self.cache:
                self.cache[word]=tuple(self.forward[c] for c in word) if self.kind=='NATIVE' else tuple(ord(c)-0xac00 for c in word)
            codes.append(self.cache[word])
        return sources,codes,eligible
    def execute_prepared(self,prepared):
        source,codes,eligible=prepared;n=len(source)
        outputs=[source[j] if j<n else None for j in range(8)];shared={}
        for family,a,original,x,y,mask,bitmask,swap in self.jobs:
            if n<3 or a>=n or original>=n or a==original or not eligible[a] or not eligible[original]:
                outputs.append(None);continue
            if family=='SPLICE' and (len(source[a])<=x or len(source[original])<y):
                outputs.append(None);continue
            donor=original
            if swap:
                available=[j for j in range(n) if j!=a and eligible[j] and (family!='SPLICE' or len(source[j])>=y)]
                donor=available[(available.index(original)+1)%len(available)]
            key=(family,a,donor,x,y,mask)
            if key not in shared:
                left,right=source[a],source[donor]
                if family=='FIELD':
                    i=0 if x=='FIRST' else len(left)-1;j=0 if y=='FIRST' else len(right)-1
                    v,u=codes[a][i],codes[donor][j]
                    if self.kind=='NATIVE':
                        assembled=(v&~bitmask)|(u&bitmask);glyph=self.inverse[assembled]
                    else:
                        cho=u//588 if mask&1 else v//588
                        jung=u//28%21 if mask&2 else v//28%21
                        jong=u%28 if mask&4 else v%28
                        glyph=chr(0xac00+588*cho+28*jung+jong)
                    shared[key]=left[:i]+glyph+left[i+1:]
                else:
                    prefix=codes[a][:-x] if x else codes[a]
                    native_result=prefix+codes[donor][-y:]
                    # Native span concatenation remains explicit; unchanged Unicode
                    # address pieces correspond to those exact same source spans.
                    result=(left[:-x] if x else left)+right[-y:]
                    assert len(native_result)==len(result)
                    shared[key]=result
            outputs.append(shared[key])
        return outputs
    def execute(self,sources):return self.execute_prepared(self.prepare(sources))
    def memory(self):
        return {'reachable_python_bytes':reachable_bytes((self.forward,self.inverse,self.jobs,self.cache)),
                'glyph_index_python_bytes':reachable_bytes((self.forward,self.inverse)),
                'program_python_bytes':reachable_bytes(self.jobs),'source_cache_python_bytes':reachable_bytes(self.cache),
                'source_cache_unique_words':len(self.cache),
                'logical_source_glyph_payload_bytes':sum(len(v) for v in self.cache.values())*(8 if self.kind=='NATIVE' else 2),
                'logical_index_payload_bytes':11172*(8+2) if self.kind=='NATIVE' else 0,
                'note':'Reachable subtotals overlap shared objects; do not add. Logical payload excludes Python/index overhead.'}
