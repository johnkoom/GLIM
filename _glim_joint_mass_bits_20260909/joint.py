"""Exact joint-frequency bit planes and two strong scalar controls."""
import io
import struct
import sys
from pathlib import Path

PREV=Path(__file__).resolve().parent.parent/'_glim_natural_soft_rules_20260909'
sys.path.insert(0,str(PREV))
from core import Codec

BIT_NAMES=('TRUE58','JAMO15','ID14','SHUFFLE58')


def roles(y): return y//588,y//28%21,y%28
def scalar(predicate): return predicate[0]*588+predicate[1]*28+predicate[2]


class Scan:
    name='SCAN'
    def __init__(self): self.rows={}; self.totals={}
    def add(self,context,y,delta=1):
        row=self.rows.setdefault(context,{})
        if y not in row: row[y]=[*roles(y),0]
        row[y][3]+=delta
        self.totals[context]=self.totals.get(context,0)+delta
    def prepare(self,context,predicate): return context,predicate
    def mass_prepared(self,query):
        context,p=query
        row=self.rows.get(context,{})
        if p==(None,None,None): return self.totals.get(context,0)
        if None not in p: return row.get(scalar(p),(0,0,0,0))[3]
        a,b,c=p
        return sum(n for i,j,k,n in row.values() if (a is None or i==a) and
                   (b is None or j==b) and (c is None or k==c))
    def mass(self,context,predicate): return self.mass_prepared((context,predicate))
    def unpack_counts(self): return {k:{y:v[3] for y,v in r.items()} for k,r in self.rows.items()}
    def payload(self):
        counts=self.unpack_counts()
        width=max(1,(max(n for r in counts.values() for n in r.values()).bit_length()+7)//8)
        out=bytearray(struct.pack('<4sIB',b'SCN1',len(counts),width))
        for (g,x),row in sorted(counts.items()):
            out+=struct.pack('<BHH',g,x,len(row))
            for y,n in sorted(row.items()): out+=struct.pack('<H',y)+n.to_bytes(width,'little')
        return bytes(out)


class Cube:
    name='CUBE'
    def __init__(self): self.rows={}
    def add(self,context,y,delta=1):
        row=self.rows.setdefault(context,{})
        r=roles(y)
        for mask in range(8):
            p=tuple(r[b] if mask>>b&1 else None for b in range(3))
            row[p]=row.get(p,0)+delta
    def prepare(self,context,predicate): return context,predicate
    def mass_prepared(self,query):
        c,p=query
        row=self.rows.get(c)
        return 0 if row is None else row.get(p,0)
    def mass(self,context,predicate):
        row=self.rows.get(context)
        return 0 if row is None else row.get(predicate,0)
    def unpack_counts(self):
        return {k:{scalar(p):n for p,n in r.items() if None not in p} for k,r in self.rows.items()}
    def payload(self):
        width=max(1,(max(n for r in self.rows.values() for n in r.values()).bit_length()+7)//8)
        out=bytearray(struct.pack('<4sIB',b'CUB1',len(self.rows),width))
        for (g,x),row in sorted(self.rows.items()):
            out+=struct.pack('<BHH',g,x,len(row))
            for p,n in row.items():
                out+=bytes(255 if v is None else v for v in p)+n.to_bytes(width,'little')
        return bytes(out)


class BitRow:
    def __init__(self):
        self.keys=[]; self.slots={}; self.planes=[]
        self.postings=[{},{},{}]; self.total=0
    def add(self,code,field_values,delta=1):
        assert isinstance(delta,int) and delta>0
        slot=self.slots.get(code)
        if slot is None:
            slot=len(self.keys); self.slots[code]=slot; self.keys.append(code)
            bit=1<<slot
            for post,value in zip(self.postings,field_values): post[value]=post.get(value,0)|bit
        bit=1<<slot
        carry=0; k=0
        while delta or carry:
            if k==len(self.planes): self.planes.append(0)
            a=self.planes[k]; b=bit if delta&1 else 0
            p=a^b
            self.planes[k]=p^carry
            carry=(a&b)|(p&carry)
            delta>>=1; k+=1
        # Compute the new total from exact planes; caller adds the original delta.
    def point(self,slot): return sum(((v>>slot)&1)<<k for k,v in enumerate(self.planes))
    def mass(self,predicate):
        if predicate==(None,None,None): return self.total
        selected=None
        for post,value in zip(self.postings,predicate):
            if value is None: continue
            bits=post.get(value,0)
            selected=bits if selected is None else selected&bits
            if not selected: return 0
        return sum((selected&plane).bit_count()<<k for k,plane in enumerate(self.planes))


class BitLedger:
    def __init__(self,name):
        self.name=name; self.codec=Codec(name); self.rows={}
        self.code_bytes=8 if self.codec.width==58 else 2
        self.role_bytes=4 if self.codec.width==58 else 1
    def fields_from_code(self,code):
        if self.name=='TRUE58': return code>>37,(code>>23)&16383,code&8388607
        if self.name=='JAMO15': return code>>10,(code>>5)&31,code&31
        y=self.codec.decode(code)
        assert y is not None
        return self.field_keys(roles(y))
    def field_keys(self,predicate):
        if self.codec.width<58: return predicate
        return tuple(None if v is None else self.codec.parts[k][v] for k,v in enumerate(predicate))
    def add(self,context,y,delta=1):
        group,x=context
        key=group,self.codec.encode(x)
        code=self.codec.encode(y)
        row=self.rows.get(key)
        if row is None: row=BitRow(); self.rows[key]=row
        row.add(code,self.fields_from_code(code),delta)
        row.total+=delta
    def prepare(self,context,predicate):
        point=self.codec.encode(scalar(predicate)) if None not in predicate else None
        return (context[0],self.codec.encode(context[1])),self.field_keys(predicate),point
    def mass_prepared(self,query):
        key,p,point=query
        row=self.rows.get(key)
        if row is None: return 0
        if point is not None:
            slot=row.slots.get(point)
            return 0 if slot is None else row.point(slot)
        return row.mass(p)
    def mass(self,context,predicate): return self.mass_prepared(self.prepare(context,predicate))
    def unpack_counts(self):
        return {(g,self.codec.decode(x)):{self.codec.decode(y):r.point(i) for i,y in enumerate(r.keys)}
                for (g,x),r in self.rows.items()}
    def merge(self,other):
        assert self.name==other.name
        # Align by actual character identities. No equivalence of unrelated local slots.
        for (g,x),row in other.rows.items():
            context=g,self.codec.decode(x)
            for i,y in enumerate(row.keys): self.add(context,self.codec.decode(y),row.point(i))
    def payload(self):
        codec=self.codec.payload()
        out=bytearray(struct.pack('<4sBII',b'BSI1',BIT_NAMES.index(self.name),len(self.rows),len(codec)))
        out+=codec
        for (g,x),row in sorted(self.rows.items()):
            n=len(row.keys); m=(n+7)//8
            out+=struct.pack('<B',g)+x.to_bytes(self.code_bytes,'little')
            out+=struct.pack('<HBQ',n,len(row.planes),row.total)
            for key in row.keys: out+=key.to_bytes(self.code_bytes,'little')
            for plane in row.planes: out+=plane.to_bytes(m,'little')
            for post in row.postings:
                out+=struct.pack('<B',len(post))
                for value,bits in sorted(post.items()):
                    out+=value.to_bytes(self.role_bytes,'little')+bits.to_bytes(m,'little')
        return bytes(out)
    @classmethod
    def reload(cls,data):
        stream=io.BytesIO(data)
        magic,which,nrows,clen=struct.unpack('<4sBII',stream.read(13))
        assert magic==b'BSI1'
        model=cls(BIT_NAMES[which])
        assert stream.read(clen)==model.codec.payload()
        for _ in range(nrows):
            g=stream.read(1)[0]; x=int.from_bytes(stream.read(model.code_bytes),'little')
            n,k,total=struct.unpack('<HBQ',stream.read(11)); m=(n+7)//8
            row=BitRow(); row.total=total
            row.keys=[int.from_bytes(stream.read(model.code_bytes),'little') for _ in range(n)]
            row.slots={key:i for i,key in enumerate(row.keys)}
            row.planes=[int.from_bytes(stream.read(m),'little') for _ in range(k)]
            for post in row.postings:
                for _ in range(stream.read(1)[0]):
                    value=int.from_bytes(stream.read(model.role_bytes),'little')
                    post[value]=int.from_bytes(stream.read(m),'little')
            model.rows[g,x]=row
        assert not stream.read(1)
        return model


def object_bytes(obj):
    seen=set()
    def walk(o):
        if id(o) in seen: return 0
        seen.add(id(o)); n=sys.getsizeof(o)
        if isinstance(o,dict): return n+sum(walk(k)+walk(v) for k,v in o.items())
        if isinstance(o,(list,tuple,set)): return n+sum(walk(v) for v in o)
        if hasattr(o,'__dict__'): return n+walk(o.__dict__)
        return n
    return walk(obj)
