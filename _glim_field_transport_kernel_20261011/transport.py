"""Exact discrete probability transport; no model training or embeddings."""
FIELDS=((37,58),(23,37),(0,23))
MASKS=tuple(((1<<(hi-lo))-1)<<lo for lo,hi in FIELDS)
FULL=(1<<58)-1

class Codec:
    def __init__(self,book):
        self.words=tuple(book['native58'])
        self.inverse={w:i for i,w in enumerate(self.words)}
        if len(self.words)!=11172 or len(self.inverse)!=11172:raise ValueError('codec cardinality')
        self.values=(book['cho_values'],book['jung_values'],book['jong_values'])
        for i,w in enumerate(self.words):
            expected=(self.values[0][i//588]<<37)|(self.values[1][i//28%21]<<23)|self.values[2][i%28]
            if w!=expected:raise ValueError('codec field assembly')

    def program(self,subset,anchor):
        if subset not in range(8) or anchor not in self.inverse:raise ValueError('illegal program')
        mask=0
        for f in range(3):
            if subset>>f&1:mask|=MASKS[f]
        return mask,anchor&mask

    def apply(self,word,program):
        if word not in self.inverse:raise ValueError('illegal donor')
        mask,insert=program
        return (word&(FULL^mask))|insert

    def push(self,mass,program):
        if len(mass)!=11172 or any(not isinstance(v,int) or v<0 for v in mass):raise ValueError('invalid donor mass')
        out=[0]*11172
        for w,value in zip(self.words,mass):out[self.inverse[self.apply(w,program)]]+=value
        return out

    def index(self,mass,program):
        mask,insert=program;groups={}
        for w,v in zip(self.words,mass):
            key=w&(FULL^mask);groups[key]=groups.get(key,0)+v
        return groups

    def query(self,word,program,index):
        if word not in self.inverse:raise ValueError('illegal query')
        mask,insert=program
        return 0 if word&mask!=insert else index.get(word&(FULL^mask),0)

def compose(first,second):
    a,x=first;b,y=second
    return a|b,(x&(FULL^b))|y

def integer_copy(i,subset,anchor_index):
    donor=[i//588,i//28%21,i%28]
    source=[anchor_index//588,anchor_index//28%21,anchor_index%28]
    for f in range(3):
        if subset>>f&1:donor[f]=source[f]
    return donor[0]*588+donor[1]*28+donor[2]
