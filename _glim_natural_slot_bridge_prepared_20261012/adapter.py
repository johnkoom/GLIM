"""Prepared natural-stream interface; no data loading, fitting or scoring on import."""
from fractions import Fraction as F
from lazy_forward import Joint

EOS=0x110000;START=0x110001;M=1112065
LAYERS=(('U',1),('c1',16),('c2',16),('u',32),('RECENT',32))

def normalized_weights(values,arity):
    weights=tuple(map(F,values))
    if len(weights)!=arity or min(weights)<0 or sum(weights)<=0:
        raise ValueError('CONTROLLER_WEIGHTS')
    total=sum(weights)
    return tuple(v/total for v in weights)

class FrozenParent:
    """Existing frozen count-table parent, with exact point and Han mass.

    Caller supplies document-excluded tables for fitting and frozen train tables
    for checking. This interface does not itself establish provenance.
    """
    def __init__(self,tables,namespace,book):
        codes=tuple(book['native58'])
        if len(codes)!=11172 or len(set(codes))!=11172:
            raise ValueError('CODEC_BIJECTION')
        if any(type(v)!=int or not 0<=v<2**58 for v in codes):
            raise ValueError('CODEC_RANGE')
        self.tables=tables;self.ns=namespace;self.codes=codes;self.han_counts={}

    def atom(self,y):
        if type(y)!=int or not 0<=y<=EOS or 0xD800<=y<=0xDFFF:
            raise ValueError('ILLEGAL_SCALAR')
        if 0xAC00<=y<=0xD7A3: return self.codes[y-0xAC00]
        return ('EOS',) if y==EOS else ('U',y)

    def point_and_han_mass(self,state,y):
        self.atom(y)
        point=F(1,M);mass=F(11172,M)
        for name,alpha in LAYERS:
            if name in ('u','RECENT') and not self.ns['state_active'](state): continue
            key=self.ns['state_key'](state,name)
            counts,total=self.tables[name].get(key,({},0))
            if not total: continue
            identity=(name,key)
            if identity not in self.han_counts:
                if total!=sum(counts.values()) or any(type(n)!=int or n<=0 for n in counts.values()):
                    raise ValueError('COUNT_TABLE_CONTRACT')
                self.han_counts[identity]=sum(n for scalar,n in counts.items() if 0xAC00<=scalar<=0xD7A3)
            point=(counts.get(y,0)+alpha*point)/(total+alpha)
            mass=(self.han_counts[identity]+alpha*mass)/(total+alpha)
        return point,mass

class OnlineDocument:
    def __init__(self,parent,read_controller,write_controller,value_cap=128):
        self.parent=parent;self.read_controller=read_controller;self.write_controller=write_controller
        self.value_cap=value_cap;self.reset()

    def reset(self):
        self.parent_state=(START,START,(),());self.history=();self.joint=Joint();self.closed=False

    def observe(self,y):
        if self.closed: raise ValueError('RESET_REQUIRED_AFTER_EOS')
        atom=self.parent.atom(y);is_han=0xAC00<=y<=0xD7A3
        if is_han and atom not in self.joint.index and len(self.joint.names)>=self.value_cap:
            raise RuntimeError('VALUE_CAP_NO_PRUNING')
        point,mass=self.parent.point_and_han_mass(self.parent_state,y)
        read=normalized_weights(self.read_controller(self.history),3)
        write=normalized_weights(self.write_controller(self.history,atom),4)
        # y is used only to evaluate its probability; read sees the past alone.
        q=self.joint.observe(atom,point,mass,read,write,is_han)
        self.parent_state=self.parent.ns['advance'](self.parent_state,y)
        self.history=(self.history+(atom,))[-2:]
        if y==EOS: self.closed=True
        return q
