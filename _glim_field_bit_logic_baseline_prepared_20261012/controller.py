"""Fixed logical bit predicates; no per-glyph learned embedding lookup."""
import math

class BitLogicController:
    def __init__(self,basis,theta):
        if len(theta)!=352 or not all(math.isfinite(v) for v in theta):raise ValueError('COEFFICIENTS')
        self.theta=tuple(theta);self.masks=[]
        for name,shift,size in (('CHO',37,19),('JUNG',23,21),('JONG',0,28)):
            masks=basis[name]['selected_field_masks']
            if len(masks)!=size or masks[0]!=0:raise ValueError('BASIS_ARITY')
            self.masks.extend(mask<<shift for mask in masks[1:])
        if len(self.masks)!=65:raise ValueError('CONDITION_COUNT')

    def active(self,atom):
        if atom is None:category=0
        elif type(atom)==int and 0<=atom<2**58:
            return [i for i,mask in enumerate(self.masks) if atom&mask==mask]+[66]
        elif atom==('EOS',):category=3
        elif isinstance(atom,tuple) and len(atom)==2 and atom[0]=='U':category=2 if chr(atom[1]).isspace() else 4
        else:raise ValueError('OBSERVATION')
        return [65+category]

    def slot_effect(self,base,atom):
        return math.fsum(self.theta[base+i] for i in self.active(atom))

    def logits(self,history,current):
        last=history[-1] if history else None;older=history[-2] if len(history)>1 else None
        read=math.fsum((self.theta[0],self.slot_effect(1,last),self.slot_effect(71,older)))
        write=math.fsum((self.theta[141],self.slot_effect(142,current),self.slot_effect(212,last),self.slot_effect(282,older)))
        return read,write

    def probabilities(self,history,current):
        def sigmoid(z):
            if z>=0:return 1/(1+math.exp(-z))
            e=math.exp(z);return e/(1+e)
        return tuple(sigmoid(v) for v in self.logits(history,current))
