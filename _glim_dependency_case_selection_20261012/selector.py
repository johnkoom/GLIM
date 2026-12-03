"""Prepared completed-case selector; no corpus reader, optimizer or prediction."""
from collections import deque,defaultdict

class DependencyCases:
    def __init__(self,alphabet,capacity=256,retrieval_cap=8,posting_cap=8192):
        self.alpha=alphabet;self.capacity=capacity;self.retrieval_cap=retrieval_cap
        self.posting_cap=posting_cap;self.records={};self.order=deque()
        self.postings=defaultdict(dict);self.serial=0;self.entries=0

    @staticmethod
    def literals(text,values):
        out=[];run=False
        for ch in text:
            if ch in values:
                if not run:out.append(('HAN',))
                run=True
            else:out.append(('LITERAL',ch));run=False
        return tuple(out)

    def keys(self,left,right):
        if len(left)+len(right)>32:raise RuntimeError('CASE_LENGTH_CAP')
        shape=(self.literals(left,self.alpha.values),self.literals(right,self.alpha.values))
        out={}
        for i,x in enumerate(left):
            if x not in self.alpha.values:continue
            for j,y in enumerate(right):
                if y not in self.alpha.values:continue
                for field,(a,b) in enumerate(zip(self.alpha.values[x],self.alpha.values[y])):
                    if a==b:out[(shape,field,i,j)]=a
        return out

    def _evict(self):
        while len(self.order)>=self.capacity:
            rid=self.order.popleft();old=self.records.pop(rid)
            for key in old['keys']:
                del self.postings[key][rid];self.entries-=1
                if not self.postings[key]:del self.postings[key]

    def complete(self,left,right,document):
        # Called only after both raw chunks are observed; no future-target query.
        keys=self.keys(left,right);scores=defaultdict(int)
        for key,value in keys.items():
            for rid,old_value in self.postings.get(key,{}).items():
                row=self.records[rid]
                if row['document']!=document and old_value!=value:
                    scores[rid]+=1
        selected=sorted(scores,key=lambda rid:(-scores[rid],-rid))[:self.retrieval_cap]
        pairs=[{'past':self.records[rid]['left']+self.records[rid]['right'],
                'current':left+right,'past_document':self.records[rid]['document'],
                'current_document':document,'variable_dependency_matches':scores[rid]}
               for rid in selected]
        self._evict()
        if self.entries+len(keys)>self.posting_cap:raise RuntimeError('POSTING_CAP')
        rid=self.serial;self.serial+=1
        self.records[rid]={'left':left,'right':right,'document':document,'keys':keys}
        self.order.append(rid)
        for key,value in keys.items():self.postings[key][rid]=value;self.entries+=1
        return pairs
