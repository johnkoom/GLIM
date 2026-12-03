from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'_glim_local_case_selection_20261012'))
sys.path.insert(0,str(ROOT/'_glim_local_bank_lifecycle_20261012'))
from selection import CaseIndex
from local_bank import LocalBank
from selector import DependencyCases

class DependencyIndex(CaseIndex):
    def __init__(self,alpha):
        super().__init__();self.dependencies=DependencyCases(alpha);self.selections=[]
    def _finish_chunk(self,chunk,document):
        self.current.append(chunk)
        if len(self.current)>2:self.current.pop(0)
        if len(self.current)<2:return []
        if sum(map(len,self.current))>self.length_cap:return []
        selected=self.dependencies.complete(*self.current,document)
        self.pairs+=len(selected)
        if self.pairs>self.pair_cap:raise RuntimeError('PAIR_CAP')
        self.selections.extend(selected)
        return [(row['past'],row['current']) for row in selected]
    def snapshot(self):
        out=super().snapshot()
        out['dependency_records']=[{'left':r['left'],'right':r['right'],'document':r['document']} for r in self.dependencies.records.values()]
        out['dependency_postings']=self.dependencies.entries
        out['selections']=self.selections.copy()
        return out

class DependencyBank(LocalBank):
    def __init__(self,alpha,no_binding=False,token=False):
        super().__init__(alpha,no_binding,token);self.index=DependencyIndex(alpha)
