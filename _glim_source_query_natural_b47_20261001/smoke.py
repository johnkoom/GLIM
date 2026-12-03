import core
import numpy as np
def main():
    N=np.array([[5000],[5000],[5000],[5000],[0]]);G=np.array([[2000.],[-2000.],[-2000.],[2000.],[0.]]);H=N*.25
    ok,t=core.parameters('TRUE',N,G,H);assert ok.all() and np.array_equal(t[:,0],[1,-1,-1,1,0])
    ok,f=core.parameters('TRUE_FREE4',N,G,H);assert ok.all() and np.array_equal(t,f)
    poor=N.copy();poor[0]=511;assert not core.parameters('TRUE',poor,G,H)[0].any()
    source={'B.INNER2':np.array([[1],[0],[1]],dtype=np.uint8)};valid={'B.INNER2':np.array([True,True,False])};query={'LAST':np.array([[1],[1],[0]],dtype=np.uint8)};v=(source,valid,query,[('B.INNER2',0)])
    assert core.groups('TRUE',('B.INNER2',0,'LAST'),v).tolist()==[3,1,4]
    assert core.cost('TRUE',1,696,67390,16)<core.cost('TRUE_FREE4',1,696,67390,16)
    assert len(core.subsets(16))==136
    print('PASS: law, matched eligibility, invalid source sentinel, shared-address cost, up-to-two Forks')
if __name__=='__main__':main()
