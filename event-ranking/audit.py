"""Analytic fixtures, checks on realized ranks, plus independent recomputation."""
import numpy as np,pandas as pd,itertools
from build import *
def trades():
    logs=[]
    for case,blocks in enumerate([['123','145','246','356'],['124','135','236','456']]):
        events=[tuple(int(z)-1 for z in v) for v in blocks+['27','37']]
        h=incidence(events,7).toarray()
        w=h.T@h;np.fill_diagonal(w,0)
        if case==0:ref=w
        else:np.testing.assert_array_equal(w,ref)
        g=h.T@choose(h@(w>0))
        assert (g[0,6],g[5,6])==(1-case,case)
        logs.append([case,' '.join(blocks),g[0,6],g[5,6]])
    pd.DataFrame(logs,columns=['history','triples','G17','G67']).to_csv('results/trade.csv',index=False)
    for sizes in [(2,2),(2,3),(1,2,3),(1,1,2,4)]:
        s=sum(sizes); M=sum(map(choose,sizes))
        for l in range(s+1):
            vals=[]
            for ix in itertools.combinations(range(s),l):
                mask=np.zeros(s); mask[list(ix)]=1
                vals.append(sum(choose(a.sum()) for a in np.split(mask,np.cumsum(sizes)[:-1])))
            assert np.isclose(np.mean(vals),M*choose(l)/choose(s))
def audit(d,r):
    nrows=0
    for k in (7,8,9):
        z=np.load('cache/'+d+'_'+str(k)+'.npz')
        i,j,y=z['i'],z['j'],z['y']
        expected={}
        for u in np.unique(i[y]):
            lo,hi=np.searchsorted(i,[u,u+1]); expected[u]=(hi-lo,set(j[lo:hi][y[lo:hi]]))
        part=r[r.fold==k]
        counts=part.groupby(['model','seed']).size()
        assert (counts==len(expected)).all() and not part.duplicated(['model','seed','anchor']).any()
        discounts=np.zeros(int(z['n'])+1);discounts[1:11]=1/np.log2(np.arange(2,12))
        idcg=np.cumsum(discounts)
        for row in part.itertuples():
            n,ids=expected[row.anchor]
            ranks=np.fromstring(str(row.ranks),dtype=int,sep=' ')
            targets=set(map(int,str(row.target_ids).split()))
            assert targets==ids and row.candidates==n and row.positives==len(ranks)==len(ids)
            assert ranks[0]>=1 and ranks[-1]<=n and (np.diff(ranks)>0).all()
            assert abs(row.ndcg-discounts[ranks].sum()/idcg[len(ranks)])<1.e-12
            assert abs(row.rr-1/ranks[0])<1.e-12
            for at,b in [(5,row.recall5),(10,row.recall),(20,row.recall20)]:
                assert abs(b-(ranks<=at).mean())<1.e-12
            nrows+=1
    print('passed',d,nrows,flush=True)
if __name__=='__main__':trades()
