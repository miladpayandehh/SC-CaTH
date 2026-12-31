from prepare import *
from itertools import combinations
import csv
def check(d):
    t,e,n=source(d)
    for k in range(7,10):
        z=np.load(f'cache/{d}-{k}.npz');X=z['X'];t0,t1=z['meta'][4:6]
        cut=t[(len(t)*(k-1))//10-1];assert t0==t[len(t)*k//10-1] and t1==t[len(t)*(k+1)//10-1]
        f=np.load(f'records/{d}-{k}-pool.npz');i,j,y=f['i'],f['j'],f['y']
        past=defaultdict(set);by=defaultdict(list);future=defaultdict(set);recent=Counter()
        for T,m in zip(t,e):
            if T>t1:break
            for a in m:
                if T<=t0:
                    past[a].update(m);by[a].append(m)
                    if T>cut:recent[a]+=len(m)-1
                else:future[a].update(m)
        active=set(past);r=np.array([recent[a] for a in range(n)])
        assert np.array_equal(r[i],X[:,4]) and np.array_equal(r[j],X[:,5])
        assert np.array_equal(f['Active'],r[j]>0)
        assert np.array_equal(f['Hard'],(r[j]>0)&(X[:,8]>0))
        for u in active:
            a,b=np.searchsorted(i,[u,u+1]);v=j[a:b];positive=v[y[a:b]]
            assert set(v)==active-past[u] and set(positive)==(future[u]&active)-past[u]
            bins=np.floor(np.log2(1+r[v]));assert np.array_equal(f['Matched'][a:b],np.isin(bins,bins[y[a:b]]))
        for p in np.random.default_rng(491).choice(len(i),250,replace=False):
            u,v=i[p],j[p]
            assert len(past[u]&past[v])==X[p,8]
            for a,b,c in [(u,v,24),(v,u,29)]:
                hits=[len(past[b].intersection(m)) for m in by[a]]
                assert sum(h*(h-1)//2 for h in hits)==X[p,c]
        nz=(X[:,22]+X[:,27])>0
        assert np.all(abs(X[:,24]-X[:,21])<=X[:,22]/2) and np.all(abs(X[:,29]-X[:,26])<=X[:,27]/2)
        use=np.isin(i,i[y]);yield [d,k,len(i),int(y.sum()),int(nz.sum()),int(nz[y].sum()),float((r[j[use]]==0).mean()),float((r[j[y]]==0).mean())]
if __name__=='__main__':
    with open('results/independent.csv','w') as f:
        w=csv.writer(f);w.writerow('dataset fold risk positives uncertain uncertain_targets stale_pool stale_targets'.split())
        for d in DATA:
            for row in check(d):w.writerow(row);f.flush()
