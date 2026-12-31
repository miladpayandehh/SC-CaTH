"""Independent reconstruction from event sets for each real test origin."""
import numpy as np
from itertools import combinations
from collections import defaultdict
from build import read, real
def verify(d):
    t,e,n=read(d)
    rng=np.random.default_rng(4321)
    for k in (7,8,9):
        z=np.load(f'cache/{d}_{k}.npz')
        i,j,y,x=z['i'],z['j'],z['y'],z['x']
        a,b,t0,t1=z['meta'][:4]
        assert np.sum(t<=t0)==a and np.sum(t<=t1)==b
        assert t0==t[k*len(e)//10-1] and t1==t[(k+1)*len(e)//10-1]
        adj=defaultdict(set); by=defaultdict(list); later=defaultdict(set)
        for event in e[:a]:
            for u in event:
                adj[u].update(event);by[u].append(event)
        for event in e[a:b]:
            for u in event:later[u].update(event)
        active=set(adj)
        for u in active:
            l,h=np.searchsorted(i,[u,u+1])
            assert active-adj[u]==set(j[l:h])
            assert set(j[l:h][y[l:h]])==(later[u]&active)-adj[u]
        for ix in rng.choice(len(i),size=250,replace=False):
            u,v=i[ix],j[ix]
            hits=[len(adj[v].intersection(event)) for event in by[u]]
            g=sum(h*(h-1)//2 for h in hits)
            assert g==x[ix,22] and sum(hits)==x[ix,16]
        print(d,k,len(i),sum(y),'PASS',flush=True)
for d in real:verify(d)
