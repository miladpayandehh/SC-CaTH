from itertools import combinations
from math import comb
from protocol import SITES,years
from professional import events,risk
from rank7 import load
from build7 import enrich,groups
import numpy as np
rng=np.random.default_rng(535)
for d in SITES:
    E=events(d)
    checked=0
    for t in years(d)[2]:
        h,c,p,V,q=risk(E,t)
        for f in [25,50,100]:
            x,i,j,y=load(d,t,f)
            hist=[b for (_,b,_),z in zip(h,np.random.default_rng(461+t).random(len(h))) if z<f/100]
            by={u:[] for u in c}
            for b in hist:
                for v in b:by[v].append(b)
            def value(u,v):
                contacts={w for b in by[v] for w in b}-{v}
                counts=[len(contacts.intersection(b)) for b in by[u]]
                G=sum(comb(k,2) for k in counts)
                return G,G/max(1,comb(sum(counts),2))
            pool=set(V)
            for l,r in groups(i):
                a=i[l]
                assert set(j[l:r])==pool-p[a] and set(j[l:r][y[l:r]])==set(q[a])
                for k in [l+x[l:r,20].argmax(),l+x[l:r,21].argmax(),rng.integers(l,r)]:
                    b=j[k]
                    g,v=value(a,b)
                    w,u=value(b,a)
                    assert np.allclose([g,w,v,u],x[k,[20,21,24,25]])
                    checked+=1
    print(d,len(E),len({v for _,b,_ in E for v in b}),checked,flush=True)
