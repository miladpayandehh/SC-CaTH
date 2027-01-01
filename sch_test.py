import numpy as np
import torch
from itertools import combinations
from professional import events,risk
from sch_network import SCHModel
from sch_encoder import sparse_adjacency
from protocol import years
import sys
torch.set_num_threads(1)

def run(d):
    E=events(d)
    for y in years(d)[2]:
        h,c,p,V,q=risk(E,y)
        u=sorted(np.random.default_rng(3000+y).choice(sorted(q),min(len(q),200),False))
        groups=[list(b) for _,b,_ in h]
        pairs=sorted({pair for b in groups for pair in combinations(b,2)})
        pairs=np.array(pairs+[(b,a) for a,b in pairs])
        n=max(c)+1
        adj=sparse_adjacency(n,groups,torch.device('cpu'))
        keys=np.array(sorted(c))
        result=[]
        for seed in (71,72,73):
            torch.manual_seed(seed)
            model=SCHModel(n,32,adj)
            opt=torch.optim.Adam(model.parameters(),lr=.003)
            rng=np.random.default_rng(seed)
            for step in range(100):
                i,j=pairs[rng.integers(len(pairs),size=512)].T
                k=rng.choice(keys,len(i))
                for l,a in enumerate(i):
                    while k[l] in p[a]:k[l]=keys[rng.integers(len(keys))]
                opt.zero_grad()
                z=model.encode()
                loss=torch.relu(1-model.score(z,i,j)+model.score(z,i,k)).mean()
                loss.backward()
                opt.step()
            with torch.no_grad():
                z=model.encode()
                out=[]
                for a in u:
                    pool=np.array(sorted(set(V)-p[a]))
                    out.append(model.score(z,a,pool).numpy())
                result.append(np.concatenate(out))
            print(d,y,seed,len(pairs),float(loss.detach()),flush=True)
        np.savez_compressed(f'cache/{d}{y}sch',scores=np.array(result))
if __name__=='__main__':
    for d in sys.argv[1:]:run(d)
