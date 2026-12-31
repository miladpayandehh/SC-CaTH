"""Check the two midpoint features using only bucket summaries after aggregation."""
from prepare import *
from itertools import groupby
from collections import defaultdict
import csv
def summaries(d):
    t,E,n=source(d)
    for time_id,items in groupby(zip(t,E),key=lambda z:z[0]):
        rows=defaultdict(Counter);capacity=Counter()
        for _,event in items:
            for u in event:
                rows[u].update(v for v in event if v!=u)
                capacity[u]+=choose(len(event)-1)
        for u,h in rows.items():
            if capacity[u]:yield time_id,u,list(h),list(h.values()),capacity[u]
def audit(d):
    arr=list(summaries(d))
    for k in range(3,10):
        z=np.load(f'cache/{d}-{k}.npz');i,j,X=z['i'],z['j'],z['X']
        n,_,_,_,end=z['meta'][:5]
        # Build history adjacency independently, including zero-capacity dyads.
        t,E,_=source(d);w=project(E[:t.searchsorted(end,'right')],n)
        a=(w>0).astype(float);lo=np.zeros_like(w);hi=lo.copy()
        for time_id,u,ids,weights,m in arr:
            if time_id>end:break
            hits=np.asarray(weights,dtype=float)@a[ids]
            total=choose(hits);cross=choose(sum(weights))-m
            lo[u]+=np.maximum(0,total-cross);hi[u]+=np.minimum(total,m)
        for u,v,idx in [(i,j,21),(j,i,26)]:
            assert np.array_equal(((lo[u,v]+hi[u,v])/2).astype('f'),X[:,idx])
            assert np.array_equal((hi[u,v]-lo[u,v]).astype('f'),X[:,idx+1])
        print(d,k,len(i),flush=True)
if __name__=='__main__':
    for d in DATA:audit(d)
