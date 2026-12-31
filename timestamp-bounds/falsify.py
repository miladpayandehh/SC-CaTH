from prepare import *
from itertools import groupby,combinations,permutations
import networkx as nx,csv,math
def clique(d):
    t,E,n=source(d);same=tot=diff=duplicates=0
    for _,events in groupby(zip(t,E),lambda x:x[0]):
        events=[v for _,v in events];g=nx.Graph()
        for row in events:g.add_edges_from(combinations(row,2))
        pred=set(tuple(sorted(cl)) for cl in nx.find_cliques(g))
        duplicates+=len(events)-len(set(events))
        same+=len(pred.intersection(events));tot+=len(pred);diff+=int(set(events)!=pred)
    return [d,len(set(t)),len(E),tot,same,diff,duplicates]
def sharp():
    z=0
    for n in range(2,8):
        for k in range(1,n+1):
            d=1/np.log2(2+np.arange(n));d[k:]=0
            for perm in permutations(range(n)):
                delta=d-d[list(perm)]
                for m in range(1,n+1):
                    upper=np.sort(delta)[::-1][:m].sum()
                    if n<=5:
                        assert abs(upper-max(sum(delta[list(c)]) for c in combinations(range(n),m)))<1e-10
                    assert upper>=-1.e-10 and upper<=d[:m].sum()+1.e-10
                    z+=1
    return z
def stream(name,events,n):
    # Evaluate the same past as singleton time bins and in coarser bins.
    W=project(events,n);a=W>0;rows=[]
    for span in (1,4,16,64):
        out=np.zeros((n,n));lo=out.copy();hi=out.copy()
        for ix in range(0,len(events),span):
            hist=defaultdict(list)
            for e in events[ix:ix+span]:
                for u in e:hist[u].append(e)
            for u,es in hist.items():
                count=np.stack([a[list(e)].sum(0) for e in es])
                M=sum(choose(len(e)-1) for e in es)
                U=choose(count.sum(0));B=choose(sum(len(e)-1 for e in es))-M
                lo[u]+=np.maximum(0,U-B);hi[u]+=np.minimum(U,M);out[u]+=choose(count).sum(0)
        mask=(~a)&(~np.eye(n,dtype=bool))
        assert ((lo<=out)&(out<=hi))[mask].all()
        if span==1:prev=out.copy()
        assert np.array_equal(out,prev)
        rows.append([name,span,int(mask.sum()),(hi[mask]==lo[mask]).mean(),np.mean(abs((lo[mask]+hi[mask])/2-out[mask]))])
    return rows
def trade():
    summaries=[]
    for blocks in [('123','145','246','356'),('124','135','236','456')]:
        e=[tuple(int(u)-1 for u in s) for s in blocks+('27','37')]
        w=project(e,7);h=H(e,7)
        g=h.T@choose(h@(w>0))
        summaries.append((w,g[0,6],g[5,6]))
    assert np.array_equal(summaries[0][0],summaries[1][0]) and summaries[0][1:]==(1,0) and summaries[1][1:]==(0,1)
if __name__=='__main__':
    trade()
    with open('results/cliques.csv','w') as f:
        w=csv.writer(f);w.writerow(['dataset','times','events','recovered','intersection','mismatched_times','duplicate_events'])
        for d in DATA:w.writerow(clique(d));f.flush()
    with open('results/synthetic.csv','w') as f:
        w=csv.writer(f);w.writerow(['stream','span','pairs','exact','mae'])
        for m in ['uniform','blocks']:
            for seed in range(10):
                name=f'{m}_{seed}';_,e,n=simulate(name)
                np.savetxt('results/'+name+'.txt',np.array([' '.join(map(str,r)) for r in e]),fmt='%s')
                w.writerows(stream(name,e,n))
    print('trade passed; rank checks',sharp())
