"""Build historical risk sets. Run from this directory."""
import numpy as np, scipy.sparse as sp, tarfile, hashlib, urllib.request, sys
from pathlib import Path
from collections import Counter
real={'email-Enron':'1tTVZkdpgRW47WWmsrdUCukHz0x2M6N77','email-Eu':'1amLeVudLBDRglCXKlieg6HHE-vu81EVF','congress-bills':'1gH1uJMZpn_SCJSRbORPH4JRQeevLwTyO'}
def read(d):
    p=Path('data/'+d+'.tar.gz')
    if not p.exists():
        p.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve('https://drive.google.com/uc?export=download&id='+real[d],p)
    assert hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p) in Path('hashes.txt').read_text().splitlines()
    with tarfile.open(p) as z:
        t,s,x=[np.loadtxt(z.extractfile(f'{d}/{d}-{k}.txt'),dtype=np.int64) for k in ('times','nverts','simplices')]
    assert len(s)==len(t) and sum(s)==len(x)
    ids,x=np.unique(x,return_inverse=True)
    return clean(t,np.split(x,s.cumsum()[:-1]),len(ids))
def clean(t,events,n):
    order=np.argsort(t,kind='stable')
    order=np.array([i for i in order if len(events[i])>1])
    e=[tuple(sorted(events[i])) for i in order]
    assert all(len(set(a))==len(a) for a in e)
    return t[order],e,n
def synthetic(mode,seed):
    rng=np.random.default_rng(seed)
    n=160
    events=[]; adj=[set() for _ in range(n)]
    for _ in range(1400):
        u=int(rng.integers(n)); m=int(rng.choice([2,3,5],p=[.55,.30,.15]))
        a=[u]
        while len(a)<m:
            pool=[]
            if mode=='block' and rng.random()<.8: pool=list(range(u//20*20,u//20*20+20))
            if mode=='closure' and rng.random()<.8:
                pool=sorted({w for v in adj[u] for w in adj[v]}-adj[u]-set(a))
            v=int(rng.choice(pool)) if pool else int(rng.integers(n))
            if v not in a:a.append(v)
        for v in a:adj[v].update(set(a)-{v})
        events.append(a)
    return clean(np.arange(len(events)),events,n)
def incidence(e,n):
    s=np.array(list(map(len,e)))
    return sp.csr_matrix((np.ones(s.sum()),np.concatenate(e),np.r_[0,s.cumsum()]),shape=(len(e),n))
def choose(x):return x*(x-1)/2
def div(x,y):return x/np.where(y>0,y,1)
def fold(d,t,e,n,k):
    end=lambda i:int(t.searchsorted(t[len(t)*i//10-1],side='right'))
    a,b=end(k),end(k+1)
    assert t[a-1]<t[a] and b>a
    count=Counter(e[:a]); h=incidence(list(count),n); f=np.array(list(count.values()),float)
    W=(h.T@h.multiply(f[:,None])).toarray(); freq=W.diagonal().copy(); np.fill_diagonal(W,0)
    A=(W>0).astype(float); deg=A.sum(1); strength=W.sum(1)
    future=incidence(e[a:b],n); Y=(future.T@future).toarray()>0
    active=deg>0; risk=active[:,None]&active[None,:]&(A==0); np.fill_diagonal(risk,False)
    i,j=np.where(risk); y=Y[i,j]; assert np.all(i!=j) and np.array_equal(y,Y[j,i])
    X={}
    def add(key,x):X[key]=x.astype('f')
    for key,x in [('degree',deg),('strength',strength),('events',freq)]:
        add(key,x[j]);add('anchor_'+key,x[i])
    recent=incidence(e[end(k-1):a],n)
    R=(recent.T@recent).toarray(); np.fill_diagonal(R,0)
    add('recent',R.sum(1)[j]);add('anchor_recent',R.sum(1)[i])
    C=A@A; add('cn',C[i,j]);add('jaccard',div(C[i,j],deg[i]+deg[j]-C[i,j]))
    add('ra',(div(A,deg)@A)[i,j]);add('aa',(div(A,np.log(np.maximum(deg,2)))@A)[i,j])
    add('weighted',(div(W,strength)@W)[i,j]);add('recent_cn',(R@R)[i,j])
    add('mix',(R@W)[i,j]);add('mix_reverse', (R@W)[j,i])
    L=W@A; m=np.asarray(h.T@(f*choose(np.asarray(h.sum(1)).ravel()-1))).ravel()
    null=div(choose(L),choose(strength[:,None]))
    for key,x in [('hits',L),('null',null)]:
        add(key,x[i,j]);add(key+'_reverse',x[j,i])
    add('slots',m[i]);add('slots_reverse',m[j])
    G=np.zeros_like(W)
    for start in range(0,h.shape[0],1024):
        sl=slice(start,start+1024); B=h[sl]
        G+=B.T@(choose(B@A)*f[sl,None])
    assert (G[i,j]<=m[i]).all() and (L[i,j]<=strength[i]).all()
    D=div(G,m[:,None])-null
    D[m==0]=0
    for key,x in [('joint',G),('excess',D)]:
        add(key,x[i,j]);add(key+'_reverse',x[j,i])
    out=f'cache/{d}_{k}'
    np.savez(out,i=i.astype('i'),j=j.astype('i'),y=y,n=n,keys=list(X),x=np.stack(list(X.values()),1),meta=[a,b,t[a-1],t[b-1],sum(active),len(i),sum(y),len(set(i[y])),len(e),n])
    print(d,k,a,b,sum(active),len(i),sum(y),len(set(i[y])),flush=True)
def build(d,data):
    Path('cache').mkdir(exist_ok=True)
    for k in range(3,10):fold(d,*data,k)
if __name__=='__main__':
    for d in sys.argv[1:] or real:build(d,read(d))
