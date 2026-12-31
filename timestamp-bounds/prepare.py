"""All features are rebuilt from timestamped event records; no previous model cache."""
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np,scipy.sparse as sp,tarfile,hashlib,urllib.request,time,sys
DATA={'email-Enron':'1tTVZkdpgRW47WWmsrdUCukHz0x2M6N77','contact-high-school':'1VA2P62awVYgluOIh1W4NZQQgkQCBk-Eu','contact-primary-school':'1sBHSEIyvVKavAho524Ro4cKL66W6rn-t','email-Eu':'1amLeVudLBDRglCXKlieg6HHE-vu81EVF','congress-bills':'1gH1uJMZpn_SCJSRbORPH4JRQeevLwTyO'}
DATA['NDC-classes']='1tpDiP1c73O18gCYEx4OI7kx8V_IdYxLt'
def source(d):
    if d not in DATA:
        return simulate(d)
    path=Path(f'data/{d}.tar.gz');path.parent.mkdir(exist_ok=True)
    if not path.exists(): urllib.request.urlretrieve('https://drive.google.com/uc?export=download&id='+DATA[d],path)
    assert hashlib.sha256(path.read_bytes()).hexdigest()+'  '+str(path) in Path('archives.txt').read_text().splitlines()
    with tarfile.open(path) as arc:
        t,s,v=[np.fromstring(arc.extractfile(f'{d}/{d}-{f}.txt').read(),sep=' ',dtype=np.int64) for f in ['times','nverts','simplices']]
    assert len(s)==len(t) and sum(s)==len(v)
    ids,v=np.unique(v,return_inverse=True)
    parts=np.split(v,s.cumsum()[:-1]); ix=np.flatnonzero(s>1);ix=ix[np.argsort(t[ix],kind='stable')]
    e=[tuple(sorted(map(int,parts[m]))) for m in ix]
    assert all(len(set(a))==len(a) for a in e)
    return t[ix],e,len(ids)
def simulate(d):
    typ,seed=d.split('_');rng=np.random.default_rng(int(seed))
    e=[];n=96
    for a in range(960):
        i=int(rng.integers(n))
        pool=np.arange(n)
        if typ=='blocks' and rng.random()<.8:pool=np.arange(12*(i//12),12*(i//12+1))
        e.append(tuple(sorted([i]+list(map(int,rng.choice(pool[pool!=i],size=int(rng.choice([1,2,4])),replace=False))))))
    return np.arange(len(e))//(8 if typ=='batch' else 1),e,n
def H(rows,n):
    return sp.csr_matrix((np.ones(sum(map(len,rows))),np.concatenate(rows),np.r_[0,np.cumsum(list(map(len,rows)))]),shape=(len(rows),n))
def choose(x):return x*(x-1)*.5
def ratio(x,y):return x/np.maximum(1,y)
def project(E,n):
    z=H(E,n);w=(z.T@z).toarray();np.fill_diagonal(w,0);return w
def make(d):
    target=Path('cache');target.mkdir(exist_ok=True);t,E,n=source(d)
    b={k:int(np.searchsorted(t,t[len(E)*k//10-1],'right')) for k in range(2,11)}
    for k in range(3,10):
        start=time.perf_counter();cut=b[k];stop=b[k+1]; assert cut<stop
        history=E[:cut]
        W=project(history,n);A=(W>0).astype(float);R=project(E[b[k-1]:cut],n)
        Y=project(E[cut:stop],n)>0;deg=A.sum(1);s=W.sum(1);r=R.sum(1)
        mask=(deg[:,None]>0)&(deg[None,:]>0)&(A==0);np.fill_diagonal(mask,False)
        i,j=np.where(mask);y=Y[i,j]
        groups=Counter(history);h=H(list(groups),n);freq=np.array(list(groups.values()))
        size=h.sum(1).A1-1;M=h.T@(freq*choose(size));f=h.T@freq
        G=np.zeros_like(W)
        for q in range(0,len(groups),1024):
            z=h[q:q+1024]
            G+=z.T@(choose(z@A)*freq[q:q+1024,None])
        # Collapse only anchor/time collisions. Bounds are combined separately per time.
        lo=G.copy();hi=G.copy();coll=0
        cuts=np.r_[0,np.flatnonzero(np.diff(t[:cut]))+1,cut]
        for a in np.flatnonzero(np.diff(cuts)>1):
            buckets=defaultdict(list)
            for event in E[cuts[a]:cuts[a+1]]:
                for u in event:buckets[u].append(event)
            for u,sets in buckets.items():
                if len(sets)<2:continue
                coll+=1;ms=sum(choose(len(v)-1) for v in sets)
                if ms==0:continue
                # Compute hits for candidates only in the final extraction. A[u,v]=0 there.
                arr=np.array([A[list(v)].sum(0) for v in sets]);Hsum=arr.sum(0)
                exact=choose(arr).sum(0);U=choose(Hsum)
                B=choose(sum(len(v)-1 for v in sets))-ms
                lo[u]+=np.maximum(0,U-B)-exact
                hi[u]+=np.minimum(ms,U)-exact
        assert np.all(lo[i,j]<=G[i,j]) and np.all(G[i,j]<=hi[i,j])
        C=A@A;L=W@A;mix=R@W
        F=[deg[i],deg[j],s[i],s[j],r[i],r[j],f[i],f[j],C[i,j],ratio(C[i,j],deg[i]+deg[j]-C[i,j]),(ratio(A,deg)@A)[i,j],(ratio(W,s)@W)[i,j],(R@R)[i,j],mix[i,j],mix[j,i]]
        for u,v in [(i,j),(j,i)]:F.extend([L[u,v],M[u],ratio(choose(L[u,v]),choose(s[u]))])
        for u,v in [(i,j),(j,i)]:
            mid=(hi[u,v]+lo[u,v])*.5; width=hi[u,v]-lo[u,v]
            F.extend([mid,width,ratio(mid,M[u]),G[u,v],ratio(G[u,v]-mid,M[u])])
        # Sparse recent-neighbour table with equal-time deterministic order. Age is reverse distinct-time index.
        seen=[[] for _ in range(n)];age=0
        for a in range(cut-1,-1,-1):
            if a<cut-1 and t[a]!=t[a+1]:age+=1
            for u in E[a]:
                if len(seen[u])<32:
                    seen[u].extend((v+1,age+1) for v in E[a] if v!=u)
        seq=np.zeros((n+1,32,2),dtype='i')
        for u,row in enumerate(seen):
            if row:seq[u+1,-min(32,len(row)):]=row[:32][::-1]
        X=np.stack(F,1).astype('f')
        assert np.isfinite(X).all()
        meta=[n,len(t),cut,stop,t[cut-1],t[stop-1],len(i),y.sum(),len(set(i[y])),coll]
        np.savez(target/f'{d}-{k}',i=i.astype('i'),j=j.astype('i'),y=y,X=X,seq=seq,meta=meta)
        print(d,k,*meta,round(time.perf_counter()-start,3),flush=True)
if __name__=='__main__':
    for d in sys.argv[1:] or DATA:make(d)
