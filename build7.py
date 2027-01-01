from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from blocks import blocks
from professional import events
from protocol import years,CORE
import sys,time,resource
CUES=[9,19,22,23,24,25]
def enrich(x):
    z=x[:,CUES]
    r=rankdata(-z,method='average',axis=0)
    a=np.where(z>0,1/np.sqrt(r),0)
    return np.column_stack([x,a,a.max(axis=0)[None,:].repeat(len(x),axis=0)]).astype('f')
def groups(i):
    l=np.r_[0,np.flatnonzero(np.diff(i))+1,len(i)]
    return zip(l[:-1],l[1:])
def prepare(d):
    E=events(d)
    train,dev,test=years(d)
    for year in train+[dev]+test:
        start=time.perf_counter()
        fracs=[100,25] if year in train else ([100,50,25] if year in test else [100])
        for f,x,i,j,y in blocks(d,E,year,fracs):
            rng=np.random.default_rng(year+500)
            if year in train:
                rows=[]
                for l,h in groups(i):
                    z=enrich(x[l:h])
                    take=np.zeros(h-l,bool)
                    take[rng.choice(h-l,min(64,h-l),False)]=True
                    uniform=take.copy()
                    for col in CUES:
                        a=z[:,col]
                        top=np.argpartition(-a,min(20,len(a))-1)[:20]
                        take[top[a[top]>0]]=True
                    take|=y[l:h]
                    rows.append(np.column_stack([z[take],y[l:h][take],(uniform|y[l:h])[take]]).astype('f'))
                np.save(f'cache/{d}{year}_{f}',np.vstack(rows))
            else:
                if d in CORE and year in test:
                    with np.load(f'tmp/{d}{year}_{f}.npz') as old:
                        assert np.array_equal(x[:,:24],old['x']) and np.array_equal(i,old['i']) and np.array_equal(j,old['j']) and np.array_equal(y,old['y'])
                    np.savez_compressed(f'cache/{d}{year}_{f}',extras=x[:,24:])
                else:np.savez_compressed(f'cache/{d}{year}_{f}',x=x,i=i,j=j,y=y)
            print(d,year,f,len(i),len(np.unique(i)),int(y.sum()),time.perf_counter()-start,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
if __name__=='__main__':
    for d in sys.argv[1:]:prepare(d)
