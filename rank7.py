import sys,time,resource
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from protocol import CORE,years
from build7 import groups,enrich
import ctypes as ct
measure=ct.CDLL('./rank.so').measure
measure.argtypes=[ct.c_int]+[ct.c_void_p]*7
measure.restype=None
def load(d,t,f):
    with np.load(f'cache/{d}{t}_{f}.npz') as z:
        if 'extras' in z:
            with np.load(f'tmp/{d}{t}_{f}.npz') as a:
                return np.column_stack([a['x'],z['extras']]),a['i'],a['j'],a['y']
        return z['x'],z['i'],z['j'],z['y']
def enrich_all(x,i):
    Z=np.empty((len(x),40),np.float32)
    for a,b in groups(i):Z[a:b]=enrich(x[a:b])
    return Z
def train_rows(d,masks=True):
    files=[np.load(f'cache/{d}{y}_{f}.npy') for y in years(d)[0] for f in ([100,25] if masks else [100])]
    return np.vstack(files)
def metrics(d,t,f,rows,scores):
    x,i,j,y=rows
    u,l,n=np.unique(i,return_index=True,return_counts=True)
    ends=np.r_[l,len(i)].astype('i')
    tie=np.random.default_rng(880+t).random(len(i))
    pos=np.add.reduceat(y.astype(int),l)
    first=np.r_[0,pos.cumsum()[:-1]]
    assert min(pos)>0
    top=np.full((len(u),10),-1,'i')
    r=np.zeros(len(i),'i')
    tab=[]
    for name,s in scores.items():
        s=np.ascontiguousarray(s,'f')
        assert s.shape==i.shape and np.all(np.isfinite(s))
        measure(len(u),*[v.ctypes.data for v in (ends,s,tie,y,j,r,top)])
        ranks=r[y]
        assert min(ranks)>0
        gain=np.add.reduceat(np.where(ranks<=10,1/np.log2(ranks+1.),0),first)
        nd=gain/np.cumsum(1/np.log2(np.arange(2,12)))[np.minimum(10,pos)-1]
        rec=np.add.reduceat((ranks<=10).astype(int),first)/pos
        tab.append(pd.DataFrame(dict(d=d,t=t,f=f,m=name,u=u,n=n,docs=x[l,0],degree=x[l,11],N=nd,R=rec,RR=1/np.minimum.reduceat(ranks,first))))
    return pd.concat(tab)
def predict(model,x,cols):
    return np.concatenate([model.decision_function(b[:,cols]) for b in np.array_split(x,1+len(x)//65536)])
def fit(d):
    T=train_rows(d)
    dev=years(d)[1]
    rows=load(d,dev,100)
    v=enrich_all(*rows[:2])
    variants={'Route':[], 'Raw':list(range(24,40)), 'NoRank':list(range(28,40)), 'NoGroup':[20,21,24,25,32,33,38,39], 'NoMass':[26,27], 'NoMask':[], 'NoTransfer':[22,23,30,31,36,37], 'NoWalk':[19,29,35], 'UniformFit':[]}
    models={};log=[]
    for name,drop in variants.items():
        data=train_rows(d,False) if name=='NoMask' else (T[T[:,-1]==1] if name=='UniformFit' else T)
        cols=np.setdiff1d(np.arange(40),drop)
        X=data[:,cols];y=data[:,-2]
        model=HistGradientBoostingClassifier(max_iter=20,max_leaf_nodes=15,learning_rate=.10,l2_regularization=1,early_stopping=False,warm_start=True,random_state=44)
        best=-1
        for steps in [20,40,80]:
            model.set_params(max_iter=steps).fit(X,y)
            z=metrics(d,dev,100,rows,{name:predict(model,v,cols)}).N.mean()
            log.append([d,name,steps,z])
            if z>best:best=z;stop=steps
        model._predictors=model._predictors[:stop]
        models[name]=(model,cols)
        print(d,name,stop,best,flush=True)
    pd.DataFrame(log,columns=['d','method','steps','N']).to_csv('cache/'+d+'tune.csv',index=False)
    return models
def run(d):
    models=fit(d)
    for t in years(d)[2]:
        for f in [100,50,25]:
            rows=load(d,t,f)
            x,i,j,y=rows
            st=time.perf_counter()
            z=enrich_all(x,i)
            elapsed=time.perf_counter()-st
            result=dict(Walk3=x[:,19],RA=x[:,16],Decay=x[:,9],Walk2=x[:,18],Weighted=x[:,17],CN=x[:,15],RRF=z[:,28]+z[:,29])
            for name,(model,cols) in models.items():
                if f!=100 and name not in ['Route','Raw','NoMask']:continue
                st=time.perf_counter()
                result[name]=predict(model,z,cols)
                if name=='Route':score=time.perf_counter()-st
            a=metrics(d,t,f,rows,result)
            a.to_csv(f'cache/{d}{t}_{f}tree.csv',index=False)
            print('test',d,t,f,len(i),elapsed,score,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
            del z,x,rows,result
if __name__=='__main__':
    for d in sys.argv[1:]:run(d)
