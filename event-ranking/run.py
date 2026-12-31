import numpy as np,pandas as pd,sys,time
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from build import real,build,synthetic,Path
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
def get(d,k):
    with np.load(f'cache/{d}_{k}.npz') as z:
        i,j,y,x=z['i'],z['j'],z['y'],z['x']
        meta=z['meta']
    return i,j,y,x,meta
def train(d,seed):
    rng=np.random.default_rng(seed)
    xx=[];yy=[]
    for k in (3,4,5):
        i,j,y,x,_=get(d,k)
        keep=rng.random(len(y))<min(1,5*y.sum()/(~y).sum())
        xx.append(x[y|keep]); yy.append(y[y|keep])
    return np.vstack(xx),np.concatenate(yy)
def cases(i,j,y,x,seed):
    z=np.random.default_rng(seed).random(len(y))
    for a,b in zip(np.r_[0,np.where(np.diff(i))[0]+1],np.r_[np.where(np.diff(i))[0]+1,len(y)]):
        if y[a:b].any():yield a,b,z[a:b]
def metrics(d,k,name,seed,score,q,save=True):
    i,j,y,x,_=q
    rows=[]
    for a,b,tie in cases(i,j,y,x,719+k):
        order=np.lexsort((tie,-score[a:b]))
        idx=np.nonzero(y[a:b][order])[0]; r=idx+1
        dcg=lambda r:sum(1/np.log2(r[r<=10]+1))
        rows.append([d,k,name,seed,i[a],int(x[a,1]),b-a,len(r),dcg(r)/dcg(np.arange(1,min(10,len(r))+1)),sum(r<=10)/len(r),1/r[0],sum(r<=5)/len(r),sum(r<=20)/len(r),' '.join(map(str,r)) if save else '',' '.join(map(str,j[a:b][order[idx]])) if save else ''])
    return pd.DataFrame(rows,columns='dataset fold model seed anchor degree candidates positives ndcg recall rr recall5 recall20 ranks target_ids'.split())
def fit(d,kind,seed,x,y,v):
    cols={'Pair':16,'Control':22,'Joint':24,'Full':26,'MLP':26,'MLPpair':22}[kind]
    if kind.startswith('MLP'):
        model=make_pipeline(StandardScaler(),MLPClassifier(hidden_layer_sizes=(32,16),batch_size=256,learning_rate_init=.003,max_iter=18,random_state=seed,tol=0,n_iter_no_change=30))
        model.fit(x[:,:cols],y)
        return model,cols,[18,np.nan,np.nan]
    model=HGB(learning_rate=.08,max_leaf_nodes=15,max_iter=40,min_samples_leaf=30,early_stopping=False,random_state=seed,warm_start=True)
    scores=[]
    import copy
    for it in (40,100):
        model.set_params(max_iter=it).fit(x[:,:cols],y)
        p=model.decision_function(v[3][:,:cols])
        scores.append(metrics(d,6,kind,seed,p,v,False).ndcg.mean())
        if it==40:small=copy.deepcopy(model)
    return (small if scores[0]>=scores[1] else model),cols,([40,100][np.argmax(scores)],*scores)
def run(d,seeds,kinds,tag=''):
    out=Path('results'); out.mkdir(exist_ok=True)
    start=time.time(); records=[]; params=[]; val=get(d,6)
    for seed in seeds:
        x,y=train(d,seed); models={}
        for m in kinds:
            clf,c,s=fit(d,m,seed,x,y,val); models[m]=(clf,c)
            params.append([d,m,seed,len(y),sum(y),*s])
        print('fit',d,seed,time.time()-start,flush=True)
        for k in (7,8,9):
            q=get(d,k); f=q[3]
            if seed==seeds[0] and not tag:
                for m,c in [('Degree',0),('Recent',6),('CN',8),('Jaccard',9),('RA',10),('AA',11),('WRA',12),('Recent2',13),('JointCount',22),('Random',None)]:
                    records.append(metrics(d,k,m,-1,f[:,c] if c is not None else np.zeros(len(f)),q))
            mask=np.isin(q[0],np.unique(q[0][q[2]]))
            for m,(clf,c) in models.items():
                p=np.zeros(len(f))
                for ids in np.array_split(np.where(mask)[0],max(1,len(f)//80000)):
                    z=f[ids,:c]
                    p[ids]=clf.predict_proba(z)[:,1] if m.startswith('MLP') else clf.decision_function(z)
                records.append(metrics(d,k,m,seed,p,q))
        r=pd.concat(records)
        r.to_csv(out/(d+tag+'.csv.gz'),index=False)
        pd.DataFrame(params,columns='dataset model seed rows positive iterations val40 val100'.split()).to_csv(out/(d+tag+'.fit.csv'),index=False)
        print(d,seed,time.time()-start,r.groupby('model').ndcg.mean().round(5).to_dict(),flush=True)
if __name__=='__main__':
    for d in sys.argv[1:] or real:
        if d in real: run(d,list(range(5)),['Pair','Control','Joint','Full'])
        else:
            for b in range(5):
                name=d+str(b); build(name,synthetic(d,100+b))
                run(name,[0],['Control','Full'])
