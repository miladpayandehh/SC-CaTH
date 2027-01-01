import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from protocol import years
from rank7 import metrics,load,enrich_all,predict,train_rows
def run(d):
    T=train_rows(d)
    T=T[T[:,-1]==1]
    val=years(d)[1]
    rows=load(d,val,100)
    z=enrich_all(*rows[:2])
    log=[]
    models={}
    for m,cols in [('UBase',np.arange(24)),('UFull',np.arange(40)),('UPair',np.setdiff1d(np.arange(40),[20,21,24,25,32,33,38,39])),('UAbs',np.arange(28))]:
        clf=HistGradientBoostingClassifier(max_leaf_nodes=15,learning_rate=.10,l2_regularization=1,early_stopping=False,warm_start=True,random_state=44)
        best=-1
        for steps in [20,40,80]:
            clf.set_params(max_iter=steps).fit(T[:,cols],T[:,-2])
            s=metrics(d,val,100,rows,{m:predict(clf,z,cols)}).N.mean()
            log.append([d,m,steps,s])
            if s>best:best=s;stop=steps
        clf._predictors=clf._predictors[:stop]
        models[m]=clf,cols
        print(d,m,stop,best,flush=True)
    pd.DataFrame(log,columns=['d','method','steps','N']).to_csv(f'cache/{d}choice.csv',index=False)
    del z,rows
    for t in years(d)[2]:
        for f in [100,50,25]:
            rows=load(d,t,f)
            z=enrich_all(*rows[:2])
            scores={m:predict(clf,z,cols) for m,(clf,cols) in models.items() if f==100 or m in ('UBase','UFull')}
            metrics(d,t,f,rows,scores).to_csv(f'cache/{d}{t}_{f}uniform.csv',index=False)
            print(d,t,f,flush=True)
            del rows,z,scores
if __name__=='__main__':
    for d in sys.argv[1:]:run(d)
